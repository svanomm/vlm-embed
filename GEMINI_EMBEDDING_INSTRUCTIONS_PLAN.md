# Gemini Embedding Instructions Implementation Plan

## Goal

Add database-scoped Gemini Embedding 2 task instructions so that:

- a new embedding database is initialized with an explicit retrieval/task profile
- the profile is persisted with the database
- later `embed` and `search` runs automatically reuse that persisted profile
- incompatible runtime overrides fail fast instead of silently mixing semantics

## Documentation Findings

The Gemini Enterprise Agent Platform multimodal embeddings documentation says:

- `gemini-embedding-2` does not use the `task_type` field for task selection.
- Task guidance must be included in the embedded content itself.
- Retrieval is asymmetric.
- Recommended search query format is `task: search result | query: {content}`.
- Recommended retrieval document format is `title: {title} | text: {content}` and when no title exists the title should be `none`.
- Other documented retrieval tasks include `question answering`, `fact checking`, and `code retrieval`.

That means the implementation should persist the retrieval/task choice and drive content formatting from that persisted setting, not from ad hoc per-run flags.

## Current State In This Repo

Current behavior already partially follows the docs, but only through hardcoded strings:

- `embed_text_query()` hardcodes `task: search result | query: ...`
- `embed_text_document()` hardcodes `title: {title} | text: {content}`
- `cmd_init()` only creates directories and does not initialize any database profile
- `store_meta.json` only tracks provider, schema version, model, and dimensions
- query-cache keys ignore task instructions entirely

There are also adjacent consistency gaps that matter if we make instructions sticky:

- `ensure_store_compatibility()` currently rewrites the stored model instead of treating a model change as incompatible
- DPI and image format affect embeddings but are not part of store compatibility metadata
- incremental ingest skips existing page IDs without validating that embedding-shaping settings still match the original database profile

If we add sticky instructions, the clean design is to treat the database as owning one complete embedding profile.

## Recommended Design

### 1. Introduce a persisted store profile

Expand `store_meta.json` from minimal metadata into a real database profile.

Suggested shape:

```json
{
  "provider": "google-genai",
  "schema_version": "3",
  "model": "gemini-embedding-2",
  "dimensions": 3072,
  "dpi": 300,
  "image_format": "png",
  "retrieval_task": "search result",
  "query_template_version": "gemini-embedding-2-retrieval-v1",
  "document_template_version": "gemini-embedding-2-retrieval-v1"
}
```

Notes:

- `retrieval_task` is the user-owned setting.
- `query_template_version` and `document_template_version` are implementation-owned markers so we can evolve formatting later without guessing what an older database used.
- `dpi` and `image_format` should be included because they change stored embeddings for PDFs.
- `model` must stop being auto-rewritten.

### 2. Make `init` the place where the database profile is chosen

Extend `search init` so it initializes both the directory structure and the persisted store profile.

Proposed new `init` inputs:

- `--model`
- `--dimensions`
- `--dpi`
- `--format`
- `--retrieval-task`

Behavior:

- On a brand new `embed_dir`, `init` writes `store_meta.json` immediately.
- If `embed_dir` already has a profile, `init` is only idempotent when the requested profile matches the stored one.
- If the requested profile differs, `init` should fail with a clear message telling the user to use a new `embed_dir` or `reset-store`.

This matches your requirement that instructions be specified when the database is initialized.

### 3. Treat the persisted store profile as the single source of truth

After initialization:

- `embed` must load the store profile and use it
- `search` must load the store profile and use it
- runtime flags must not silently override the profile

Practical rule:

- API key and UI port remain runtime settings
- embedding semantics become database settings

That means model, dimensions, DPI, image format, and retrieval task should disappear from `search`.

### 4. Centralize formatting helpers around the persisted task

Add one small formatting layer so all embedding calls use the same rules:

- `prepare_query_text(query, retrieval_task)` -> `task: {retrieval_task} | query: {query}`
- `prepare_text_document(content, title)` -> `title: {title or none} | text: {content}`

Then:

- `embed_text_query()` accepts the persisted retrieval task
- `embed_text_document()` keeps using the document format helper

This keeps the implementation aligned with the Google documentation while exposing only the part that users actually need to choose.

### 5. Bind cache keys and page metadata to the same profile

The query cache must stop assuming that `normalized query + model + dimensions` is enough.

Recommended change:

- derive a stable profile hash from the persisted store profile
- include that hash in query-cache keys
- include the same hash in page metadata and/or `settings_hash`

This gives one compatibility unit for:

- stored vectors
- query embeddings
- cache reuse

That is safer than separately remembering to thread `retrieval_task` through multiple hashes.

## Scope Recommendation

### Phase 1: store-scoped retrieval task for current behavior

Implement the persisted retrieval task and apply it to:

- query embeddings
- text/markdown document formatting
- store compatibility validation
- query cache invalidation

Keep the current PDF/image/audio/video embedding structure unchanged in phase 1.

Reason:

- the Google docs clearly document the asymmetric text query/document formats
- they do not give an equally explicit retrieval-format pattern for media-only documents
- the current code already uses multimodal content successfully without a separate media task prefix

### Phase 2: media-side instruction prefix

Add an optional text prefix for media embeddings using interleaved text + media parts.

The Gemini multimodal API supports interleaving text and media within a single `Content` payload. The `Content.parts` schema is shared across generation, token counting, and embeddings. Official guidance (from the image-understanding and audio docs) shows that text should be placed *before* media:

```python
content = types.Content(
    parts=[
        types.Part.from_text(text="task: search result | query: red running shoes"),
        types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
    ]
)
response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=[content],
)
```

The same ordering applies for audio:

```python
content = types.Content(
    parts=[
        types.Part.from_text(text="task: search result | query: bird sounds"),
        types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
    ]
)
```

## File-Level Change Plan

### `src/search_anything/contract.py`

- add a default retrieval task constant, likely `search result`
- extend `StoreMetadata` to include the persisted profile fields
- add a dedicated typed dict for the store profile

### `src/search_anything/store.py`

- change expected metadata construction to include the full store profile
- make compatibility checks fail on any embedding-shaping mismatch, including model and retrieval task
- stop auto-updating the model field
- update query-cache key generation to include the store profile hash or retrieval task directly
- keep `reset-store` as the escape hatch for intentional reconfiguration

### `src/search_anything/cli.py`

- add new `init` flags for retrieval-task and the embedding-shaping settings that define the database profile
- write `store_meta.json` during `init`
- make `embed` and `search` load and validate the stored profile
- remove runtime model/dimension flags from `search`
- update the interactive menu so `init` can either prompt for retrieval task or clearly use the default

### `src/search_anything/embed.py`

- make `embed_text_query()` accept the stored retrieval task
- centralize query/document formatting helpers
- make `compute_settings_hash()` include the persisted profile or a profile hash
- ensure `embed_all_pdfs()` loads the database profile before it decides whether to skip already-indexed items

### `src/search_anything/search_app.py`

- load the retrieval task from the database profile instead of assuming a hardcoded one
- pass the stored task into `embed_text_query()`
- surface the active retrieval task in the UI summary so the database behavior is visible

### Tests

- `tests/test_cli.py`: init writes profile, init mismatch behavior, embed/search compatibility enforcement
- `tests/test_store.py`: metadata schema upgrade, full compatibility checks, query-cache key behavior
- `tests/test_embed.py`: query formatting uses persisted retrieval task, settings hash includes profile
- `tests/test_search_app.py`: stored retrieval task is used, UI summary exposes it, cache misses when task differs

## Migration Strategy

Delete existing databases. Nothing expensive has been built yet.

## UX Rules

Recommended user-facing rules:

1. `search init` defines the database profile.
2. `search embed` and `search search` inherit that profile automatically.
3. Changing retrieval task requires a new database or `reset-store`.
4. Search-time overrides for the retrieval task should not exist because they would break the promise that the database semantics are stable.
