# search-anything

`search-anything` builds local multimodal embeddings from files under `docs/` and serves a semantic search UI on top of a ChromaDB index.

It uses the Google `gemini-embedding-2` model through `google-genai`, supports recursive ingestion, and stores vectors plus local metadata under `embeddings/`.

Document ingestion can optionally use Gemini Batch API jobs to reduce embedding
cost. Search-time query embedding always stays on the regular API so interactive
lookups do not wait on batch turnaround.

## What It Supports

Recursive ingestion scans `docs/` and embeds supported file types:

- PDF (`.pdf`): page-level image embeddings
- Image (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.heic`, `.heif`, `.avif`)
- Text/Markdown (`.txt`, `.md`, `.markdown`): chunked with `chonkie`
- Audio (`.mp3`, `.wav`): beginning/middle/end segment embeddings
- Video (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`): beginning/middle/end segment embeddings

## Defaults

- Provider: `google-genai`
- Model: `gemini-embedding-2`
- Dimensions: `3072`
- PDF render DPI: `300`
- PDF page image format: `png`
- Workers: `4`
- Retries per embedding task: `3`
- Enterprise mode env default: disabled unless `GOOGLE_GENAI_USE_ENTERPRISE=True` is set

## Install

Requirements:

- Python `3.12+`
- `uv`

Install dependencies:

```bash
uv sync
```

## API Key Setup

Set a Google API key in your environment or `.env` file:

```bash
GOOGLE_API_KEY=your_key_here
```

Optional overrides:

- `GOOGLE_GENAI_USE_ENTERPRISE`
- `SEARCH_ANYTHING_MODEL`
- `SEARCH_ANYTHING_DPI`
- `SEARCH_ANYTHING_IMAGE_FORMAT`
- `SEARCH_ANYTHING_DIMENSIONS`
- `SEARCH_ANYTHING_MAX_WORKERS`
- `SEARCH_ANYTHING_MAX_RETRIES`

Config resolution order is:

1. CLI args
2. Environment variables
3. `.env`
4. Hard-coded defaults

Use `GOOGLE_GENAI_USE_ENTERPRISE=True` only when you intend to route requests through the Google enterprise/Vertex backend. For a normal Gemini API key, leave it unset.

`search embed` uses Gemini batch embeddings, which are only available on the Gemini
Developer API. Leave `GOOGLE_GENAI_USE_ENTERPRISE` unset when embedding documents.

## Quick Start

Initialize workspace directories:

```bash
uv run search init
```

On a brand-new embeddings directory, interactive `init` asks whether to override
the default embedding instructions before it writes `store_meta.json`.

Initialize with an explicit retrieval profile:

```bash
uv run search init --retrieval-task "search result"
```

Embed recursively from `docs/`:

```bash
uv run search embed
```

Batch embedding is opt-in at `search init` time via `--use-batch-api`. It is
disabled by default.

When enabled, batch embedding trades latency for lower cost. Gemini's Batch API
docs currently note 50% pricing relative to the standard interactive API and a
target completion window of up to 24 hours, although smaller jobs often finish
much sooner.

Launch search UI:

```bash
uv run search search
```

Estimate multimodal embedding cost:

```bash
uv run search estimate-cost
```

Reset local store artifacts (DB, query cache, metadata, cached images):

```bash
uv run search reset-store
```

Use `-y` with `embed` to skip its confirmation prompt.

`reset-store` is destructive: without `-y`, it requires typing `yes` to confirm deletion.

## Commands

Interactive mode:

```bash
uv run search
```

Subcommands:

```bash
uv run search init [--docs-dir] [--embed-dir] [--model] [--dpi] [--format] [--dimensions] [--retrieval-task] [--use-batch-api]
uv run search embed [--docs-dir] [--embed-dir] [--api-key] [--max-workers] [--max-retries] [-y]
uv run search search [--embed-dir] [--api-key] [--port]
uv run search estimate-cost [--docs-dir] [--dpi]
uv run search reset-store [--embed-dir] [-y]
```

Enable batch document embedding when initializing a new database:

```bash
uv run search init --use-batch-api
```

## Search UI Notes

- Query embeddings use the retrieval task persisted in `embeddings/store_meta.json`.
- Results display image previews when available.
- Non-image modalities render generated placeholder tiles with modality-aware captions.
- Query embeddings are cached on disk (`embeddings/query_cache.json`).

## Store Compatibility Guards

The project persists store metadata (`embeddings/store_meta.json`) and validates:

- provider
- schema version
- model
- dimensions
- dpi
- image format
- retrieval task
- query/document template versions

`search init` defines the store profile. `search embed` and `search search` reuse it automatically.

Re-running `search init` against an existing embeddings directory reports the
current store metadata in the CLI before validating compatibility.

On mismatch, embedding/search fails fast with a clear reset instruction. To change the profile, use a new embeddings directory or run `uv run search reset-store -y` followed by `uv run search init`.

## Development

Run tests:

```bash
uv run pytest -q
```

Run lint:

```bash
uv run ruff check
```

## License

MIT
