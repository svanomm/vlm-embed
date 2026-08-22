"""Multimodal document ingestion and Gemini Embedding 2 embedding helpers."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import dotenv
import fitz
from google import genai
from google.genai import types
from tqdm import tqdm

from search_anything.contract import (
    DEFAULT_DIMENSIONS,
    DEFAULT_DOCUMENT_TEMPLATE_VERSION,
    DEFAULT_DPI,
    DEFAULT_DOCS_DIR,
    DEFAULT_EMBED_DIR,
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_WORKERS,
    DEFAULT_MODEL,
    DEFAULT_QUERY_TEMPLATE_VERSION,
    DEFAULT_RETRIEVAL_TASK,
    DEFAULT_USE_BATCH_API,
    DEFAULT_USE_ENTERPRISE,
    ENV_API_KEY,
    ENV_USE_ENTERPRISE,
    EmbedResult,
    PageMetadata,
    StoreMetadata,
    get_doc_images_dir,
)

_IMAGE_MIME_BY_SUFFIX = {
    ".avif": "image/avif",
    ".bmp": "image/bmp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

_AUDIO_MIME_BY_SUFFIX = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
}

_VIDEO_MIME_BY_SUFFIX = {
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}

_TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
_PDF_SUFFIXES = {".pdf"}
_SUPPORTED_SUFFIXES = (
    _PDF_SUFFIXES
    | _TEXT_SUFFIXES
    | set(_IMAGE_MIME_BY_SUFFIX)
    | set(_AUDIO_MIME_BY_SUFFIX)
    | set(_VIDEO_MIME_BY_SUFFIX)
)

_TEXT_CHUNK_SIZE = 1500
_TEXT_CHUNK_OVERLAP = 200
_MEDIA_SEGMENT_COUNT = 3
_VIDEO_SEGMENT_WINDOWS = (("0s", "40s"), ("40s", "80s"), ("80s", "120s"))
_BATCH_MAX_REQUESTS = 32
_BATCH_MAX_INLINE_BYTES = 8 * 1024 * 1024
_BATCH_POLL_INTERVAL_SECONDS = 5.0

_BATCH_ACTIVE_STATES = {
    types.JobState.JOB_STATE_QUEUED,
    types.JobState.JOB_STATE_PENDING,
    types.JobState.JOB_STATE_RUNNING,
    types.JobState.JOB_STATE_CANCELLING,
    types.JobState.JOB_STATE_UPDATING,
}

_BATCH_SUCCESS_STATES = {
    types.JobState.JOB_STATE_SUCCEEDED,
    types.JobState.JOB_STATE_PARTIALLY_SUCCEEDED,
}


@dataclass(frozen=True)
class _PendingEmbedTask:
    page_id: str
    source_path: Path
    doc_hash: str
    kind: Literal["pdf", "image", "text", "audio", "video"]
    ordinal: int
    images_dir: Path | None = None
    text_chunk: str | None = None
    mime_type: str | None = None
    byte_range: tuple[int, int] | None = None
    video_offsets: tuple[str, str] | None = None


@dataclass(frozen=True)
class _PreparedEmbedRequest:
    task: _PendingEmbedTask
    content: types.Content
    image_cache_path: str
    payload_bytes: int


def _iter_supported_files(docs_dir: Path) -> list[Path]:
    """Return all supported files under *docs_dir*, recursively."""
    return sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES
    )


def _build_pending_embed_tasks(
    docs_dir: Path,
    *,
    embed_dir: Path,
    collection,
) -> list[_PendingEmbedTask]:
    """Plan all pending embedding tasks using the current store state."""
    from search_anything import store as _store  # noqa: PLC0415

    pending: list[_PendingEmbedTask] = []
    for source_path in _iter_supported_files(docs_dir):
        suffix = source_path.suffix.lower()
        doc_hash = compute_doc_hash(source_path)

        if suffix in _PDF_SUFFIXES:
            images_dir = get_doc_images_dir(embed_dir, doc_hash)
            with fitz.open(source_path) as doc:
                page_count = len(doc)
            for page_idx in range(page_count):
                page_id = f"{doc_hash}_{page_idx}"
                if not _store.page_exists(collection, page_id):
                    pending.append(
                        _PendingEmbedTask(
                            page_id=page_id,
                            source_path=source_path,
                            doc_hash=doc_hash,
                            kind="pdf",
                            ordinal=page_idx,
                            images_dir=images_dir,
                        )
                    )
            continue

        if suffix in _TEXT_SUFFIXES:
            for idx, chunk in enumerate(_chunk_text_file(source_path)):
                page_id = f"{doc_hash}_txt_{idx}"
                if not _store.page_exists(collection, page_id):
                    pending.append(
                        _PendingEmbedTask(
                            page_id=page_id,
                            source_path=source_path,
                            doc_hash=doc_hash,
                            kind="text",
                            ordinal=idx,
                            text_chunk=chunk,
                        )
                    )
            continue

        if suffix in _IMAGE_MIME_BY_SUFFIX:
            page_id = f"{doc_hash}_img_0"
            if not _store.page_exists(collection, page_id):
                pending.append(
                    _PendingEmbedTask(
                        page_id=page_id,
                        source_path=source_path,
                        doc_hash=doc_hash,
                        kind="image",
                        ordinal=0,
                        mime_type=_resolve_media_mime(source_path),
                    )
                )
            continue

        if suffix in _AUDIO_MIME_BY_SUFFIX:
            windows = _build_audio_byte_windows(source_path.stat().st_size)
            for idx, byte_range in enumerate(windows):
                page_id = f"{doc_hash}_aud_{idx}"
                if not _store.page_exists(collection, page_id):
                    pending.append(
                        _PendingEmbedTask(
                            page_id=page_id,
                            source_path=source_path,
                            doc_hash=doc_hash,
                            kind="audio",
                            ordinal=idx,
                            mime_type=_resolve_media_mime(source_path),
                            byte_range=byte_range,
                        )
                    )
            continue

        if suffix in _VIDEO_MIME_BY_SUFFIX:
            for idx, offsets in enumerate(_VIDEO_SEGMENT_WINDOWS):
                page_id = f"{doc_hash}_vid_{idx}"
                if not _store.page_exists(collection, page_id):
                    pending.append(
                        _PendingEmbedTask(
                            page_id=page_id,
                            source_path=source_path,
                            doc_hash=doc_hash,
                            kind="video",
                            ordinal=idx,
                            mime_type=_resolve_media_mime(source_path),
                            video_offsets=offsets,
                        )
                    )

    return pending


def _resolve_media_mime(path: Path) -> str:
    """Return a best-effort MIME type for supported non-text media files."""
    suffix = path.suffix.lower()
    if suffix in _IMAGE_MIME_BY_SUFFIX:
        return _IMAGE_MIME_BY_SUFFIX[suffix]
    if suffix in _AUDIO_MIME_BY_SUFFIX:
        return _AUDIO_MIME_BY_SUFFIX[suffix]
    if suffix in _VIDEO_MIME_BY_SUFFIX:
        return _VIDEO_MIME_BY_SUFFIX[suffix]
    raise ValueError(f"Unsupported media extension: {suffix}")


def _fallback_char_chunks(text: str, chunk_size: int) -> list[str]:
    """Split *text* into fixed-size chunks as a robust fallback."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def _apply_text_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Prefix each chunk with trailing context from the previous chunk."""
    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    merged: list[str] = []
    previous_source = ""
    for chunk in chunks:
        current = chunk.strip()
        if not current:
            continue
        if previous_source:
            prefix = previous_source[-overlap:]
            if prefix and not current.startswith(prefix):
                current = f"{prefix}\n{current}"
        merged.append(current)
        previous_source = chunk
    return merged


def _chunk_text_content(text: str) -> list[str]:
    """Chunk text with Chonkie's markdown recursive chunker."""
    clean_text = text.strip()
    if not clean_text:
        return []

    chunks: list[str] = []
    try:
        from chonkie import RecursiveChunker  # noqa: PLC0415

        try:
            chunker = RecursiveChunker.from_recipe(
                name="markdown",
                lang="en",
                tokenizer="character",
                chunk_size=_TEXT_CHUNK_SIZE,
                min_characters_per_chunk=24,
            )
        except Exception:  # noqa: BLE001
            chunker = RecursiveChunker(
                tokenizer="character",
                chunk_size=_TEXT_CHUNK_SIZE,
                min_characters_per_chunk=24,
            )

        raw_chunks = (
            chunker.chunk(clean_text)
            if hasattr(chunker, "chunk")
            else chunker(clean_text)
        )
        for raw_chunk in raw_chunks:
            if isinstance(raw_chunk, str):
                value = raw_chunk
            else:
                value = getattr(raw_chunk, "text", str(raw_chunk))
            value = value.strip()
            if value:
                chunks.append(value)
    except Exception:  # noqa: BLE001
        chunks = _fallback_char_chunks(clean_text, _TEXT_CHUNK_SIZE)

    return _apply_text_overlap(chunks, _TEXT_CHUNK_OVERLAP)


def _chunk_text_file(path: Path) -> list[str]:
    """Read and chunk a text or markdown file."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8", errors="ignore")
    return _chunk_text_content(text)


def _build_audio_byte_windows(total_size: int) -> list[tuple[int, int]]:
    """Return beginning/middle/end byte windows for audio segmentation."""
    if total_size <= 0:
        return []
    if total_size <= _MEDIA_SEGMENT_COUNT:
        return [(0, total_size)]

    window = max(total_size // _MEDIA_SEGMENT_COUNT, 1)
    starts = [
        0,
        max((total_size - window) // 2, 0),
        max(total_size - window, 0),
    ]

    windows: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for start in starts:
        end = min(start + window, total_size)
        if end <= start:
            continue
        item = (start, end)
        if item not in seen:
            seen.add(item)
            windows.append(item)
    return windows


def prepare_query_text(
    query: str,
    retrieval_task: str = DEFAULT_RETRIEVAL_TASK,
) -> str:
    """Format a query string using Gemini retrieval guidance."""
    normalized_task = retrieval_task.strip() or DEFAULT_RETRIEVAL_TASK
    return f"task: {normalized_task} | query: {query}"


def prepare_text_document(text: str, title: str | None = None) -> str:
    """Format text input using Gemini retrieval guidance for documents."""
    normalized_title = (title or "").strip() or "none"
    return f"title: {normalized_title} | text: {text}"


def _build_genai_client(api_key: str):
    """Return a configured google-genai client for embedding requests."""
    if DEFAULT_USE_ENTERPRISE:
        os.environ.setdefault(ENV_USE_ENTERPRISE, "True")
    return genai.Client(api_key=api_key)


def _build_image_content(image_bytes: bytes, *, mime_type: str) -> types.Content:
    """Build a Gemini content payload for image bytes."""
    return types.Content(
        parts=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type,
            )
        ]
    )


def _build_text_content(text: str) -> types.Content:
    """Build a Gemini content payload for plain text."""
    return types.Content(parts=[types.Part.from_text(text=text)])


def _build_media_content(
    file_bytes: bytes,
    *,
    mime_type: str,
    segment_label: str | None = None,
    video_offsets: tuple[str, str] | None = None,
) -> types.Content:
    """Build a Gemini content payload for non-text media bytes."""
    media_part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
    if video_offsets is not None:
        media_part.video_metadata = types.VideoMetadata(
            start_offset=video_offsets[0],
            end_offset=video_offsets[1],
            fps=1.0,
        )

    parts: list[types.Part] = []
    if segment_label:
        parts.append(types.Part.from_text(text=f"segment: {segment_label}"))
    parts.append(media_part)
    return types.Content(parts=parts)


def _segment_label(ordinal: int) -> str:
    """Return a stable beginning/middle/end label for segmented media."""
    labels = ("beginning", "middle", "end")
    return labels[min(ordinal, _MEDIA_SEGMENT_COUNT - 1)]


def _prepare_pending_embed_request(
    task: _PendingEmbedTask,
    *,
    dpi: int,
    image_format: str,
) -> _PreparedEmbedRequest:
    """Resolve one pending task into a batchable Gemini content payload."""
    if task.kind == "pdf":
        base64_str, image_path = render_page_image(
            task.source_path,
            task.ordinal,
            dpi,
            image_format,
            task.images_dir,
        )
        image_bytes = base64.b64decode(base64_str)
        mime_type = "image/jpeg" if image_format == "jpeg" else "image/png"
        content = _build_image_content(image_bytes, mime_type=mime_type)
        return _PreparedEmbedRequest(
            task=task,
            content=content,
            image_cache_path=str(image_path),
            payload_bytes=len(image_bytes),
        )

    if task.kind == "image":
        image_bytes = task.source_path.read_bytes()
        content = _build_image_content(
            image_bytes,
            mime_type=task.mime_type or _resolve_media_mime(task.source_path),
        )
        return _PreparedEmbedRequest(
            task=task,
            content=content,
            image_cache_path=str(task.source_path),
            payload_bytes=len(image_bytes),
        )

    if task.kind == "text":
        prepared = prepare_text_document(task.text_chunk or "", title=task.source_path.name)
        encoded = prepared.encode("utf-8")
        return _PreparedEmbedRequest(
            task=task,
            content=_build_text_content(prepared),
            image_cache_path="",
            payload_bytes=len(encoded),
        )

    if task.kind == "audio":
        file_bytes = task.source_path.read_bytes()
        if task.byte_range is not None:
            start, end = task.byte_range
            segment_bytes = file_bytes[start:end]
        else:
            segment_bytes = file_bytes
        if not segment_bytes:
            segment_bytes = file_bytes
        label = _segment_label(task.ordinal)
        content = _build_media_content(
            segment_bytes,
            mime_type=task.mime_type or "audio/wav",
            segment_label=label,
        )
        return _PreparedEmbedRequest(
            task=task,
            content=content,
            image_cache_path="",
            payload_bytes=len(segment_bytes) + len(label.encode("utf-8")),
        )

    if task.kind == "video":
        video_bytes = task.source_path.read_bytes()
        label = _segment_label(task.ordinal)
        content = _build_media_content(
            video_bytes,
            mime_type=task.mime_type or "video/mp4",
            segment_label=label,
            video_offsets=task.video_offsets,
        )
        return _PreparedEmbedRequest(
            task=task,
            content=content,
            image_cache_path="",
            payload_bytes=len(video_bytes) + len(label.encode("utf-8")),
        )

    raise ValueError(f"Unsupported task kind: {task.kind}")


def _prepare_pending_embed_requests(
    tasks: list[_PendingEmbedTask],
    *,
    dpi: int,
    image_format: str,
    max_workers: int,
) -> list[_PreparedEmbedRequest]:
    """Prepare one candidate batch worth of requests with local concurrency."""
    if not tasks:
        return []

    if max_workers <= 1 or len(tasks) == 1:
        return [
            _prepare_pending_embed_request(task, dpi=dpi, image_format=image_format)
            for task in tasks
        ]

    worker_count = min(max_workers, len(tasks))

    def _prepare(task: _PendingEmbedTask) -> _PreparedEmbedRequest:
        return _prepare_pending_embed_request(task, dpi=dpi, image_format=image_format)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(_prepare, tasks))


def _iter_prepared_batch_chunks(
    prepared_requests: list[_PreparedEmbedRequest],
):
    """Yield inline batch chunks within conservative request-count/size limits."""
    chunk: list[_PreparedEmbedRequest] = []
    payload_bytes = 0

    for prepared in prepared_requests:
        request_bytes = max(prepared.payload_bytes, 1)
        exceeds_count = len(chunk) >= _BATCH_MAX_REQUESTS
        exceeds_bytes = bool(chunk) and (
            payload_bytes + request_bytes > _BATCH_MAX_INLINE_BYTES
        )
        if exceeds_count or exceeds_bytes:
            yield chunk
            chunk = []
            payload_bytes = 0

        chunk.append(prepared)
        payload_bytes += request_bytes

    if chunk:
        yield chunk


def _await_batch_job(client, batch_job):
    """Poll a Gemini batch job until it reaches a terminal state."""
    current = batch_job
    batch_name = getattr(current, "name", "")
    if not batch_name:
        raise RuntimeError("Batch job did not return a job name.")

    first_poll = True
    while True:
        state = getattr(current, "state", None)
        if state in _BATCH_SUCCESS_STATES:
            return current
        if state not in _BATCH_ACTIVE_STATES:
            return current

        if not first_poll:
            time.sleep(_BATCH_POLL_INTERVAL_SECONDS)

        current = client.batches.get(name=batch_name)
        first_poll = False


def _build_batch_embed_result(
    prepared: _PreparedEmbedRequest,
    *,
    embedding: list[float],
    settings_hash: str,
) -> EmbedResult:
    """Create a store-ready result record from one prepared batch response."""
    metadata: PageMetadata = {
        "doc_path": str(prepared.task.source_path),
        "page_number": prepared.task.ordinal + 1,
        "doc_hash": prepared.task.doc_hash,
        "settings_hash": settings_hash,
        "image_cache_path": prepared.image_cache_path,
    }
    return EmbedResult(
        page_id=prepared.task.page_id,
        embedding=embedding,
        metadata=metadata,
    )


def _build_task_failure(
    task: _PendingEmbedTask,
    *,
    max_retries: int,
    detail: str,
) -> RuntimeError:
    """Build a consistent task-level failure exception."""
    suffix = f": {detail}" if detail else ""
    return RuntimeError(
        f"Task '{task.page_id}' from '{task.source_path.name}' failed after "
        f"{max_retries} attempt(s){suffix}"
    )


def _submit_interactive_embedding(
    prepared: _PreparedEmbedRequest,
    *,
    model: str,
    api_key: str,
    dimensions: int,
) -> list[float]:
    """Embed one prepared request on the regular synchronous Gemini API."""
    client = _build_genai_client(api_key)
    response = client.models.embed_content(
        model=model,
        contents=[prepared.content],
        config=types.EmbedContentConfig(output_dimensionality=dimensions),
    )
    return _extract_embedding_values(response)


def _submit_embedding_batch(
    client,
    *,
    model: str,
    prepared_chunk: list[_PreparedEmbedRequest],
    dimensions: int,
):
    """Create one Gemini embeddings batch job for a prepared chunk."""
    try:
        return client.batches.create_embeddings(
            model=model,
            src=types.EmbeddingsBatchJobSource(
                inlined_requests=types.EmbedContentBatch(
                    contents=[prepared.content for prepared in prepared_chunk],
                    config=types.EmbedContentConfig(
                        output_dimensionality=dimensions,
                    ),
                )
            ),
            config=types.CreateEmbeddingsBatchJobConfig(
                display_name="search-anything-embed"
            ),
        )
    except ValueError as exc:
        if "does not support batches.create_embeddings" in str(exc):
            raise RuntimeError(
                "Gemini batch embeddings are only available through the Gemini "
                "Developer API. Leave GOOGLE_GENAI_USE_ENTERPRISE unset for "
                "document embedding."
            ) from exc
        raise


def _extract_embedding_values(response) -> list[float]:
    """Return the first embedding values list from a google-genai response."""
    return list(response.embeddings[0].values)


def compute_doc_hash(pdf_path: Path | str) -> str:
    """Return the SHA-256 hex digest of a file's raw bytes.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        64-character lowercase hex string.
    """
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()


def compute_settings_hash(
    *,
    model: str | None = None,
    dpi: int | None = None,
    image_format: str | None = None,
    dimensions: int | None = None,
    retrieval_task: str = DEFAULT_RETRIEVAL_TASK,
    query_template_version: str = DEFAULT_QUERY_TEMPLATE_VERSION,
    document_template_version: str = DEFAULT_DOCUMENT_TEMPLATE_VERSION,
    store_metadata: StoreMetadata | None = None,
) -> str:
    """Return a stable SHA-256 hex digest for the persisted embedding profile.

    The returned hash matches the store profile hash used for query caching
    and persisted page metadata.

    Args:
        model: Embedding model identifier.
        dpi: Page render resolution.
        image_format: Image format used for rendering (``"png"`` or ``"jpeg"``).
        dimensions: Number of embedding dimensions requested.
        retrieval_task: Persisted retrieval task for query formatting.
        query_template_version: Persisted query template version marker.
        document_template_version: Persisted document template version marker.
        store_metadata: Full persisted store profile. When provided, explicit
            setting args are ignored.

    Returns:
        64-character lowercase hex string.
    """
    from search_anything.store import build_store_metadata, compute_store_profile_hash  # noqa: PLC0415

    if store_metadata is None:
        if None in {model, dpi, image_format, dimensions}:
            raise TypeError(
                "Either store_metadata or model/dpi/image_format/dimensions must be provided."
            )
        store_metadata = build_store_metadata(
            model=str(model),
            dimensions=int(dimensions),
            dpi=int(dpi),
            image_format=str(image_format),
            retrieval_task=retrieval_task,
            query_template_version=query_template_version,
            document_template_version=document_template_version,
        )

    return compute_store_profile_hash(store_metadata)


def render_page_image(
    pdf_path: Path | str,
    page_idx: int,
    dpi: int = DEFAULT_DPI,
    image_format: str = DEFAULT_IMAGE_FORMAT,
    images_dir: Path | None = None,
) -> tuple[str, Path]:
    """Render a single PDF page to an image, optionally cache it, and return it.

    Args:
        pdf_path: Path to the source PDF file.
        page_idx: Zero-based page index to render.
        dpi: Render resolution in dots per inch.
        image_format: Output image format – ``"png"`` (default) or ``"jpeg"``.
        images_dir: Per-document image cache directory.  When provided the
            rendered image is written to ``images_dir/page_{page_idx}.<ext>``.
            When ``None`` the image is not persisted and the returned path is
            a relative filename with no parent directory.

    Returns:
        ``(base64_str, saved_path)`` where *base64_str* is the base64-encoded
        image bytes and *saved_path* is the ``Path`` where the image was
        written (or would be written if *images_dir* were provided).

    Raises:
        ValueError: If *image_format* is not ``"png"`` or ``"jpeg"``.
        fitz.FileNotFoundError: If *pdf_path* does not exist.
        IndexError: If *page_idx* is out of range for the document.
    """
    if image_format not in {"png", "jpeg"}:
        raise ValueError(
            f"Unsupported image format {image_format!r}. Must be 'png' or 'jpeg'."
        )

    pdf_path = Path(pdf_path)
    ext = "jpg" if image_format == "jpeg" else "png"
    fitz_output = "jpeg" if image_format == "jpeg" else "png"

    with fitz.open(pdf_path) as doc:
        page = doc[page_idx]
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
        image_bytes = pix.tobytes(output=fitz_output)

    base64_str = base64.b64encode(image_bytes).decode("utf-8")

    if images_dir is not None:
        images_dir = Path(images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        saved_path = images_dir / f"page_{page_idx + 1}.{ext}"
        saved_path.write_bytes(image_bytes)
    else:
        saved_path = Path(f"page_{page_idx + 1}.{ext}")

    return base64_str, saved_path


def embed_image_page(
    base64_str: str,
    *,
    model: str,
    api_key: str,
    dimensions: int,
    image_format: str = DEFAULT_IMAGE_FORMAT,
    mime_type: str | None = None,
) -> list[float]:
    """Embed a single page image using the Google Gemini API.

    Args:
        base64_str: Base64-encoded page image.
        model: Embedding model identifier (e.g. ``"gemini-embedding-2"``).
        api_key: Google API key.
        dimensions: Number of embedding dimensions to request.
        image_format: Image format used to construct the MIME type.

    Returns:
        Embedding vector as a list of floats.
    """
    mime = mime_type or ("image/jpeg" if image_format == "jpeg" else "image/png")
    image_bytes = base64.b64decode(base64_str)
    content = _build_image_content(image_bytes, mime_type=mime)
    client = _build_genai_client(api_key)
    response = client.models.embed_content(
        model=model,
        contents=[content],
        config=types.EmbedContentConfig(output_dimensionality=dimensions),
    )
    return _extract_embedding_values(response)


def embed_text_document(
    text: str,
    *,
    title: str,
    model: str,
    api_key: str,
    dimensions: int,
) -> list[float]:
    """Embed document text with Gemini-recommended retrieval formatting."""
    prepared = prepare_text_document(text, title=title)
    client = _build_genai_client(api_key)
    response = client.models.embed_content(
        model=model,
        contents=[prepared],
        config=types.EmbedContentConfig(output_dimensionality=dimensions),
    )
    return _extract_embedding_values(response)


def _embed_media_part(
    file_bytes: bytes,
    *,
    mime_type: str,
    model: str,
    api_key: str,
    dimensions: int,
    segment_label: str | None = None,
    video_offsets: tuple[str, str] | None = None,
) -> list[float]:
    """Embed a non-text media part (image/audio/video)."""
    content = _build_media_content(
        file_bytes,
        mime_type=mime_type,
        segment_label=segment_label,
        video_offsets=video_offsets,
    )
    client = _build_genai_client(api_key)
    response = client.models.embed_content(
        model=model,
        contents=[content],
        config=types.EmbedContentConfig(output_dimensionality=dimensions),
    )
    return _extract_embedding_values(response)


def embed_text_query(
    text: str,
    *,
    model: str,
    api_key: str,
    dimensions: int,
    retrieval_task: str = DEFAULT_RETRIEVAL_TASK,
) -> list[float]:
    """Embed a text query using the Google Gemini API.

    Query text is prefixed with the retrieval task instruction recommended
    for Gemini Embedding 2 search use-cases.

    Args:
        text: Query string to embed.
        model: Embedding model identifier.
        api_key: Google API key.
        dimensions: Number of embedding dimensions to request.

    Returns:
        Embedding vector as a list of floats.
    """
    prepared = prepare_query_text(text, retrieval_task=retrieval_task)
    client = _build_genai_client(api_key)
    response = client.models.embed_content(
        model=model,
        contents=[prepared],
        config=types.EmbedContentConfig(output_dimensionality=dimensions),
    )
    return _extract_embedding_values(response)


def embed_all_pdfs(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    embed_dir: Path = DEFAULT_EMBED_DIR,
    *,
    api_key: str | None = None,
    model: str | None = None,
    dpi: int | None = None,
    image_format: str | None = None,
    dimensions: int | None = None,
    retrieval_task: str | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[EmbedResult]:
    """Embed all unprocessed supported files in *docs_dir* into ChromaDB.

    Supported types are discovered recursively under *docs_dir*:
    PDF, image, text/markdown, audio, and video. Existing vectors are skipped
    by stable IDs so the ingestion remains incremental across repeated runs.

    Document ingestion uses Gemini's Batch API only when the persisted store
    profile has ``use_batch_api=True``. Query embedding always remains on the
    regular synchronous API in :func:`embed_text_query` to keep search latency low.

    Args:
        docs_dir: Directory containing source files.
        embed_dir: Root directory for embedding artefacts (image cache + DB).
        api_key: Google API key; overrides the ``GOOGLE_API_KEY``
            environment variable and any ``.env`` file.
        model: Optional runtime check against the stored embedding model.
        dpi: Optional runtime check against the stored PDF render DPI.
        image_format: Optional runtime check against the stored image format.
        dimensions: Optional runtime check against the stored embedding dimensions.
        retrieval_task: Optional runtime check against the stored retrieval task.
        max_workers: Worker count for local preprocessing and non-batch requests.
        max_retries: Number of attempts per task before raising an error.

    Returns:
        List of :class:`~search_anything.contract.EmbedResult` dicts for newly
        embedded tasks (already-present tasks are not included).

    Raises:
        ValueError: If *api_key* cannot be resolved or *max_workers* < 1.
        FileNotFoundError: If *docs_dir* does not exist.
        RuntimeError: If any task fails after all retries are exhausted.
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    dotenv.load_dotenv()
    resolved_key = (api_key or os.environ.get(ENV_API_KEY, "")).strip()
    if not resolved_key:
        raise ValueError(
            f"{ENV_API_KEY} is required. Set it in your environment, "
            f"pass --api-key, or add {ENV_API_KEY}=<key> to a .env file."
        )

    # Lazy import so embed.py stays testable without a full store implementation.
    from search_anything import store as _store  # noqa: PLC0415

    docs_dir = Path(docs_dir)
    embed_dir = Path(embed_dir)

    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    stored_profile = _store.require_store_metadata(embed_dir)
    _store.ensure_store_compatibility(
        embed_dir,
        model=stored_profile["model"] if model is None else model,
        dimensions=stored_profile["dimensions"] if dimensions is None else dimensions,
        dpi=stored_profile["dpi"] if dpi is None else dpi,
        image_format=(
            stored_profile["image_format"] if image_format is None else image_format
        ),
        retrieval_task=(
            stored_profile["retrieval_task"]
            if retrieval_task is None
            else retrieval_task
        ),
        use_batch_api=stored_profile.get("use_batch_api", DEFAULT_USE_BATCH_API),
        query_template_version=stored_profile["query_template_version"],
        document_template_version=stored_profile["document_template_version"],
        initialize_if_missing=False,
    )

    model = stored_profile["model"]
    dpi = stored_profile["dpi"]
    image_format = stored_profile["image_format"]
    dimensions = stored_profile["dimensions"]
    use_batch_api = stored_profile.get("use_batch_api", DEFAULT_USE_BATCH_API)

    source_files = _iter_supported_files(docs_dir)
    if not source_files:
        return []

    settings_hash = compute_settings_hash(store_metadata=stored_profile)
    collection = _store.get_collection(embed_dir)

    pending = _build_pending_embed_tasks(
        docs_dir,
        embed_dir=embed_dir,
        collection=collection,
    )

    if not pending:
        return []
    results: list[EmbedResult] = []
    attempts = {task.page_id: 0 for task in pending}
    pending_queue = list(pending)

    if not use_batch_api:
        with tqdm(total=len(pending), desc="Embedding tasks", leave=False) as pbar:
            while pending_queue:
                candidate_tasks = pending_queue[:_BATCH_MAX_REQUESTS]
                pending_queue = pending_queue[_BATCH_MAX_REQUESTS:]
                prepared_candidate = _prepare_pending_embed_requests(
                    candidate_tasks,
                    dpi=dpi,
                    image_format=image_format,
                    max_workers=max_workers,
                )
                worker_count = min(max_workers, len(prepared_candidate))
                with ThreadPoolExecutor(max_workers=worker_count) as executor:
                    futures = {}
                    for prepared in prepared_candidate:
                        attempts[prepared.task.page_id] += 1
                        futures[
                            executor.submit(
                                _submit_interactive_embedding,
                                prepared,
                                model=model,
                                api_key=resolved_key,
                                dimensions=dimensions,
                            )
                        ] = prepared

                    retry_tasks: list[_PendingEmbedTask] = []
                    for future in as_completed(futures):
                        prepared = futures[future]
                        try:
                            embedding = future.result()
                        except Exception as exc:  # noqa: BLE001
                            if attempts[prepared.task.page_id] < max_retries:
                                retry_tasks.append(prepared.task)
                                continue

                            detail = f"{type(exc).__name__}: {exc}"
                            raise _build_task_failure(
                                prepared.task,
                                max_retries=max_retries,
                                detail=detail,
                            ) from exc

                        result = _build_batch_embed_result(
                            prepared,
                            embedding=embedding,
                            settings_hash=settings_hash,
                        )
                        _store.upsert_page(
                            collection,
                            result["page_id"],
                            result["embedding"],
                            result["metadata"],
                        )
                        results.append(result)
                        pbar.update(1)

                    pending_queue = retry_tasks + pending_queue

        return results

    client = _build_genai_client(resolved_key)
    with tqdm(total=len(pending), desc="Embedding tasks", leave=False) as pbar:
        while pending_queue:
            candidate_tasks = pending_queue[:_BATCH_MAX_REQUESTS]
            pending_queue = pending_queue[_BATCH_MAX_REQUESTS:]
            prepared_candidate = _prepare_pending_embed_requests(
                candidate_tasks,
                dpi=dpi,
                image_format=image_format,
                max_workers=max_workers,
            )

            for prepared_chunk in _iter_prepared_batch_chunks(prepared_candidate):
                for prepared in prepared_chunk:
                    attempts[prepared.task.page_id] += 1

                try:
                    batch_job = _submit_embedding_batch(
                        client,
                        model=model,
                        prepared_chunk=prepared_chunk,
                        dimensions=dimensions,
                    )
                    batch_job = _await_batch_job(client, batch_job)
                    if batch_job.state not in _BATCH_SUCCESS_STATES:
                        raise RuntimeError(
                            f"Batch job ended in state {batch_job.state}: "
                            f"{getattr(batch_job, 'error', None)}"
                        )
                    responses = list(
                        getattr(batch_job.dest, "inlined_embed_content_responses", None)
                        or []
                    )
                    if len(responses) != len(prepared_chunk):
                        raise RuntimeError(
                            "Batch job returned "
                            f"{len(responses)} response(s) for "
                            f"{len(prepared_chunk)} request(s)."
                        )
                except Exception as exc:  # noqa: BLE001
                    retryable = [
                        prepared.task
                        for prepared in prepared_chunk
                        if attempts[prepared.task.page_id] < max_retries
                    ]
                    exhausted = [
                        prepared.task
                        for prepared in prepared_chunk
                        if attempts[prepared.task.page_id] >= max_retries
                    ]
                    pending_queue = retryable + pending_queue
                    if exhausted:
                        detail = f"{type(exc).__name__}: {exc}"
                        raise _build_task_failure(
                            exhausted[0],
                            max_retries=max_retries,
                            detail=detail,
                        ) from exc
                    continue

                for prepared, response in zip(prepared_chunk, responses):
                    response_obj = getattr(response, "response", None)
                    error_obj = getattr(response, "error", None)
                    embedding_obj = getattr(response_obj, "embedding", None)
                    if error_obj is not None or embedding_obj is None:
                        if attempts[prepared.task.page_id] < max_retries:
                            pending_queue.append(prepared.task)
                            continue

                        error_detail = (
                            str(error_obj)
                            if error_obj is not None
                            else "Batch response did not include an embedding."
                        )
                        raise _build_task_failure(
                            prepared.task,
                            max_retries=max_retries,
                            detail=error_detail,
                        )

                    result = _build_batch_embed_result(
                        prepared,
                        embedding=list(embedding_obj.values),
                        settings_hash=settings_hash,
                    )
                    _store.upsert_page(
                        collection,
                        result["page_id"],
                        result["embedding"],
                        result["metadata"],
                    )
                    results.append(result)
                    pbar.update(1)

    return results
