"""ChromaDB vector store for search-anything."""

from __future__ import annotations

import hashlib
import json
import shutil
import string
from pathlib import Path

import chromadb

from search_anything.contract import (
    DEFAULT_DIMENSIONS,
    DEFAULT_DOCUMENT_TEMPLATE_VERSION,
    DEFAULT_DPI,
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_MODEL,
    DEFAULT_QUERY_TEMPLATE_VERSION,
    DEFAULT_RETRIEVAL_TASK,
    DEFAULT_USE_BATCH_API,
    EMBEDDING_PROVIDER,
    STORE_SCHEMA_VERSION,
    StoreMetadata,
    get_db_dir,
    get_images_dir,
)

_QUERY_CACHE_FILE = "query_cache.json"
_STORE_META_FILE = "store_meta.json"


# ---------------------------------------------------------------------------
# Query embedding cache
# ---------------------------------------------------------------------------


def normalize_query(query: str) -> str:
    """Lowercase *query* and strip all punctuation characters.

    Two queries are considered identical if their normalized forms match,
    so repeated searches like ``"cats!"`` and ``"Cats"`` share one cached
    embedding.

    Args:
        query: Raw query string entered by the user.

    Returns:
        Lowercased string with all ``string.punctuation`` characters removed.
    """
    table = str.maketrans("", "", string.punctuation)
    return query.lower().translate(table)


def _query_cache_key(normalized: str, profile_hash: str) -> str:
    """Return a stable SHA-256 hex key for a normalized query + profile hash.

    Using a hash keeps the JSON file tidy regardless of query length.

    Args:
        normalized: Output of :func:`normalize_query`.
        profile_hash: Stable hash derived from the persisted store profile.

    Returns:
        64-character lowercase hex string.
    """
    # Null-byte separators prevent cross-field collisions
    payload = f"{normalized}\x00{profile_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _store_meta_path(embed_dir: Path) -> Path:
    """Return the path to the persisted store metadata file."""
    return embed_dir / _STORE_META_FILE


def build_store_metadata(
    *,
    model: str = DEFAULT_MODEL,
    dimensions: int = DEFAULT_DIMENSIONS,
    dpi: int = DEFAULT_DPI,
    image_format: str = DEFAULT_IMAGE_FORMAT,
    retrieval_task: str = DEFAULT_RETRIEVAL_TASK,
    use_batch_api: bool = DEFAULT_USE_BATCH_API,
    query_template_version: str = DEFAULT_QUERY_TEMPLATE_VERSION,
    document_template_version: str = DEFAULT_DOCUMENT_TEMPLATE_VERSION,
) -> StoreMetadata:
    """Build the persisted embedding-store profile."""
    return {
        "provider": EMBEDDING_PROVIDER,
        "schema_version": STORE_SCHEMA_VERSION,
        "model": model,
        "dimensions": dimensions,
        "dpi": dpi,
        "image_format": image_format,
        "retrieval_task": retrieval_task,
        "use_batch_api": use_batch_api,
        "query_template_version": query_template_version,
        "document_template_version": document_template_version,
    }


def compute_store_profile_hash(metadata: StoreMetadata) -> str:
    """Return a stable SHA-256 hex digest for the full persisted profile."""
    serialized = json.dumps(
        metadata,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _legacy_profile_hash(model: str, dimensions: int) -> str:
    """Return the legacy cache discriminator used before store-scoped profiles."""
    payload = f"legacy\x00{model}\x00{dimensions}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_profile_hash(
    *,
    profile_hash: str | None,
    model: str | None,
    dimensions: int | None,
) -> str:
    """Resolve the cache discriminator, preferring the full store profile hash."""
    if profile_hash is not None:
        return profile_hash
    if model is None or dimensions is None:
        raise TypeError(
            "Either profile_hash or both model and dimensions must be provided."
        )
    return _legacy_profile_hash(model, dimensions)


def load_store_metadata(embed_dir: Path) -> StoreMetadata | None:
    """Load store metadata from disk, returning ``None`` when absent."""
    path = _store_meta_path(embed_dir)
    if not path.exists():
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Corrupt store metadata file: {path}") from exc

    if not isinstance(raw, dict):
        raise RuntimeError(f"Invalid store metadata format in: {path}")

    required = {
        "provider",
        "schema_version",
        "model",
        "dimensions",
        "dpi",
        "image_format",
        "retrieval_task",
        "query_template_version",
        "document_template_version",
    }
    missing = required.difference(raw)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise RuntimeError(
            f"Store metadata file is missing required keys ({missing_str}): {path}"
        )

    dimensions = raw["dimensions"]
    if not isinstance(dimensions, int):
        raise RuntimeError(f"Store metadata dimensions must be int in: {path}")

    dpi = raw["dpi"]
    if not isinstance(dpi, int):
        raise RuntimeError(f"Store metadata dpi must be int in: {path}")

    use_batch_api = raw.get("use_batch_api", DEFAULT_USE_BATCH_API)
    if not isinstance(use_batch_api, bool):
        raise RuntimeError(f"Store metadata use_batch_api must be bool in: {path}")

    return {
        "provider": str(raw["provider"]),
        "schema_version": str(raw["schema_version"]),
        "model": str(raw["model"]),
        "dimensions": dimensions,
        "dpi": dpi,
        "image_format": str(raw["image_format"]),
        "retrieval_task": str(raw["retrieval_task"]),
        "use_batch_api": use_batch_api,
        "query_template_version": str(raw["query_template_version"]),
        "document_template_version": str(raw["document_template_version"]),
    }


def require_store_metadata(embed_dir: Path) -> StoreMetadata:
    """Load store metadata and fail fast when the store has not been initialized."""
    metadata = load_store_metadata(embed_dir)
    if metadata is None:
        raise RuntimeError(
            "Store metadata not found. Run 'search init' for this embeddings directory "
            f"first: {embed_dir}"
        )
    return metadata


def save_store_metadata(embed_dir: Path, metadata: StoreMetadata) -> None:
    """Persist store metadata under the embeddings directory."""
    embed_dir.mkdir(parents=True, exist_ok=True)
    _store_meta_path(embed_dir).write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def ensure_store_compatibility(
    embed_dir: Path,
    *,
    model: str = DEFAULT_MODEL,
    dimensions: int = DEFAULT_DIMENSIONS,
    dpi: int = DEFAULT_DPI,
    image_format: str = DEFAULT_IMAGE_FORMAT,
    retrieval_task: str = DEFAULT_RETRIEVAL_TASK,
    use_batch_api: bool = DEFAULT_USE_BATCH_API,
    query_template_version: str = DEFAULT_QUERY_TEMPLATE_VERSION,
    document_template_version: str = DEFAULT_DOCUMENT_TEMPLATE_VERSION,
    initialize_if_missing: bool = True,
) -> StoreMetadata:
    """Validate store metadata and fail fast on incompatible embedding settings.

    If metadata is missing, this initializes it with the current expected values.
    """
    expected = build_store_metadata(
        model=model,
        dimensions=dimensions,
        dpi=dpi,
        image_format=image_format,
        retrieval_task=retrieval_task,
        use_batch_api=use_batch_api,
        query_template_version=query_template_version,
        document_template_version=document_template_version,
    )
    existing = load_store_metadata(embed_dir)

    if existing is None:
        if not initialize_if_missing:
            raise RuntimeError(
                "Store metadata not found. Run 'search init' for this embeddings "
                f"directory first: {embed_dir}"
            )
        save_store_metadata(embed_dir, expected)
        return expected

    mismatches: list[str] = []
    for key, value in expected.items():
        if existing[key] != value:
            mismatches.append(f"{key}: expected {value!r}, found {existing[key]!r}")

    if mismatches:
        details = "; ".join(mismatches)
        raise RuntimeError(
            "Store metadata mismatch detected. "
            f"{details}. Use a new embed_dir or run 'search reset-store' and "
            "'search init' to rebuild with a new profile."
        )

    return existing


def load_query_cache(embed_dir: Path) -> dict[str, list[float]]:
    """Load the persisted query-embedding cache from *embed_dir*.

    Args:
        embed_dir: Root embeddings directory.

    Returns:
        Dict mapping cache keys to embedding vectors.  Returns ``{}`` if the
        cache file does not yet exist or cannot be parsed.
    """
    cache_path = embed_dir / _QUERY_CACHE_FILE
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_query_cache(embed_dir: Path, cache: dict[str, list[float]]) -> None:
    """Persist *cache* to *embed_dir*.

    Args:
        embed_dir: Root embeddings directory.
        cache: Dict mapping cache keys to embedding vectors.
    """
    cache_path = embed_dir / _QUERY_CACHE_FILE
    cache_path.write_text(
        json.dumps(cache, separators=(",", ":")),
        encoding="utf-8",
    )


def get_cached_embedding(
    embed_dir: Path,
    query: str,
    model: str | None = None,
    dimensions: int | None = None,
    *,
    profile_hash: str | None = None,
    cache: dict[str, list[float]] | None = None,
) -> list[float] | None:
    """Return the cached embedding for *query*, or ``None`` on a cache miss.

    Args:
        embed_dir: Root embeddings directory (used to load the cache when
            *cache* is ``None``).
        query: Raw query string.
        model: Legacy embedding model identifier used only when *profile_hash*
            is not provided.
        dimensions: Legacy embedding dimensionality used only when
            *profile_hash* is not provided.
        profile_hash: Preferred cache discriminator derived from the full
            persisted store profile.
        cache: Optional pre-loaded cache dict.  Avoids a redundant file read
            when the caller already holds the cache.

    Returns:
        The cached embedding vector, or ``None`` if not present.
    """
    if cache is None:
        cache = load_query_cache(embed_dir)
    resolved_profile_hash = _resolve_profile_hash(
        profile_hash=profile_hash,
        model=model,
        dimensions=dimensions,
    )
    key = _query_cache_key(normalize_query(query), resolved_profile_hash)
    return cache.get(key)


def set_cached_embedding(
    embed_dir: Path,
    query: str,
    model: str | None = None,
    dimensions: int | None = None,
    embedding: list[float] | None = None,
    *,
    profile_hash: str | None = None,
    cache: dict[str, list[float]] | None = None,
) -> dict[str, list[float]]:
    """Store *embedding* in the cache and persist it, then return the updated cache.

    Args:
        embed_dir: Root embeddings directory.
        query: Raw query string.
        model: Legacy embedding model identifier used only when *profile_hash*
            is not provided.
        dimensions: Legacy embedding dimensionality used only when
            *profile_hash* is not provided.
        embedding: Embedding vector to cache.
        profile_hash: Preferred cache discriminator derived from the full
            persisted store profile.
        cache: Optional pre-loaded cache dict.  Avoids a redundant file read
            when the caller already holds the cache.

    Returns:
        The updated cache dict (mutated in-place when *cache* is provided).
    """
    if embedding is None:
        raise TypeError("embedding must be provided")
    if cache is None:
        cache = load_query_cache(embed_dir)
    resolved_profile_hash = _resolve_profile_hash(
        profile_hash=profile_hash,
        model=model,
        dimensions=dimensions,
    )
    key = _query_cache_key(normalize_query(query), resolved_profile_hash)
    cache[key] = embedding
    save_query_cache(embed_dir, cache)
    return cache


# ---------------------------------------------------------------------------
# ChromaDB collection helpers
# ---------------------------------------------------------------------------

_COLLECTION_NAME = "pdf_pages"


def get_collection(embed_dir: Path):
    """Open or create the persistent ChromaDB collection.

    Args:
        embed_dir: Root embeddings directory.  The database is stored at
            ``embed_dir/db/``.

    Returns:
        A ChromaDB ``Collection`` object.
    """
    db_dir = get_db_dir(embed_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    return client.get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def page_exists(collection, page_id: str) -> bool:
    """Return whether a page embedding already exists in the collection.

    Args:
        collection: ChromaDB ``Collection`` object.
        page_id: Composite page identifier ``"{doc_hash}_{page_idx}"``.

    Returns:
        ``True`` if the page is present, ``False`` otherwise.
    """
    result = collection.get(ids=[page_id], include=[])
    return len(result["ids"]) > 0


def upsert_page(
    collection,
    page_id: str,
    embedding: list[float],
    metadata: dict,
) -> None:
    """Insert or replace a page embedding in the collection.

    Args:
        collection: ChromaDB ``Collection`` object.
        page_id: Composite page identifier ``"{doc_hash}_{page_idx}"``.
        embedding: Embedding vector.
        metadata: Metadata dict conforming to
            :class:`~search_anything.contract.PageMetadata`.
    """
    collection.upsert(
        ids=[page_id],
        embeddings=[embedding],
        metadatas=[metadata],
    )


def search(
    collection,
    query_embedding: list[float],
    n_results: int = 5,
) -> list[dict]:
    """Query the collection and return the closest page embeddings.

    Args:
        collection: ChromaDB ``Collection`` object.
        query_embedding: Query vector (same dimensionality as stored embeddings).
        n_results: Maximum number of results to return.

    Returns:
        List of dicts conforming to :class:`~search_anything.contract.SearchResult`.
    """
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )
    return [
        {"page_id": page_id, "metadata": metadata, "distance": distance}
        for page_id, metadata, distance in zip(
            result["ids"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def reset_store(embed_dir: Path, *, remove_images: bool = True) -> list[Path]:
    """Remove persistent store artifacts and return the removed paths."""
    targets: list[Path] = [
        get_db_dir(embed_dir),
        embed_dir / _QUERY_CACHE_FILE,
        _store_meta_path(embed_dir),
    ]
    if remove_images:
        targets.append(get_images_dir(embed_dir))

    removed: list[Path] = []
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target)
            removed.append(target)
        elif target.is_file():
            target.unlink()
            removed.append(target)

    return removed
