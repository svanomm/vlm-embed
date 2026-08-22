"""Unit tests for search_anything.embed."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import fitz
import pytest
from google.genai import types as genai_types

from search_anything.embed import (
    _AUDIO_MIME_BY_SUFFIX,
    _IMAGE_MIME_BY_SUFFIX,
    _PDF_SUFFIXES,
    _TEXT_SUFFIXES,
    _VIDEO_MIME_BY_SUFFIX,
    _build_genai_client,
    _build_pending_embed_tasks,
    compute_doc_hash,
    compute_settings_hash,
    embed_all_pdfs,
    embed_image_page,
    embed_text_query,
    render_page_image,
)
from search_anything.contract import ENV_USE_ENTERPRISE
from search_anything.store import (
    build_store_metadata,
    compute_store_profile_hash,
    save_store_metadata,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pdf(path: Path, num_pages: int = 1) -> Path:
    """Create a minimal valid PDF with *num_pages* blank pages at *path*."""
    doc = fitz.open()
    for _ in range(num_pages):
        doc.new_page()
    doc.save(str(path))
    doc.close()
    return path


def _fake_embedding(dimensions: int = 3) -> list[float]:
    """Return a deterministic fake embedding vector."""
    return [0.1 * i for i in range(dimensions)]


def _mock_embed_response(embedding: list[float]) -> MagicMock:
    """Build a mock google-genai embed_content response."""
    mock_resp = MagicMock()
    emb = MagicMock()
    emb.values = embedding
    mock_resp.embeddings = [emb]
    return mock_resp


def _mock_batch_embed_response(
    embedding: list[float] | None = None,
    *,
    error: object | None = None,
) -> MagicMock:
    """Build a mock inlined batch embedding response."""
    response = MagicMock()
    response.error = error
    response.metadata = None
    if embedding is None:
        response.response = None
        return response

    response.response = MagicMock()
    response.response.embedding = MagicMock()
    response.response.embedding.values = embedding
    return response


def _mock_batch_job(
    responses: list[MagicMock] | None = None,
    *,
    state=genai_types.JobState.JOB_STATE_SUCCEEDED,
    name: str = "batches/test-job",
    error: object | None = None,
) -> MagicMock:
    """Build a mock Gemini batch job."""
    job = MagicMock()
    job.name = name
    job.state = state
    job.error = error
    job.dest = MagicMock()
    job.dest.inlined_embed_content_responses = list(responses or [])
    return job


def _configure_batch_success(
    mock_client: MagicMock,
    embeddings: list[list[float]],
    *,
    initial_state=genai_types.JobState.JOB_STATE_PENDING,
    final_state=genai_types.JobState.JOB_STATE_SUCCEEDED,
) -> None:
    """Configure a mock client to return one successful embedding batch job."""
    mock_client.batches.create_embeddings.return_value = _mock_batch_job(
        state=initial_state,
    )
    mock_client.batches.get.return_value = _mock_batch_job(
        responses=[_mock_batch_embed_response(embedding) for embedding in embeddings],
        state=final_state,
    )


def _store_metadata(**overrides) -> dict:
    base = {
        "model": "m",
        "dimensions": 4,
        "dpi": 300,
        "image_format": "png",
        "retrieval_task": "search result",
    }
    base.update(overrides)
    return build_store_metadata(**base)


def _init_store_metadata(embed_dir: Path, **overrides) -> dict:
    metadata = _store_metadata(**overrides)
    save_store_metadata(embed_dir, metadata)
    return metadata


def _write_supported_file(path: Path) -> Path:
    """Create a minimal supported file fixture for the given suffix."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _make_pdf(path, num_pages=1)
    if suffix in _TEXT_SUFFIXES:
        path.write_text("sample text", encoding="utf-8")
        return path
    if suffix in _AUDIO_MIME_BY_SUFFIX:
        path.write_bytes(b"x" * 40_000)
        return path

    path.write_bytes(b"sample-bytes")
    return path


class TestPendingTaskPlanning:
    @patch("search_anything.store.page_exists", return_value=False)
    def test_builds_tasks_for_every_supported_extension(
        self,
        mock_exists,
        tmp_path,
    ):
        docs_dir = tmp_path / "docs"
        nested = docs_dir / "nested"
        nested.mkdir(parents=True)

        for idx, suffix in enumerate(
            sorted(
                _PDF_SUFFIXES
                | _TEXT_SUFFIXES
                | set(_IMAGE_MIME_BY_SUFFIX)
                | set(_AUDIO_MIME_BY_SUFFIX)
                | set(_VIDEO_MIME_BY_SUFFIX)
            )
        ):
            _write_supported_file(nested / f"sample_{idx}{suffix}")

        tasks = _build_pending_embed_tasks(
            docs_dir,
            embed_dir=tmp_path / "embed",
            collection=MagicMock(),
        )

        kind_counts = Counter(task.kind for task in tasks)
        assert kind_counts == {
            "pdf": len(_PDF_SUFFIXES),
            "text": len(_TEXT_SUFFIXES),
            "image": len(_IMAGE_MIME_BY_SUFFIX),
            "audio": len(_AUDIO_MIME_BY_SUFFIX) * 3,
            "video": len(_VIDEO_MIME_BY_SUFFIX) * 3,
        }
        assert mock_exists.call_count == sum(kind_counts.values())


# ---------------------------------------------------------------------------
# compute_doc_hash
# ---------------------------------------------------------------------------


class TestComputeDocHash:
    def test_returns_64_char_hex_string(self, tmp_path):
        pdf = _make_pdf(tmp_path / "a.pdf")
        result = compute_doc_hash(pdf)
        assert isinstance(result, str)
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)

    def test_is_deterministic(self, tmp_path):
        pdf = _make_pdf(tmp_path / "b.pdf")
        assert compute_doc_hash(pdf) == compute_doc_hash(pdf)

    def test_matches_sha256_of_file_bytes(self, tmp_path):
        pdf = _make_pdf(tmp_path / "c.pdf")
        expected = hashlib.sha256(pdf.read_bytes()).hexdigest()
        assert compute_doc_hash(pdf) == expected

    def test_accepts_str_path(self, tmp_path):
        pdf = _make_pdf(tmp_path / "d.pdf")
        assert compute_doc_hash(str(pdf)) == compute_doc_hash(pdf)

    def test_different_content_different_hash(self, tmp_path):
        pdf_a = _make_pdf(tmp_path / "e1.pdf", num_pages=1)
        pdf_b = _make_pdf(tmp_path / "e2.pdf", num_pages=2)
        assert compute_doc_hash(pdf_a) != compute_doc_hash(pdf_b)


# ---------------------------------------------------------------------------
# compute_settings_hash
# ---------------------------------------------------------------------------


class TestComputeSettingsHash:
    _BASE = dict(
        model="m",
        dpi=200,
        image_format="png",
        dimensions=3072,
        retrieval_task="search result",
    )

    def test_returns_64_char_hex_string(self):
        result = compute_settings_hash(**self._BASE)
        assert isinstance(result, str)
        assert len(result) == 64

    def test_is_deterministic(self):
        assert compute_settings_hash(**self._BASE) == compute_settings_hash(
            **self._BASE
        )

    def test_matches_manual_sha256(self):
        expected = compute_store_profile_hash(
            build_store_metadata(
                model="m",
                dpi=200,
                image_format="png",
                dimensions=3072,
                retrieval_task="search result",
            )
        )
        assert compute_settings_hash(**self._BASE) == expected

    def test_different_model_different_hash(self):
        h1 = compute_settings_hash(**{**self._BASE, "model": "model-a"})
        h2 = compute_settings_hash(**{**self._BASE, "model": "model-b"})
        assert h1 != h2

    def test_different_dpi_different_hash(self):
        h1 = compute_settings_hash(**{**self._BASE, "dpi": 100})
        h2 = compute_settings_hash(**{**self._BASE, "dpi": 300})
        assert h1 != h2

    def test_different_dimensions_different_hash(self):
        h1 = compute_settings_hash(**{**self._BASE, "dimensions": 512})
        h2 = compute_settings_hash(**{**self._BASE, "dimensions": 3072})
        assert h1 != h2

    def test_different_image_format_different_hash(self):
        h1 = compute_settings_hash(**{**self._BASE, "image_format": "png"})
        h2 = compute_settings_hash(**{**self._BASE, "image_format": "jpeg"})
        assert h1 != h2

    def test_different_retrieval_task_different_hash(self):
        h1 = compute_settings_hash(**{**self._BASE, "retrieval_task": "search result"})
        h2 = compute_settings_hash(
            **{**self._BASE, "retrieval_task": "question answering"}
        )
        assert h1 != h2


# ---------------------------------------------------------------------------
# render_page_image
# ---------------------------------------------------------------------------


class TestRenderPageImage:
    def test_returns_base64_string_and_path(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r.pdf")
        images_dir = tmp_path / "images"
        b64, path = render_page_image(pdf, 0, images_dir=images_dir)
        assert isinstance(b64, str)
        assert isinstance(path, Path)

    def test_base64_decodes_to_non_empty_bytes(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r2.pdf")
        images_dir = tmp_path / "images"
        b64, _ = render_page_image(pdf, 0, images_dir=images_dir)
        decoded = base64.b64decode(b64)
        assert len(decoded) > 0

    def test_saves_file_to_images_dir(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r3.pdf")
        images_dir = tmp_path / "images"
        _, path = render_page_image(pdf, 0, images_dir=images_dir)
        assert path.exists()
        assert path.parent == images_dir
        assert path.name == "page_1.png"

    def test_creates_images_dir_if_missing(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r4.pdf")
        images_dir = tmp_path / "nested" / "images"
        assert not images_dir.exists()
        render_page_image(pdf, 0, images_dir=images_dir)
        assert images_dir.exists()

    def test_png_format_default(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r5.pdf")
        images_dir = tmp_path / "images"
        _, path = render_page_image(pdf, 0, images_dir=images_dir)
        assert path.suffix == ".png"

    def test_jpeg_format(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r6.pdf")
        images_dir = tmp_path / "images"
        _, path = render_page_image(pdf, 0, image_format="jpeg", images_dir=images_dir)
        assert path.suffix == ".jpg"

    def test_saved_bytes_match_base64(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r7.pdf")
        images_dir = tmp_path / "images"
        b64, path = render_page_image(pdf, 0, images_dir=images_dir)
        assert path.read_bytes() == base64.b64decode(b64)

    def test_no_images_dir_does_not_save(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r8.pdf")
        b64, path = render_page_image(pdf, 0)
        assert isinstance(b64, str)
        assert not path.is_absolute()
        # File should NOT have been created on disk
        assert not path.exists()

    def test_invalid_format_raises_value_error(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r9.pdf")
        with pytest.raises(ValueError, match="Unsupported image format"):
            render_page_image(pdf, 0, image_format="bmp")

    def test_second_page(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r10.pdf", num_pages=3)
        images_dir = tmp_path / "images"
        _, path = render_page_image(pdf, 2, images_dir=images_dir)
        assert path.name == "page_3.png"

    def test_page_idx_out_of_range_raises(self, tmp_path):
        pdf = _make_pdf(tmp_path / "r11.pdf", num_pages=1)
        with pytest.raises(Exception):
            render_page_image(pdf, 5)


# ---------------------------------------------------------------------------
# embed_image_page
# ---------------------------------------------------------------------------


class TestEmbedImagePage:
    _FAKE_B64 = base64.b64encode(b"fake-image-data").decode()
    _EMBEDDING = [0.1, 0.2, 0.3]

    @patch("search_anything.embed.genai.Client")
    def test_returns_embedding_list(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        result = embed_image_page(
            self._FAKE_B64, model="m", api_key="key", dimensions=3
        )
        assert result == self._EMBEDDING

    @patch("search_anything.embed.genai.Client")
    def test_client_initialized_with_api_key(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        embed_image_page(self._FAKE_B64, model="m", api_key="key", dimensions=3)
        mock_client_ctor.assert_called_once_with(api_key="key")

    @patch("search_anything.embed.genai.Client")
    def test_calls_embed_content_with_model(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        embed_image_page(self._FAKE_B64, model="mymodel", api_key="key", dimensions=16)
        kwargs = mock_client.models.embed_content.call_args.kwargs
        assert kwargs["model"] == "mymodel"
        assert "contents" in kwargs
        assert "config" in kwargs

    @patch("search_anything.embed.genai.Client")
    def test_png_mime_type(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        embed_image_page(
            self._FAKE_B64, model="m", api_key="k", dimensions=3, image_format="png"
        )
        content = mock_client.models.embed_content.call_args.kwargs["contents"][0]
        assert content.parts[0].inline_data.mime_type == "image/png"

    @patch("search_anything.embed.genai.Client")
    def test_jpeg_mime_type(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        embed_image_page(
            self._FAKE_B64, model="m", api_key="k", dimensions=3, image_format="jpeg"
        )
        content = mock_client.models.embed_content.call_args.kwargs["contents"][0]
        assert content.parts[0].inline_data.mime_type == "image/jpeg"

    @patch("search_anything.embed.genai.Client")
    def test_api_error_is_propagated(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.side_effect = RuntimeError("500")
        with pytest.raises(RuntimeError):
            embed_image_page(self._FAKE_B64, model="m", api_key="k", dimensions=3)


# ---------------------------------------------------------------------------
# embed_text_query
# ---------------------------------------------------------------------------


class TestEmbedTextQuery:
    _EMBEDDING = [0.5, 0.6, 0.7]

    @patch("search_anything.embed.genai.Client")
    def test_returns_embedding_list(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        result = embed_text_query("hello world", model="m", api_key="k", dimensions=3)
        assert result == self._EMBEDDING

    @patch("search_anything.embed.genai.Client")
    def test_input_uses_retrieval_instruction(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        embed_text_query(
            "search query",
            model="mymodel",
            api_key="k",
            dimensions=8,
            retrieval_task="question answering",
        )
        kwargs = mock_client.models.embed_content.call_args.kwargs
        assert kwargs["contents"] == ["task: question answering | query: search query"]
        assert kwargs["model"] == "mymodel"

    @patch("search_anything.embed.genai.Client")
    def test_client_initialized_with_api_key(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        embed_text_query("q", model="m", api_key="tok", dimensions=3)
        mock_client_ctor.assert_called_once_with(api_key="tok")

    @patch("search_anything.embed.genai.Client")
    def test_calls_embed_content_with_model(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            self._EMBEDDING
        )
        embed_text_query("q", model="m", api_key="k", dimensions=3)
        kwargs = mock_client.models.embed_content.call_args.kwargs
        assert kwargs["model"] == "m"
        mock_client.batches.create_embeddings.assert_not_called()

    @patch("search_anything.embed.genai.Client")
    def test_api_error_propagated(self, mock_client_ctor):
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.side_effect = RuntimeError("401")
        with pytest.raises(RuntimeError):
            embed_text_query("q", model="m", api_key="k", dimensions=3)


# ---------------------------------------------------------------------------
# _build_genai_client
# ---------------------------------------------------------------------------


class TestBuildGenaiClient:
    @patch("search_anything.embed.genai.Client")
    def test_does_not_force_enterprise_mode_by_default(self, mock_client_ctor):
        with patch.dict(os.environ, {}, clear=True):
            _build_genai_client("key")
            assert ENV_USE_ENTERPRISE not in os.environ

        mock_client_ctor.assert_called_once_with(api_key="key")


# ---------------------------------------------------------------------------
# embed_all_pdfs
# ---------------------------------------------------------------------------


class TestEmbedAllPdfs:
    """Tests for embed_all_pdfs using mocked store and API calls."""

    def _setup_store_mocks(self, mock_store, page_exists_return=False):
        mock_collection = MagicMock()
        mock_store.get_collection.return_value = mock_collection
        mock_store.page_exists.return_value = page_exists_return
        mock_store.upsert_page.return_value = None
        return mock_collection

    def _batch_contents(self, mock_client: MagicMock):
        src = mock_client.batches.create_embeddings.call_args.kwargs["src"]
        return src.inlined_requests.contents

    # -- validation --

    def test_missing_api_key_raises(self, tmp_path):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        with patch.dict(os.environ, {}, clear=True):
            with patch("search_anything.embed.dotenv.load_dotenv"):
                with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
                    embed_all_pdfs(docs_dir, tmp_path / "embed", api_key=None)

    def test_invalid_max_workers_raises(self, tmp_path):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        with pytest.raises(ValueError, match="max_workers"):
            embed_all_pdfs(docs_dir, tmp_path / "embed", api_key="k", max_workers=0)

    def test_missing_docs_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Docs directory"):
            embed_all_pdfs(
                tmp_path / "nonexistent",
                tmp_path / "embed",
                api_key="k",
            )

    @patch(
        "search_anything.store.ensure_store_compatibility",
        side_effect=RuntimeError("Store metadata mismatch"),
    )
    @patch("search_anything.store.get_collection")
    def test_store_metadata_mismatch_fails_fast(
        self, mock_get_coll, mock_ensure_compat, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "in.pdf", num_pages=1)
        _init_store_metadata(tmp_path / "embed")

        with patch("search_anything.embed.dotenv.load_dotenv"):
            with pytest.raises(RuntimeError, match="Store metadata mismatch"):
                embed_all_pdfs(
                    docs_dir,
                    tmp_path / "embed",
                    api_key="k",
                    max_workers=1,
                )

        mock_ensure_compat.assert_called_once()
        mock_get_coll.assert_not_called()

    def test_empty_docs_dir_returns_empty_list(self, tmp_path):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _init_store_metadata(tmp_path / "embed")
        result = embed_all_pdfs(docs_dir, tmp_path / "embed", api_key="k")
        assert result == []

    # -- skip logic --

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    def test_skips_already_embedded_pages(
        self, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "a.pdf", num_pages=2)
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = True  # All pages already in store

        with patch("search_anything.embed.dotenv.load_dotenv"):
            result = embed_all_pdfs(docs_dir, tmp_path / "embed", api_key="testkey")

        assert result == []
        mock_upsert.assert_not_called()

    # -- happy path --

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_embeds_new_pages(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "b.pdf", num_pages=2)
        _init_store_metadata(
            tmp_path / "embed",
            model="test-model",
            dimensions=4,
        )

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False  # Nothing in store yet
        fake_emb = _fake_embedding(4)
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(fake_emb)

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="testkey",
                model="test-model",
                max_workers=1,
            )

        assert len(results) == 2  # 2 pages
        assert mock_upsert.call_count == 2
        assert mock_client.models.embed_content.call_count == 2
        mock_client.batches.create_embeddings.assert_not_called()

        for r in results:
            assert r["embedding"] == fake_emb
            assert r["metadata"]["doc_path"].endswith("b.pdf")
            assert r["metadata"]["doc_hash"] != ""
            assert r["metadata"]["settings_hash"] != ""

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_page_ids_contain_doc_hash_and_index(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        pdf = _make_pdf(docs_dir / "c.pdf", num_pages=1)
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4)])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        expected_hash = compute_doc_hash(pdf)
        assert results[0]["page_id"] == f"{expected_hash}_0"

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_image_files_are_cached_to_disk(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "d.pdf", num_pages=1)
        embed_dir = tmp_path / "embed"
        _init_store_metadata(embed_dir)

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4)])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir, embed_dir, api_key="k", dimensions=4, max_workers=1
            )

        image_cache = Path(results[0]["metadata"]["image_cache_path"])
        assert image_cache.exists()
        assert image_cache.name == "page_1.png"

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_settings_hash_in_metadata(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "e.pdf", num_pages=1)
        metadata = _init_store_metadata(
            tmp_path / "embed",
            model="test-model",
            dimensions=4,
            dpi=150,
            image_format="png",
        )

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4)])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                model="test-model",
                dpi=150,
                image_format="png",
                max_workers=1,
            )

        expected_hash = compute_settings_hash(store_metadata=metadata)
        assert results[0]["metadata"]["settings_hash"] == expected_hash

    # -- retry logic --

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_retries_on_transient_error(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "f.pdf", num_pages=1)
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False

        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        ok_resp = _mock_embed_response(_fake_embedding(4))
        mock_client.models.embed_content.side_effect = [RuntimeError("503"), ok_resp]

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
                max_retries=2,
            )

        assert len(results) == 1
        assert mock_client.models.embed_content.call_count == 2

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_raises_after_all_retries_exhausted(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "g.pdf", num_pages=1)
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False

        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.side_effect = RuntimeError("500")

        with patch("search_anything.embed.dotenv.load_dotenv"):
            with pytest.raises(RuntimeError, match="failed after"):
                embed_all_pdfs(
                    docs_dir,
                    tmp_path / "embed",
                    api_key="k",
                    dimensions=4,
                    max_workers=1,
                    max_retries=2,
                )

            assert mock_client.models.embed_content.call_count == 2

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_uses_batch_jobs_when_store_profile_enables_it(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "batch.pdf", num_pages=2)
        _init_store_metadata(
            tmp_path / "embed",
            dimensions=4,
            use_batch_api=True,
        )

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        fake_emb = _fake_embedding(4)
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [fake_emb, fake_emb])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        assert len(results) == 2
        mock_client.batches.create_embeddings.assert_called_once()
        mock_client.models.embed_content.assert_not_called()

    # -- multi-PDF --

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_processes_multiple_pdfs(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "p1.pdf", num_pages=1)
        _make_pdf(docs_dir / "p2.pdf", num_pages=2)
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            _fake_embedding(4)
        )

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=2,
            )

        assert len(results) == 3  # 1 + 2 pages

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_partial_skip_only_embeds_new(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        """When some pages exist and some don't, only new ones are embedded."""
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        _make_pdf(docs_dir / "h.pdf", num_pages=3)
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        # page 0 exists, pages 1+2 don't
        mock_exists.side_effect = [True, False, False]
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4), _fake_embedding(4)])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        assert len(results) == 2
        assert mock_upsert.call_count == 2

    # -- recursive multimodal ingestion --

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_recursively_processes_nested_pdf(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        nested = docs_dir / "a" / "b"
        nested.mkdir(parents=True)
        _make_pdf(nested / "nested.pdf", num_pages=1)
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4)])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        assert len(results) == 1
        assert results[0]["metadata"]["doc_path"].endswith("nested.pdf")
        assert mock_upsert.call_count == 1

    @patch(
        "search_anything.embed._chunk_text_file", return_value=["chunk 1", "chunk 2"]
    )
    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_embeds_text_chunks_for_markdown(
        self,
        mock_client_ctor,
        mock_upsert,
        mock_exists,
        mock_get_coll,
        mock_chunk_file,
        tmp_path,
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "note.md").write_text("# Title\n\nBody", encoding="utf-8")
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4), _fake_embedding(4)])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        assert len(results) == 2
        page_ids = {result["page_id"] for result in results}
        assert any(page_id.endswith("_txt_0") for page_id in page_ids)
        assert any(page_id.endswith("_txt_1") for page_id in page_ids)
        assert mock_chunk_file.call_count == 1
        assert mock_upsert.call_count == 2

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_embeds_image_file_and_uses_source_path_as_cache(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        image_path = docs_dir / "photo.png"
        image_path.write_bytes(b"not-a-real-image")
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4)])

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        assert len(results) == 1
        assert results[0]["page_id"].endswith("_img_0")
        assert results[0]["metadata"]["image_cache_path"].endswith("photo.png")
        assert mock_upsert.call_count == 1

    @patch(
        "search_anything.embed._build_audio_byte_windows",
        return_value=[(0, 3), (3, 6), (6, 9)],
    )
    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_embeds_three_audio_segments(
        self,
        mock_client_ctor,
        mock_upsert,
        mock_exists,
        mock_get_coll,
        mock_windows,
        tmp_path,
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "clip.wav").write_bytes(b"abcdefghi")
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        _configure_batch_success(mock_client, [_fake_embedding(4)] * 3)

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        assert len(results) == 3
        assert all("_aud_" in result["page_id"] for result in results)
        labels = [
            call.kwargs["contents"][0].parts[0].text
            for call in mock_client.models.embed_content.call_args_list
        ]
        assert labels == [
            "segment: beginning",
            "segment: middle",
            "segment: end",
        ]
        assert mock_windows.call_count == 1
        assert mock_upsert.call_count == 3

    @patch("search_anything.store.get_collection")
    @patch("search_anything.store.page_exists")
    @patch("search_anything.store.upsert_page")
    @patch("search_anything.embed.genai.Client")
    def test_embeds_three_video_offsets(
        self, mock_client_ctor, mock_upsert, mock_exists, mock_get_coll, tmp_path
    ):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "clip.mp4").write_bytes(b"video-bytes")
        _init_store_metadata(tmp_path / "embed")

        mock_get_coll.return_value = MagicMock()
        mock_exists.return_value = False
        mock_client = MagicMock()
        mock_client_ctor.return_value = mock_client
        mock_client.models.embed_content.return_value = _mock_embed_response(
            _fake_embedding(4)
        )

        with patch("search_anything.embed.dotenv.load_dotenv"):
            results = embed_all_pdfs(
                docs_dir,
                tmp_path / "embed",
                api_key="k",
                dimensions=4,
                max_workers=1,
            )

        assert len(results) == 3
        assert all("_vid_" in result["page_id"] for result in results)
        offsets = [
            (
                call.kwargs["contents"][0].parts[1].video_metadata.start_offset,
                call.kwargs["contents"][0].parts[1].video_metadata.end_offset,
            )
            for call in mock_client.models.embed_content.call_args_list
        ]
        assert offsets == [("0s", "40s"), ("40s", "80s"), ("80s", "120s")]
        assert mock_upsert.call_count == 3
