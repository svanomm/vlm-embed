"""Unit tests for search_anything.cli."""

from __future__ import annotations

import argparse
import os
from unittest.mock import patch

import pytest

from search_anything.cli import (
    _build_parser,
    _interactive_menu,
    _resolve_int,
    _resolve_str,
    cmd_embed,
    cmd_estimate_cost,
    cmd_init,
    cmd_reset_store,
    cmd_search,
    main,
)
from search_anything.contract import (
    DEFAULT_DIMENSIONS,
    DEFAULT_DPI,
    DEFAULT_DOCS_DIR,
    DEFAULT_EMBED_DIR,
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_WORKERS,
    DEFAULT_MODEL,
    DEFAULT_RETRIEVAL_TASK,
    DEFAULT_USE_BATCH_API,
)
from search_anything.store import build_store_metadata, load_store_metadata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ns(**kwargs) -> argparse.Namespace:
    """Build a Namespace with the given kwargs, adding None for missing embed fields."""
    defaults = {
        "docs_dir": str(DEFAULT_DOCS_DIR),
        "embed_dir": str(DEFAULT_EMBED_DIR),
        "api_key": None,
        "model": None,
        "dpi": None,
        "image_format": None,
        "dimensions": None,
        "retrieval_task": None,
        "use_batch_api": None,
        "max_workers": None,
        "max_retries": None,
        "yes": False,
        "port": 7860,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _store_metadata(**overrides):
    base = {
        "model": DEFAULT_MODEL,
        "dimensions": DEFAULT_DIMENSIONS,
        "dpi": DEFAULT_DPI,
        "image_format": DEFAULT_IMAGE_FORMAT,
        "retrieval_task": DEFAULT_RETRIEVAL_TASK,
    }
    base.update(overrides)
    return build_store_metadata(**base)


# ---------------------------------------------------------------------------
# _resolve_int / _resolve_str helpers
# ---------------------------------------------------------------------------


class TestResolveInt:
    def test_cli_val_wins(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "99")
        assert _resolve_int(42, "MY_KEY", 0) == 42

    def test_env_var_used_when_cli_none(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "7")
        assert _resolve_int(None, "MY_KEY", 0) == 7

    def test_default_used_when_both_absent(self, monkeypatch):
        monkeypatch.delenv("MY_KEY", raising=False)
        assert _resolve_int(None, "MY_KEY", 55) == 55

    def test_zero_cli_val_is_respected(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "99")
        # 0 is falsy but is a valid explicit value — only None means "not set".
        assert _resolve_int(0, "MY_KEY", 55) == 0


class TestResolveStr:
    def test_cli_val_wins(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "env_val")
        assert _resolve_str("cli_val", "MY_KEY", "default") == "cli_val"

    def test_env_var_used_when_cli_none(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "env_val")
        assert _resolve_str(None, "MY_KEY", "default") == "env_val"

    def test_env_var_used_when_cli_empty_string(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "env_val")
        assert _resolve_str("", "MY_KEY", "default") == "env_val"

    def test_default_used_when_both_absent(self, monkeypatch):
        monkeypatch.delenv("MY_KEY", raising=False)
        assert _resolve_str(None, "MY_KEY", "fallback") == "fallback"


# ---------------------------------------------------------------------------
# _build_parser — argument defaults and types
# ---------------------------------------------------------------------------


class TestBuildParser:
    def setup_method(self):
        self.parser = _build_parser()

    def test_no_subcommand_gives_none(self):
        args = self.parser.parse_args([])
        assert args.subcommand is None

    # init
    def test_init_docs_dir_default(self):
        args = self.parser.parse_args(["init"])
        assert args.docs_dir == str(DEFAULT_DOCS_DIR)

    def test_init_embed_dir_default(self):
        args = self.parser.parse_args(["init"])
        assert args.embed_dir == str(DEFAULT_EMBED_DIR)

    def test_init_custom_dirs(self):
        args = self.parser.parse_args(
            ["init", "--docs-dir", "my_docs", "--embed-dir", "my_emb"]
        )
        assert args.docs_dir == "my_docs"
        assert args.embed_dir == "my_emb"

    def test_init_profile_defaults(self):
        args = self.parser.parse_args(["init"])
        assert args.model is None
        assert args.dpi is None
        assert args.image_format is None
        assert args.dimensions is None
        assert args.retrieval_task is None
        assert args.use_batch_api is None

    def test_init_accepts_profile_flags(self):
        args = self.parser.parse_args(
            [
                "init",
                "--model",
                "mymodel",
                "--dpi",
                "150",
                "--format",
                "jpeg",
                "--dimensions",
                "512",
                "--retrieval-task",
                "question answering",
                "--use-batch-api",
            ]
        )
        assert args.model == "mymodel"
        assert args.dpi == 150
        assert args.image_format == "jpeg"
        assert args.dimensions == 512
        assert args.retrieval_task == "question answering"
        assert args.use_batch_api is True

    # embed — defaults
    def test_embed_defaults(self):
        args = self.parser.parse_args(["embed"])
        assert args.docs_dir == str(DEFAULT_DOCS_DIR)
        assert args.embed_dir == str(DEFAULT_EMBED_DIR)
        assert args.api_key is None
        assert args.max_workers is None
        assert args.max_retries is None

    def test_embed_accepts_all_flags(self):
        args = self.parser.parse_args(
            [
                "embed",
                "--api-key",
                "key123",
                "--max-workers",
                "2",
                "--max-retries",
                "1",
                "--yes",
            ]
        )
        assert args.api_key == "key123"
        assert args.max_workers == 2
        assert args.max_retries == 1
        assert args.yes is True

    # search
    def test_search_port_default(self):
        args = self.parser.parse_args(["search"])
        assert args.port == 7860

    def test_search_custom_port(self):
        args = self.parser.parse_args(["search", "--port", "8080"])
        assert args.port == 8080

    def test_search_port_is_int(self):
        args = self.parser.parse_args(["search", "--port", "9000"])
        assert isinstance(args.port, int)

    # estimate-cost
    def test_estimate_cost_docs_dir_default(self):
        args = self.parser.parse_args(["estimate-cost"])
        assert args.docs_dir == str(DEFAULT_DOCS_DIR)

    def test_estimate_cost_custom_docs_dir(self):
        args = self.parser.parse_args(["estimate-cost", "--docs-dir", "other_docs"])
        assert args.docs_dir == "other_docs"

    def test_estimate_cost_dpi_is_int(self):
        args = self.parser.parse_args(["estimate-cost", "--dpi", "100"])
        assert isinstance(args.dpi, int)
        assert args.dpi == 100

    # reset-store
    def test_reset_store_defaults(self):
        args = self.parser.parse_args(["reset-store"])
        assert args.embed_dir == str(DEFAULT_EMBED_DIR)
        assert args.yes is False

    def test_reset_store_yes_flag(self):
        args = self.parser.parse_args(["reset-store", "--yes"])
        assert args.yes is True


# ---------------------------------------------------------------------------
# cmd_init
# ---------------------------------------------------------------------------


class TestCmdInit:
    def test_creates_all_directories(self, tmp_path):
        args = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=DEFAULT_RETRIEVAL_TASK,
        )
        result = cmd_init(args)
        assert result == 0
        assert (tmp_path / "docs").is_dir()
        assert (tmp_path / "embeddings").is_dir()
        assert (tmp_path / "embeddings" / "images").is_dir()
        assert (tmp_path / "embeddings" / "db").is_dir()
        metadata = load_store_metadata(tmp_path / "embeddings")
        assert metadata is not None
        assert metadata["retrieval_task"] == DEFAULT_RETRIEVAL_TASK
        assert metadata["use_batch_api"] is DEFAULT_USE_BATCH_API

    def test_batch_api_disabled_by_default(self, tmp_path):
        args = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=DEFAULT_RETRIEVAL_TASK,
            use_batch_api=None,
        )

        cmd_init(args)

        metadata = load_store_metadata(tmp_path / "embeddings")
        assert metadata is not None
        assert metadata["use_batch_api"] is False

    def test_batch_api_option_enables_store_flag_and_warns(self, tmp_path, capsys):
        args = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=DEFAULT_RETRIEVAL_TASK,
            use_batch_api=True,
        )

        rc = cmd_init(args)
        output = capsys.readouterr().out
        metadata = load_store_metadata(tmp_path / "embeddings")

        assert rc == 0
        assert metadata is not None
        assert metadata["use_batch_api"] is True
        assert "can take up to 24 hours" in output
        assert "usually shorter than that" in output

    def test_prompts_for_instruction_override_on_new_store(self, tmp_path):
        args = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=None,
            use_batch_api=None,
        )

        with patch("search_anything.cli._can_prompt_user", return_value=True):
            with patch(
                "search_anything.cli._prompt_yes_no", return_value=True
            ) as mock_yes_no:
                with patch(
                    "search_anything.cli._prompt_text", return_value="fact checking"
                ) as mock_prompt_text:
                    rc = cmd_init(args)

        metadata = load_store_metadata(tmp_path / "embeddings")
        assert rc == 0
        assert metadata is not None
        assert metadata["retrieval_task"] == "fact checking"
        mock_yes_no.assert_called_once_with(
            "Override the default embedding instructions for this database?",
            default=False,
        )
        mock_prompt_text.assert_called_once_with(
            "Retrieval task",
            default=DEFAULT_RETRIEVAL_TASK,
        )

    def test_returns_zero(self, tmp_path):
        args = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=DEFAULT_RETRIEVAL_TASK,
            use_batch_api=None,
        )
        assert cmd_init(args) == 0

    def test_idempotent_when_dirs_exist(self, tmp_path):
        args = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=DEFAULT_RETRIEVAL_TASK,
            use_batch_api=None,
        )
        cmd_init(args)
        # Second call must not raise.
        assert cmd_init(args) == 0

    def test_uses_custom_docs_and_embed_dirs(self, tmp_path):
        custom_docs = tmp_path / "my_docs"
        custom_embed = tmp_path / "my_embed"
        args = argparse.Namespace(
            docs_dir=str(custom_docs),
            embed_dir=str(custom_embed),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=DEFAULT_RETRIEVAL_TASK,
            use_batch_api=None,
        )
        cmd_init(args)
        assert custom_docs.is_dir()
        assert custom_embed.is_dir()

    def test_writes_custom_store_profile(self, tmp_path):
        args = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model="custom-model",
            dpi=150,
            image_format="jpeg",
            dimensions=512,
            retrieval_task="question answering",
            use_batch_api=True,
        )
        cmd_init(args)
        metadata = load_store_metadata(tmp_path / "embeddings")
        assert metadata == _store_metadata(
            model="custom-model",
            dpi=150,
            image_format="jpeg",
            dimensions=512,
            retrieval_task="question answering",
            use_batch_api=True,
        )

    def test_reports_existing_database_metadata(self, tmp_path, capsys):
        first = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model="custom-model",
            dpi=150,
            image_format="jpeg",
            dimensions=512,
            retrieval_task="question answering",
            use_batch_api=True,
        )
        second = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model=None,
            dpi=None,
            image_format=None,
            dimensions=None,
            retrieval_task=None,
            use_batch_api=None,
        )

        cmd_init(first)
        capsys.readouterr()

        rc = cmd_init(second)
        output = capsys.readouterr().out
        metadata = load_store_metadata(tmp_path / "embeddings")

        assert rc == 0
        assert metadata == _store_metadata(
            model="custom-model",
            dpi=150,
            image_format="jpeg",
            dimensions=512,
            retrieval_task="question answering",
            use_batch_api=True,
        )
        assert "Current database metadata" in output
        assert "custom-model" in output
        assert "question answering" in output
        assert "document batch API" in output
        assert "profile unchanged" in output

    def test_raises_on_profile_mismatch(self, tmp_path):
        first = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model="model-a",
            dpi=300,
            image_format="png",
            dimensions=3072,
            retrieval_task="search result",
            use_batch_api=None,
        )
        second = argparse.Namespace(
            docs_dir=str(tmp_path / "docs"),
            embed_dir=str(tmp_path / "embeddings"),
            model="model-b",
            dpi=300,
            image_format="png",
            dimensions=3072,
            retrieval_task="search result",
            use_batch_api=None,
        )
        cmd_init(first)
        with patch("dotenv.load_dotenv"):
            with pytest.raises(RuntimeError, match="Store metadata mismatch"):
                cmd_init(second)


# ---------------------------------------------------------------------------
# cmd_embed — config priority
# ---------------------------------------------------------------------------


class TestCmdEmbed:
    """Tests for the embed subcommand; embed_all_pdfs is always mocked."""

    _PATCH = "search_anything.embed.embed_all_pdfs"
    _EST_PATCH = "search_anything.cli._estimate_pending_embedding_cost"
    _META_PATCH = "search_anything.store.require_store_metadata"

    _ESTIMATE_RETURN = {
        "per_file": {"a.pdf": 3},
        "pages": 3,
        "tokens_per_page": 258,
        "total_tokens": 1032,
        "estimated_usd": 0.0002064,
        "modalities": {
            "pdf_pages": 3,
            "images": 1,
            "text_tokens": 0,
            "audio_seconds": 0.0,
            "video_frames": 0,
        },
        "token_breakdown": {
            "pdf": 774,
            "image": 258,
            "text": 0,
            "audio": 0,
            "video": 0,
        },
        "per_modality_usd": {
            "pdf": 0.0001548,
            "image": 0.0000516,
            "text": 0.0,
            "audio": 0.0,
            "video": 0.0,
        },
        "pending_tasks": 4,
    }

    def _run(
        self,
        args: argparse.Namespace,
        env: dict | None = None,
        estimate_return: dict | None = None,
        prompt_response: str = "y",
        metadata: dict | None = None,
    ):
        env = env or {}
        estimate_return = estimate_return or self._ESTIMATE_RETURN
        with patch(self._EST_PATCH, return_value=estimate_return):
            with patch(self._PATCH, return_value=[]) as mock_fn:
                with patch(self._META_PATCH, return_value=metadata or _store_metadata()):
                    with patch.dict(os.environ, env, clear=False):
                        with patch("dotenv.load_dotenv"):
                            with patch("builtins.input", return_value=prompt_response):
                                result = cmd_embed(args)
        return result, mock_fn

    def test_returns_zero(self, tmp_path):
        args = _ns(docs_dir=str(tmp_path / "docs"), embed_dir=str(tmp_path / "emb"))
        rc, _ = self._run(args)
        assert rc == 0

    def test_calls_embed_all_pdfs_once(self, tmp_path):
        args = _ns()
        _, mock_fn = self._run(args)
        mock_fn.assert_called_once()

    def test_cli_api_key_passed(self, tmp_path):
        args = _ns(api_key="mykey")
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["api_key"] == "mykey"

    def test_api_key_none_when_not_provided(self):
        """CLI passes None to embed_all_pdfs when no key; it handles env fallback."""
        args = _ns(api_key=None)
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["api_key"] is None

    def test_store_dpi_used_for_estimate(self):
        args = _ns()
        metadata = _store_metadata(dpi=150)
        with patch(self._EST_PATCH, return_value=self._ESTIMATE_RETURN) as mock_est:
            with patch(self._PATCH, return_value=[]):
                with patch(self._META_PATCH, return_value=metadata):
                    with patch("dotenv.load_dotenv"):
                        with patch("builtins.input", return_value="y"):
                            cmd_embed(args)
        _, kwargs = mock_est.call_args
        assert kwargs["dpi"] == 150

    def test_cli_max_workers_wins(self):
        args = _ns(max_workers=2)
        _, mock_fn = self._run(args, env={"SEARCH_ANYTHING_MAX_WORKERS": "8"})
        _, kwargs = mock_fn.call_args
        assert kwargs["max_workers"] == 2

    def test_env_max_workers_used(self):
        args = _ns(max_workers=None)
        _, mock_fn = self._run(args, env={"SEARCH_ANYTHING_MAX_WORKERS": "6"})
        _, kwargs = mock_fn.call_args
        assert kwargs["max_workers"] == 6

    def test_default_max_workers_fallback(self):
        args = _ns(max_workers=None)
        env = {"SEARCH_ANYTHING_MAX_WORKERS": ""}
        _, mock_fn = self._run(args, env=env)
        _, kwargs = mock_fn.call_args
        assert kwargs["max_workers"] == DEFAULT_MAX_WORKERS

    def test_cli_max_retries_wins(self):
        args = _ns(max_retries=1)
        _, mock_fn = self._run(args, env={"SEARCH_ANYTHING_MAX_RETRIES": "5"})
        _, kwargs = mock_fn.call_args
        assert kwargs["max_retries"] == 1

    def test_env_max_retries_used(self):
        args = _ns(max_retries=None)
        _, mock_fn = self._run(args, env={"SEARCH_ANYTHING_MAX_RETRIES": "7"})
        _, kwargs = mock_fn.call_args
        assert kwargs["max_retries"] == 7

    def test_default_max_retries_fallback(self):
        args = _ns(max_retries=None)
        env = {"SEARCH_ANYTHING_MAX_RETRIES": ""}
        _, mock_fn = self._run(args, env=env)
        _, kwargs = mock_fn.call_args
        assert kwargs["max_retries"] == DEFAULT_MAX_RETRIES

    def test_docs_dir_and_embed_dir_forwarded(self, tmp_path):
        args = _ns(
            docs_dir=str(tmp_path / "d"),
            embed_dir=str(tmp_path / "e"),
        )
        _, mock_fn = self._run(args)
        pos, _ = mock_fn.call_args
        assert pos[0] == tmp_path / "d"
        assert pos[1] == tmp_path / "e"

    def test_cancelled_when_user_declines_confirmation(self):
        args = _ns(yes=False)
        rc, mock_fn = self._run(args, prompt_response="n")
        assert rc == 0
        mock_fn.assert_not_called()

    def test_yes_flag_skips_confirmation_prompt(self):
        args = _ns(yes=True)
        with patch(self._EST_PATCH, return_value=self._ESTIMATE_RETURN):
            with patch(self._PATCH, return_value=[]) as mock_fn:
                with patch(self._META_PATCH, return_value=_store_metadata()):
                    with patch("dotenv.load_dotenv"):
                        with patch("builtins.input") as mock_input:
                            rc = cmd_embed(args)
        assert rc == 0
        mock_input.assert_not_called()
        mock_fn.assert_called_once()

    def test_reports_pending_image_estimate_when_no_pdf_pages(self, capsys):
        args = _ns(yes=True)
        estimate_return = {
            "per_file": {},
            "pages": 0,
            "tokens_per_page": 258,
            "total_tokens": 258,
            "estimated_usd": 0.0000516,
            "modalities": {
                "pdf_pages": 0,
                "images": 1,
                "text_tokens": 0,
                "audio_seconds": 0.0,
                "video_frames": 0,
            },
            "token_breakdown": {
                "pdf": 0,
                "image": 258,
                "text": 0,
                "audio": 0,
                "video": 0,
            },
            "per_modality_usd": {
                "pdf": 0.0,
                "image": 0.0000516,
                "text": 0.0,
                "audio": 0.0,
                "video": 0.0,
            },
            "pending_tasks": 1,
        }

        rc, mock_fn = self._run(args, estimate_return=estimate_return)

        out = capsys.readouterr().out
        assert rc == 0
        assert "No pending supported files found" not in out
        assert "Images:" in out
        mock_fn.assert_called_once()

    def test_returns_zero_when_no_pending_supported_files(self):
        args = _ns(yes=False)
        estimate_return = {
            "per_file": {},
            "pages": 0,
            "tokens_per_page": 258,
            "total_tokens": 0,
            "estimated_usd": 0.0,
            "modalities": {
                "pdf_pages": 0,
                "images": 0,
                "text_tokens": 0,
                "audio_seconds": 0.0,
                "video_frames": 0,
            },
            "token_breakdown": {
                "pdf": 0,
                "image": 0,
                "text": 0,
                "audio": 0,
                "video": 0,
            },
            "per_modality_usd": {
                "pdf": 0.0,
                "image": 0.0,
                "text": 0.0,
                "audio": 0.0,
                "video": 0.0,
            },
            "pending_tasks": 0,
        }
        rc, mock_fn = self._run(args, estimate_return=estimate_return)
        assert rc == 0
        mock_fn.assert_called_once()

    def test_missing_store_metadata_fails_fast(self):
        args = _ns()
        with patch(self._META_PATCH, side_effect=RuntimeError("Run 'search init'")):
            with patch(self._EST_PATCH, return_value=self._ESTIMATE_RETURN):
                with patch(self._PATCH, return_value=[]):
                    with patch("dotenv.load_dotenv"):
                        with pytest.raises(RuntimeError, match="Run 'search init'"):
                            cmd_embed(args)


# ---------------------------------------------------------------------------
# cmd_search — config priority
# ---------------------------------------------------------------------------


class TestCmdSearch:
    _PATCH = "search_anything.search_app.launch_search_app"

    def _run(self, args: argparse.Namespace, env: dict | None = None):
        env = env or {}
        with patch(self._PATCH) as mock_fn:
            with patch.dict(os.environ, env, clear=False):
                with patch("dotenv.load_dotenv"):
                    result = cmd_search(args)
        return result, mock_fn

    def _search_ns(self, **kwargs):
        defaults = {
            "embed_dir": str(DEFAULT_EMBED_DIR),
            "api_key": None,
            "model": None,
            "dimensions": None,
            "port": 7860,
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_returns_zero(self):
        args = self._search_ns()
        rc, _ = self._run(args)
        assert rc == 0

    def test_calls_launch_search_app_once(self):
        args = self._search_ns()
        _, mock_fn = self._run(args)
        mock_fn.assert_called_once()

    def test_cli_api_key_forwarded(self):
        args = self._search_ns(api_key="mykey")
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["api_key"] == "mykey"

    def test_empty_api_key_forwarded_for_env_fallback(self):
        """Empty api_key is forwarded so launch_search_app can pick up env var."""
        args = self._search_ns(api_key=None)
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["api_key"] == ""

    def test_port_forwarded(self):
        args = self._search_ns(port=8765)
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["port"] == 8765

    def test_embed_dir_forwarded(self, tmp_path):
        args = self._search_ns(embed_dir=str(tmp_path / "emb"))
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["embed_dir"] == tmp_path / "emb"


# ---------------------------------------------------------------------------
# cmd_estimate_cost
# ---------------------------------------------------------------------------


class TestCmdEstimateCost:
    _PATCH = "search_anything.estimate_cost.estimate_cost"

    def _run(self, args: argparse.Namespace, return_value: dict | None = None):
        default_return = {
            "per_file": {"a.pdf": 3},
            "pages": 3,
            "tokens_per_page": 58593,
            "total_tokens": 175779,
            "estimated_usd": 0.079,
            "modalities": {
                "pdf_pages": 3,
                "images": 1,
                "text_tokens": 100,
                "audio_seconds": 0.0,
                "video_frames": 0,
            },
            "token_breakdown": {
                "pdf": 774,
                "image": 258,
                "text": 100,
                "audio": 0,
                "video": 0,
            },
            "per_modality_usd": {
                "pdf": 0.0001548,
                "image": 0.0000516,
                "text": 0.00002,
                "audio": 0.0,
                "video": 0.0,
            },
        }
        rv = return_value if return_value is not None else default_return
        with patch(self._PATCH, return_value=rv) as mock_fn:
            result = cmd_estimate_cost(args)
        return result, mock_fn

    def _est_ns(self, **kwargs):
        defaults = {"docs_dir": str(DEFAULT_DOCS_DIR), "dpi": None}
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_returns_zero_when_pdfs_found(self):
        args = self._est_ns()
        rc, _ = self._run(args)
        assert rc == 0

    def test_returns_zero_when_no_pdfs(self):
        args = self._est_ns()
        rv = {
            "per_file": {},
            "pages": 0,
            "tokens_per_page": 58593,
            "total_tokens": 0,
            "estimated_usd": 0.0,
            "modalities": {
                "pdf_pages": 0,
                "images": 0,
                "text_tokens": 0,
                "audio_seconds": 0.0,
                "video_frames": 0,
            },
            "token_breakdown": {
                "pdf": 0,
                "image": 0,
                "text": 0,
                "audio": 0,
                "video": 0,
            },
            "per_modality_usd": {
                "pdf": 0.0,
                "image": 0.0,
                "text": 0.0,
                "audio": 0.0,
                "video": 0.0,
            },
        }
        rc, _ = self._run(args, return_value=rv)
        assert rc == 0

    def test_calls_estimate_cost_once(self):
        args = self._est_ns()
        _, mock_fn = self._run(args)
        mock_fn.assert_called_once()

    def test_docs_dir_forwarded(self, tmp_path):
        args = self._est_ns(docs_dir=str(tmp_path / "custom_docs"))
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["docs_dir"] == tmp_path / "custom_docs"

    def test_default_dpi_used_when_none(self):
        args = self._est_ns(dpi=None)
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["dpi"] == DEFAULT_DPI

    def test_cli_dpi_forwarded(self):
        args = self._est_ns(dpi=300)
        _, mock_fn = self._run(args)
        _, kwargs = mock_fn.call_args
        assert kwargs["dpi"] == 300


# ---------------------------------------------------------------------------
# cmd_reset_store
# ---------------------------------------------------------------------------


class TestCmdResetStore:
    def _ns(self, **kwargs):
        defaults = {"embed_dir": str(DEFAULT_EMBED_DIR), "yes": False}
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_cancelled_when_confirmation_is_not_yes(self):
        args = self._ns(yes=False)
        with patch("builtins.input", return_value="y"):
            with patch("search_anything.store.reset_store") as mock_reset:
                rc = cmd_reset_store(args)
        assert rc == 0
        mock_reset.assert_not_called()

    def test_typing_yes_calls_reset(self, tmp_path):
        args = self._ns(embed_dir=str(tmp_path), yes=False)
        with patch("builtins.input", return_value="yes"):
            with patch(
                "search_anything.store.reset_store", return_value=[]
            ) as mock_reset:
                rc = cmd_reset_store(args)
        assert rc == 0
        mock_reset.assert_called_once_with(tmp_path, remove_images=True)

    def test_yes_skips_prompt_and_calls_reset(self, tmp_path):
        args = self._ns(embed_dir=str(tmp_path), yes=True)
        with patch("search_anything.store.reset_store", return_value=[]) as mock_reset:
            rc = cmd_reset_store(args)
        assert rc == 0
        mock_reset.assert_called_once_with(tmp_path, remove_images=True)

    def test_returns_zero_when_nothing_removed(self, tmp_path):
        args = self._ns(embed_dir=str(tmp_path), yes=True)
        with patch("search_anything.store.reset_store", return_value=[]):
            rc = cmd_reset_store(args)
        assert rc == 0


# ---------------------------------------------------------------------------
# main() — subcommand routing
# ---------------------------------------------------------------------------


class TestMain:
    def test_no_args_triggers_interactive_menu(self):
        with patch(
            "search_anything.cli._interactive_menu", return_value=0
        ) as mock_menu:
            rc = main([])
        mock_menu.assert_called_once()
        assert rc == 0

    def test_init_routed_correctly(self, tmp_path):
        with patch("search_anything.cli.cmd_init", return_value=0) as mock_cmd:
            rc = main(["init"])
        mock_cmd.assert_called_once()
        assert rc == 0

    def test_embed_routed_correctly(self):
        with patch("search_anything.cli.cmd_embed", return_value=0) as mock_cmd:
            rc = main(["embed"])
        mock_cmd.assert_called_once()
        assert rc == 0

    def test_search_routed_correctly(self):
        with patch("search_anything.cli.cmd_search", return_value=0) as mock_cmd:
            rc = main(["search"])
        mock_cmd.assert_called_once()
        assert rc == 0

    def test_estimate_cost_routed_correctly(self):
        with patch("search_anything.cli.cmd_estimate_cost", return_value=0) as mock_cmd:
            rc = main(["estimate-cost"])
        mock_cmd.assert_called_once()
        assert rc == 0

    def test_reset_store_routed_correctly(self):
        with patch("search_anything.cli.cmd_reset_store", return_value=0) as mock_cmd:
            rc = main(["reset-store"])
        mock_cmd.assert_called_once()
        assert rc == 0

    def test_init_passes_parsed_namespace(self, tmp_path):
        with patch("search_anything.cli.cmd_init", return_value=0) as mock_cmd:
            main(
                [
                    "init",
                    "--docs-dir",
                    str(tmp_path / "d"),
                    "--embed-dir",
                    str(tmp_path / "e"),
                ]
            )
        args = mock_cmd.call_args[0][0]
        assert args.docs_dir == str(tmp_path / "d")
        assert args.embed_dir == str(tmp_path / "e")

    def test_embed_passes_parsed_flags(self):
        with patch("search_anything.cli.cmd_embed", return_value=0) as mock_cmd:
            main(["embed", "--max-workers", "2", "--api-key", "k"])
        args = mock_cmd.call_args[0][0]
        assert args.max_workers == 2
        assert args.api_key == "k"

    def test_search_passes_port(self):
        with patch("search_anything.cli.cmd_search", return_value=0) as mock_cmd:
            main(["search", "--port", "9999"])
        args = mock_cmd.call_args[0][0]
        assert args.port == 9999


# ---------------------------------------------------------------------------
# _interactive_menu — EOFError / KeyboardInterrupt exits cleanly
# ---------------------------------------------------------------------------


class TestInteractiveMenu:
    def test_eof_returns_zero(self):
        with patch("builtins.input", side_effect=EOFError):
            assert _interactive_menu() == 0

    def test_keyboard_interrupt_returns_zero(self):
        with patch("builtins.input", side_effect=KeyboardInterrupt):
            assert _interactive_menu() == 0

    def test_quit_choice_returns_zero(self):
        with patch("builtins.input", return_value="6"):
            assert _interactive_menu() == 0

    def test_q_choice_returns_zero(self):
        with patch("builtins.input", return_value="q"):
            assert _interactive_menu() == 0

    def test_invalid_then_quit(self):
        inputs = iter(["bad_input", "6"])
        with patch("builtins.input", side_effect=inputs):
            assert _interactive_menu() == 0

    def test_choice_1_calls_cmd_init(self):
        inputs = iter(["1", "6"])
        with patch("builtins.input", side_effect=inputs):
            with patch("search_anything.cli.cmd_init", return_value=0) as mock_init:
                _interactive_menu()
        mock_init.assert_called_once()
        args = mock_init.call_args[0][0]
        assert args.retrieval_task is None

    def test_choice_2_calls_cmd_embed(self):
        inputs = iter(["2", "6"])
        with patch("builtins.input", side_effect=inputs):
            with patch("search_anything.cli.cmd_embed", return_value=0) as mock_embed:
                with patch("dotenv.load_dotenv"):
                    _interactive_menu()
        mock_embed.assert_called_once()

    def test_choice_3_calls_cmd_search(self):
        inputs = iter(["3", "6"])
        with patch("builtins.input", side_effect=inputs):
            with patch("search_anything.cli.cmd_search", return_value=0) as mock_search:
                with patch("dotenv.load_dotenv"):
                    _interactive_menu()
        mock_search.assert_called_once()

    def test_choice_4_calls_cmd_estimate_cost(self):
        inputs = iter(["4", "6"])
        with patch("builtins.input", side_effect=inputs):
            with patch(
                "search_anything.cli.cmd_estimate_cost", return_value=0
            ) as mock_est:
                _interactive_menu()
        mock_est.assert_called_once()

    def test_choice_5_calls_cmd_reset_store(self):
        inputs = iter(["5", "6"])
        with patch("builtins.input", side_effect=inputs):
            with patch(
                "search_anything.cli.cmd_reset_store", return_value=0
            ) as mock_reset:
                _interactive_menu()
        mock_reset.assert_called_once()
