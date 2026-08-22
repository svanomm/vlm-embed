"""Command-line interface for search-anything."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import dotenv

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
    DEFAULT_USE_ENTERPRISE,
    ENV_API_KEY,
    ENV_DIMENSIONS,
    ENV_DPI,
    ENV_IMAGE_FORMAT,
    ENV_MAX_RETRIES,
    ENV_MAX_WORKERS,
    ENV_MODEL,
    ENV_USE_ENTERPRISE,
    ProjectPathStatus,
    get_project_directories,
)

# ---------------------------------------------------------------------------
# ANSI colour codes
# ---------------------------------------------------------------------------

_R = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_GREEN = "\033[32m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"
_RED = "\033[31m"

_BANNER = (
    f"\n{_BOLD}{_CYAN}"
    "╔══════════════════════════════════════╗\n"
    "║      search-anything  v0.1.0         ║\n"
    "║  Multimodal file embedding & search  ║\n"
    "╚══════════════════════════════════════╝"
    f"{_R}\n"
)

_MENU_OPTIONS = [
    ("1", "Init          — create docs/, embeddings/, and the store profile"),
    ("2", "Embed         — recursively process supported files"),
    ("3", "Search        — launch the Gradio semantic search UI"),
    ("4", "Estimate cost — estimate embedding cost for docs/"),
    ("5", "Delete DB     — remove DB/cache/image artifacts"),
    ("6", "Quit"),
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_int(cli_val: int | None, env_key: str, default: int) -> int:
    """Return *cli_val* if set, else the env var cast to int, else *default*."""
    if cli_val is not None:
        return cli_val
    env_val = os.environ.get(env_key)
    return int(env_val) if env_val else default


def _resolve_str(cli_val: str | None, env_key: str, default: str) -> str:
    """Return *cli_val* if non-empty, else the env var, else *default*."""
    if cli_val:
        return cli_val
    return os.environ.get(env_key) or default


def _ensure_google_enterprise_env() -> None:
    """Ensure the Google enterprise mode env var has a stable default."""
    if DEFAULT_USE_ENTERPRISE:
        os.environ.setdefault(ENV_USE_ENTERPRISE, "True")


def _print_path_status(label: str, path: Path, exists: bool) -> None:
    tick = f"{_GREEN}✓{_R}" if exists else f"{_YELLOW}·{_R}"
    print(f"  {tick} {_DIM}{label}:{_R} {path}")


def _prompt_yes_no(prompt: str, *, default: bool = False) -> bool:
    """Prompt for a yes/no answer and return the parsed boolean value."""
    suffix = "Y/n" if default else "y/N"
    while True:
        try:
            answer = input(f"{prompt} [{suffix}]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False

        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False

        print(f"{_YELLOW}Please answer y or n.{_R}")


def _prompt_text(prompt: str, *, default: str | None = None) -> str | None:
    """Prompt for a text value and return the stripped response."""
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{prompt}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        return default

    return answer or default


def _prompt_exact_confirmation(prompt: str, *, expected: str = "yes") -> bool:
    """Prompt for an exact confirmation token and return True on match."""
    try:
        answer = input(f'{prompt} Type "{expected}" to confirm: ').strip()
    except (EOFError, KeyboardInterrupt):
        return False

    return answer.lower() == expected.lower()


def _can_prompt_user() -> bool:
    """Return True when stdin appears interactive."""
    stdin = getattr(sys, "stdin", None)
    return bool(stdin is not None and stdin.isatty())


def _print_store_profile(title: str, metadata: dict[str, object]) -> None:
    """Print persisted store metadata in a stable human-readable order."""
    print(f"\n{_BOLD}{title}{_R}")
    fields = (
        ("provider", "provider"),
        ("schema version", "schema_version"),
        ("model", "model"),
        ("dimensions", "dimensions"),
        ("dpi", "dpi"),
        ("image format", "image_format"),
        ("retrieval task", "retrieval_task"),
        ("document batch API", "use_batch_api"),
        ("query template version", "query_template_version"),
        ("document template version", "document_template_version"),
    )
    for label, key in fields:
        value = metadata[key]
        if key == "use_batch_api":
            value = "enabled" if bool(value) else "disabled"
        print(f"  {_DIM}{label}:{_R} {value}")


def _resolve_init_retrieval_task(
    retrieval_task: str | None,
    *,
    existing_metadata: dict[str, object] | None,
) -> str:
    """Resolve the init retrieval task, prompting on first-time interactive setup."""
    if retrieval_task is not None:
        return retrieval_task.strip() or DEFAULT_RETRIEVAL_TASK

    if existing_metadata is not None:
        return str(existing_metadata["retrieval_task"]).strip() or DEFAULT_RETRIEVAL_TASK

    if _can_prompt_user() and _prompt_yes_no(
        "Override the default embedding instructions for this database?",
        default=False,
    ):
        response = _prompt_text("Retrieval task", default=DEFAULT_RETRIEVAL_TASK)
        return (response or DEFAULT_RETRIEVAL_TASK).strip() or DEFAULT_RETRIEVAL_TASK

    return DEFAULT_RETRIEVAL_TASK


def _resolve_init_use_batch_api(
    use_batch_api: bool | None,
    *,
    existing_metadata: dict[str, object] | None,
) -> bool:
    """Resolve whether document embedding should use Gemini batch jobs."""
    if use_batch_api is not None:
        return use_batch_api

    if existing_metadata is not None:
        return bool(existing_metadata.get("use_batch_api", DEFAULT_USE_BATCH_API))

    return DEFAULT_USE_BATCH_API


def _print_batch_api_warning() -> None:
    """Print the user-facing Gemini Batch API turnaround warning."""
    print(
        f"\n{_YELLOW}Warning:{_R} Gemini Batch API jobs can take up to 24 hours "
        "to finish, but are usually shorter than that."
    )


def _estimate_pending_embedding_cost(
    *,
    docs_dir: Path,
    embed_dir: Path,
    dpi: int,
) -> dict:
    """Estimate cost for pending supported files discovered recursively."""
    from search_anything.embed import _build_pending_embed_tasks  # noqa: PLC0415
    from search_anything.estimate_cost import estimate_pending_cost_from_tasks  # noqa: PLC0415
    from search_anything.store import get_collection  # noqa: PLC0415

    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    collection = get_collection(embed_dir)
    pending_tasks = _build_pending_embed_tasks(
        docs_dir,
        embed_dir=embed_dir,
        collection=collection,
    )
    return estimate_pending_cost_from_tasks(pending_tasks, dpi=dpi)


# ---------------------------------------------------------------------------
# Subcommand: init
# ---------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace) -> int:
    """Create the standard workspace directories and persist the store profile."""
    from search_anything.store import (  # noqa: PLC0415
        ensure_store_compatibility,
        load_store_metadata,
    )

    dotenv.load_dotenv()

    docs_dir = Path(args.docs_dir)
    embed_dir = Path(args.embed_dir)
    existing_metadata = load_store_metadata(embed_dir)

    model = _resolve_str(
        getattr(args, "model", None),
        ENV_MODEL,
        existing_metadata["model"] if existing_metadata is not None else DEFAULT_MODEL,
    )
    dpi = _resolve_int(
        getattr(args, "dpi", None),
        ENV_DPI,
        existing_metadata["dpi"] if existing_metadata is not None else DEFAULT_DPI,
    )
    image_format = _resolve_str(
        getattr(args, "image_format", None),
        ENV_IMAGE_FORMAT,
        existing_metadata["image_format"]
        if existing_metadata is not None
        else DEFAULT_IMAGE_FORMAT,
    )
    dimensions = _resolve_int(
        getattr(args, "dimensions", None),
        ENV_DIMENSIONS,
        existing_metadata["dimensions"]
        if existing_metadata is not None
        else DEFAULT_DIMENSIONS,
    )

    print(f"\n{_BOLD}Initialising project structure…{_R}\n")

    directories = get_project_directories(docs_dir=docs_dir, embed_dir=embed_dir)
    statuses: list[ProjectPathStatus] = []
    for label, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        statuses.append(ProjectPathStatus(label=label, path=path, exists=path.exists()))

    for s in statuses:
        _print_path_status(s.label, s.path, s.exists)

    retrieval_task = _resolve_init_retrieval_task(
        getattr(args, "retrieval_task", None),
        existing_metadata=existing_metadata,
    )
    use_batch_api = _resolve_init_use_batch_api(
        getattr(args, "use_batch_api", None),
        existing_metadata=existing_metadata,
    )

    if existing_metadata is not None:
        _print_store_profile("Current database metadata", existing_metadata)

    if use_batch_api:
        _print_batch_api_warning()

    metadata = ensure_store_compatibility(
        embed_dir,
        model=model,
        dimensions=dimensions,
        dpi=dpi,
        image_format=image_format,
        retrieval_task=retrieval_task,
        use_batch_api=use_batch_api,
        initialize_if_missing=True,
    )

    if existing_metadata is None:
        _print_store_profile("Store profile", metadata)
    else:
        print(f"\n{_GREEN}Store already initialized; profile unchanged.{_R}")

    print(
        f"\n{_GREEN}Done.{_R} Drop supported files into {_BOLD}{docs_dir}{_R} "
        f"then run {_BOLD}search embed{_R}.\n"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: embed
# ---------------------------------------------------------------------------


def cmd_embed(args: argparse.Namespace) -> int:
    """Embed all unprocessed supported files into the ChromaDB vector store."""
    from search_anything.embed import embed_all_pdfs  # noqa: PLC0415
    from search_anything.store import require_store_metadata  # noqa: PLC0415

    dotenv.load_dotenv()
    _ensure_google_enterprise_env()

    api_key = args.api_key
    max_workers = _resolve_int(args.max_workers, ENV_MAX_WORKERS, DEFAULT_MAX_WORKERS)
    max_retries = _resolve_int(args.max_retries, ENV_MAX_RETRIES, DEFAULT_MAX_RETRIES)

    docs_dir = Path(args.docs_dir)
    embed_dir = Path(args.embed_dir)
    metadata = require_store_metadata(embed_dir)

    if metadata["use_batch_api"]:
        _print_batch_api_warning()

    print(f"\n{_BOLD}Estimating embedding cost for pending supported files…{_R}\n")
    estimate = _estimate_pending_embedding_cost(
        docs_dir=docs_dir,
        embed_dir=embed_dir,
        dpi=metadata["dpi"],
    )

    modalities = estimate.get("modalities", {})
    if estimate.get("pending_tasks", 0) > 0:
        for filename, pages in estimate["per_file"].items():
            print(f"  {_DIM}[pdf]{_R} {filename}: {pages} pending page(s)")

        print("\n  Pending modality units:")
        print(f"    PDFs (pages):  {_BOLD}{modalities.get('pdf_pages', 0)}{_R}")
        print(f"    Images:        {_BOLD}{modalities.get('images', 0)}{_R}")
        print(f"    Text tokens:   {_BOLD}{modalities.get('text_tokens', 0):,}{_R}")
        print(f"    Audio seconds: {_BOLD}{modalities.get('audio_seconds', 0):,.2f}{_R}")
        print(f"    Video frames:  {_BOLD}{modalities.get('video_frames', 0):,}{_R}")

        token_breakdown = estimate.get("token_breakdown", {})
        per_modality_usd = estimate.get("per_modality_usd", {})
        print("\n  Token-equivalent breakdown:")
        for modality in ("pdf", "image", "text", "audio", "video"):
            tokens = token_breakdown.get(modality, 0)
            cost = per_modality_usd.get(modality, 0.0)
            print(f"    {modality:>5}: {_BOLD}{tokens:,}{_R} tokens (~${cost:.4f})")

        print(f"  Total tokens:    {_BOLD}{estimate['total_tokens']:,}{_R}")
        print(f"  Estimated cost:  {_BOLD}{_GREEN}${estimate['estimated_usd']:.4f}{_R}")
        print(
            f"\n  {_DIM}Disclaimer: estimate uses midpoint token assumptions and "
            f"~${0.2}/M token-equivalents. Actual provider billing may vary.{_R}\n"
        )
    else:
        print(
            f"  {_YELLOW}No pending supported files found for cost estimation.{_R}\n"
        )

    if not getattr(args, "yes", False) and not _prompt_yes_no(
        "Proceed with embedding supported files?",
        default=False,
    ):
        print(f"\n{_YELLOW}Embedding cancelled.{_R}\n")
        return 0

    print(f"\n{_BOLD}Embedding files…{_R}\n")
    results = embed_all_pdfs(
        docs_dir,
        embed_dir,
        api_key=api_key or None,
        max_workers=max_workers,
        max_retries=max_retries,
    )
    n = len(results)
    print(f"\n{_GREEN}Done.{_R} {_BOLD}{n}{_R} item(s) newly embedded.\n")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: search
# ---------------------------------------------------------------------------


def cmd_search(args: argparse.Namespace) -> int:
    """Launch the Gradio semantic search UI."""
    from search_anything.search_app import launch_search_app  # noqa: PLC0415

    dotenv.load_dotenv()
    _ensure_google_enterprise_env()

    api_key = args.api_key or ""
    embed_dir = Path(args.embed_dir)
    port = args.port

    print(f"\n{_BOLD}Launching search UI at http://localhost:{port}{_R}\n")
    launch_search_app(
        embed_dir=embed_dir,
        api_key=api_key,
        port=port,
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: estimate-cost
# ---------------------------------------------------------------------------


def cmd_estimate_cost(args: argparse.Namespace) -> int:
    """Estimate the cost to embed supported files in the docs directory."""
    from search_anything.estimate_cost import estimate_cost  # noqa: PLC0415

    docs_dir = Path(args.docs_dir)
    dpi = _resolve_int(getattr(args, "dpi", None), ENV_DPI, DEFAULT_DPI)

    print(f"\n{_BOLD}Estimating embedding cost…{_R}\n")
    result = estimate_cost(docs_dir=docs_dir, dpi=dpi)

    modalities = result.get("modalities", {})
    if not any(modalities.values()) and not result["per_file"]:
        print(f"  {_YELLOW}No supported files found in {docs_dir}{_R}\n")
        return 0

    for filename, pages in result["per_file"].items():
        print(f"  {_DIM}[pdf]{_R} {filename}: {pages} page(s)")

    print("\n  Modality unit counts:")
    print(f"    PDFs (pages):  {_BOLD}{modalities.get('pdf_pages', 0)}{_R}")
    print(f"    Images:        {_BOLD}{modalities.get('images', 0)}{_R}")
    print(f"    Text tokens:   {_BOLD}{modalities.get('text_tokens', 0):,}{_R}")
    print(f"    Audio seconds: {_BOLD}{modalities.get('audio_seconds', 0):,.2f}{_R}")
    print(f"    Video frames:  {_BOLD}{modalities.get('video_frames', 0):,}{_R}")

    token_breakdown = result.get("token_breakdown", {})
    per_modality_usd = result.get("per_modality_usd", {})
    print("\n  Token-equivalent breakdown:")
    for modality in ("pdf", "image", "text", "audio", "video"):
        tokens = token_breakdown.get(modality, 0)
        cost = per_modality_usd.get(modality, 0.0)
        print(f"    {modality:>5}: {_BOLD}{tokens:,}{_R} tokens (~${cost:.4f})")

    print(f"\n  Total tokens:    {_BOLD}{result['total_tokens']:,}{_R}")
    print(f"  Estimated cost:  {_BOLD}{_GREEN}${result['estimated_usd']:.4f}{_R}")
    print(
        f"\n  {_DIM}Disclaimer: estimate uses midpoint token assumptions and "
        f"~${0.2}/M token-equivalents. Actual provider billing may vary.{_R}\n"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: reset-store
# ---------------------------------------------------------------------------


def cmd_reset_store(args: argparse.Namespace) -> int:
    """Remove persisted store artifacts so embeddings can be rebuilt cleanly."""
    from search_anything.store import reset_store  # noqa: PLC0415

    embed_dir = Path(args.embed_dir)

    if not getattr(args, "yes", False) and not _prompt_exact_confirmation(
        f"Delete database under {embed_dir}? This will remove DB/cache/image artifacts.",
        expected="yes",
    ):
        print(f"\n{_YELLOW}Reset cancelled.{_R}\n")
        return 0

    removed = reset_store(embed_dir, remove_images=True)
    if not removed:
        print(f"\n{_YELLOW}No store artifacts found under {embed_dir}.{_R}\n")
        return 0

    print(f"\n{_GREEN}Removed store artifacts:{_R}")
    for path in removed:
        print(f"  {_DIM}- {_R}{path}")
    print()
    return 0


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------


def _interactive_menu() -> int:
    """Show an interactive TUI menu and dispatch the chosen action."""
    print(_BANNER)
    while True:
        print(f"{_BOLD}What would you like to do?{_R}\n")
        for key, label in _MENU_OPTIONS:
            print(f"  {_CYAN}{key}{_R}  {label}")
        print()
        try:
            choice = input(f"{_BOLD}>{_R} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{_DIM}Bye.{_R}\n")
            return 0

        if choice == "1":
            ns = argparse.Namespace(
                docs_dir=str(DEFAULT_DOCS_DIR),
                embed_dir=str(DEFAULT_EMBED_DIR),
                model=None,
                dpi=None,
                image_format=None,
                dimensions=None,
                retrieval_task=None,
            )
            cmd_init(ns)
        elif choice == "2":
            ns = argparse.Namespace(
                docs_dir=str(DEFAULT_DOCS_DIR),
                embed_dir=str(DEFAULT_EMBED_DIR),
                api_key=None,
                max_workers=None,
                max_retries=None,
                yes=False,
            )
            cmd_embed(ns)
        elif choice == "3":
            ns = argparse.Namespace(
                embed_dir=str(DEFAULT_EMBED_DIR),
                api_key=None,
                port=7860,
            )
            cmd_search(ns)
        elif choice == "4":
            ns = argparse.Namespace(
                docs_dir=str(DEFAULT_DOCS_DIR),
                dpi=None,
            )
            cmd_estimate_cost(ns)
        elif choice == "5":
            ns = argparse.Namespace(
                embed_dir=str(DEFAULT_EMBED_DIR),
                yes=False,
            )
            cmd_reset_store(ns)
        elif choice in {"6", "q", "quit", "exit"}:
            print(f"\n{_DIM}Bye.{_R}\n")
            return 0
        else:
            print(f"\n{_YELLOW}Unknown option {choice!r}. Enter 1–6.{_R}\n")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="search",
        description="Multimodal embedding and semantic search via Google Gemini API and ChromaDB.",
    )
    sub = parser.add_subparsers(dest="subcommand")

    # --- init ---
    p_init = sub.add_parser(
        "init",
        help="Create the project directory structure and initialize the store profile.",
    )
    p_init.add_argument(
        "--docs-dir",
        default=str(DEFAULT_DOCS_DIR),
        help=f"Documents directory (default: {DEFAULT_DOCS_DIR}).",
    )
    p_init.add_argument(
        "--embed-dir",
        default=str(DEFAULT_EMBED_DIR),
        help=f"Embeddings directory (default: {DEFAULT_EMBED_DIR}).",
    )
    p_init.add_argument(
        "--model",
        default=None,
        help=f"Embedding model for this store (default: {DEFAULT_MODEL}).",
    )
    p_init.add_argument(
        "--dpi",
        type=int,
        default=None,
        help=f"Render DPI for this store (default: {DEFAULT_DPI}).",
    )
    p_init.add_argument(
        "--format",
        dest="image_format",
        default=None,
        help=f"Image format for this store: png or jpeg (default: {DEFAULT_IMAGE_FORMAT}).",
    )
    p_init.add_argument(
        "--dimensions",
        type=int,
        default=None,
        help=f"Embedding dimensions for this store (default: {DEFAULT_DIMENSIONS}).",
    )
    p_init.add_argument(
        "--retrieval-task",
        default=None,
        help=(
            "Retrieval task label persisted with this store. "
            f"Defaults to {DEFAULT_RETRIEVAL_TASK} when not otherwise provided."
        ),
    )
    p_init.add_argument(
        "--use-batch-api",
        action="store_true",
        default=None,
        help=(
            "Opt in to Gemini Batch API for document embedding. Batch jobs can "
            "take up to 24 hours, though most finish sooner."
        ),
    )

    # --- embed ---
    p_embed = sub.add_parser(
        "embed",
        help="Recursively embed supported files into the vector store.",
    )
    p_embed.add_argument("--docs-dir", default=str(DEFAULT_DOCS_DIR))
    p_embed.add_argument("--embed-dir", default=str(DEFAULT_EMBED_DIR))
    p_embed.add_argument("--api-key", default=None, help="Google API key.")
    p_embed.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Worker count for local preprocessing and non-batch document "
            "embedding requests "
            f"(default: {DEFAULT_MAX_WORKERS})."
        ),
    )
    p_embed.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help=f"Retries per embedding task (default: {DEFAULT_MAX_RETRIES}).",
    )
    p_embed.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip confirmation prompt and proceed with embedding.",
    )

    # --- search ---
    p_search = sub.add_parser("search", help="Launch the Gradio semantic search UI.")
    p_search.add_argument("--embed-dir", default=str(DEFAULT_EMBED_DIR))
    p_search.add_argument("--api-key", default=None, help="Google API key.")
    p_search.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Local port for Gradio (default: 7860).",
    )

    # --- estimate-cost ---
    p_est = sub.add_parser(
        "estimate-cost", help="Estimate embedding cost for supported files in docs/."
    )
    p_est.add_argument("--docs-dir", default=str(DEFAULT_DOCS_DIR))
    p_est.add_argument(
        "--dpi",
        type=int,
        default=None,
        help=f"Render DPI used for token estimation (default: {DEFAULT_DPI}).",
    )

    # --- reset-store ---
    p_reset = sub.add_parser(
        "reset-store",
        help="Delete persisted embedding store artifacts for a clean rebuild.",
    )
    p_reset.add_argument("--embed-dir", default=str(DEFAULT_EMBED_DIR))
    p_reset.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip confirmation prompt and reset immediately.",
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Parse *argv* (or ``sys.argv[1:]``) and dispatch to the right subcommand."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.subcommand is None:
        return _interactive_menu()
    if args.subcommand == "init":
        return cmd_init(args)
    if args.subcommand == "embed":
        return cmd_embed(args)
    if args.subcommand == "search":
        return cmd_search(args)
    if args.subcommand == "estimate-cost":
        return cmd_estimate_cost(args)
    if args.subcommand == "reset-store":
        return cmd_reset_store(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
