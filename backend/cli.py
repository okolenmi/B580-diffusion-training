"""CLI entry point.

Run from the repository root:

    python -m backend.cli [--host H] [--port P] [--db PATH]

All environment/argument side effects are confined to ``main()``:
importing any other backend module does nothing on its own.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
from dataclasses import replace
from pathlib import Path

from .bootstrap import build_container
from .infrastructure.environment.console_reveal import ConsoleReveal
from .infrastructure.environment.console_reveal import install as install_console_reveal
from .infrastructure.environment.env_file import fill_environment
from .infrastructure.journal_log_handler import install as install_journal_handler
from .infrastructure.graph_run.planned_runs_pump import PlannedRunsPump
from .config import PROJECT_ROOT, Settings
from .presentation.app import create_app
from .python_floor import require_python


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backend.cli",
        description="Run the training backend (clean-room replacement for server/).",
    )
    parser.add_argument("--host", default=None, help="bind address (default: env/127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port (default: env/8766)")
    parser.add_argument("--db", default=None, help="SQLite file (default: env/backend/data/backend.db)")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Before argument parsing and before anything imports torch: an
    # interpreter that is too old should say so in one line, rather than
    # reaching the schema layer and producing a wrong answer there.
    require_python()

    args = build_parser().parse_args(argv)

    # Logging first, before anything that logs during start-up. Placed
    # here rather than just before uvicorn.run because the interesting
    # start-up lines come from build_container's startup reconcile --
    # including "adopted N still-running graph execution(s)", which is
    # the one line that tells an operator who just restarted the server
    # that a run was re-attached to rather than thrown away. Configuring
    # logging after it means exactly those lines are the ones lost, since
    # without a handler Python's last resort shows WARNING and nothing
    # else.
    #
    # uvicorn's ``log_level`` configures uvicorn's own loggers only, so
    # it does not cover the backend's twelve logger.info calls.
    logging.basicConfig(
        level=os.environ.get("BACKEND_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    # Entry-point parity with the retired server_cli (archived with M9):
    # both gateways spawn children via os.environ.copy(), so the XPU
    # perf env must be set in THIS process before anything spawns. Pure
    # os.environ writes, no torch import -- safe before any child.
    from engine.xpu_env import set_perf_env  # noqa: PLC0415

    set_perf_env()

    # Before anything reads the environment: what the real environment leaves unset comes from the project's .env.
    fill_environment(PROJECT_ROOT / ".env", os.environ)
    settings = Settings.load(os.environ)
    overrides = {}
    if args.host is not None:
        overrides["host"] = args.host
    if args.port is not None:
        overrides["port"] = args.port
    if args.db is not None:
        overrides["db_path"] = Path(args.db)
    if overrides:
        settings = replace(settings, **overrides)

    container = build_container(settings)
    container.journal.add("info", "server", "server started")
    # The frontend ships with the repo (not with the user's project
    # root): one directory above this package.
    static_dir = Path(__file__).resolve().parent.parent / "frontend"
    app = create_app(container.services, static_dir=static_dir)

    import uvicorn

    # Discovering the node classes imports the ML stack; doing it while the server starts keeps
    # that cost out of the first page load.
    threading.Thread(target=warm_catalog, args=(container.services,), name="catalog-warmup", daemon=True).start()

    PlannedRunsPump(container.services.graphs.start_execution.promote_planned).start()

    # One access line per request buries the lines that matter (a page polls several routes a second);
    # BACKEND_ACCESS_LOG=1 brings them back for the rare case of checking whether a request arrived.
    access_log = os.environ.get("BACKEND_ACCESS_LOG", "").lower() in ("1", "true", "yes", "on")
    # Built by hand (what uvicorn.run does) because uvicorn's logging set-up drops handlers installed before it, and the
    # reveal has to be attached to its loggers afterwards.
    config = uvicorn.Config(app, host=settings.host, port=settings.port, log_level="info", access_log=access_log)
    install_console_reveal(ConsoleReveal.for_this_process())
    install_journal_handler(container.journal)
    uvicorn.Server(config).run()
    return 0


def warm_catalog(services: object) -> None:
    try:
        services.graphs.node_catalog.execute()
    except Exception:  # noqa: BLE001 -- the first request builds it again and reports the real error
        logging.getLogger(__name__).exception("catalog warm-up failed")


if __name__ == "__main__":
    raise SystemExit(main())
