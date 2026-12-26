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

from storage.env_file import fill_environment

from .application.services import ApplicationServices
from .bootstrap import build_container
from .config import Settings
from .defaults import PROJECT_ROOT
from .infrastructure.environment.console_reveal import ConsoleReveal
from .infrastructure.environment.console_reveal import install as install_console_reveal
from .infrastructure.journal_log_handler import install as install_journal_handler
from .infrastructure.graph_run.planned_runs_pump import PlannedRunsPump
from .presentation.app import create_app
from .python_floor import require_python


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backend.cli",
        description="Run the training server.",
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

    # Logging first: without a handler Python shows warnings and nothing else, and start-up says things that matter (a run that is still
    # going was picked up again). uvicorn's ``log_level`` configures uvicorn's own loggers only.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    # Before anything reads the environment: what the real environment leaves unset comes from the project's .env.
    fill_environment(PROJECT_ROOT / ".env", os.environ)
    settings = Settings.load(os.environ)
    logging.getLogger().setLevel(settings.log_level)
    overrides = {"host": args.host, "port": args.port, "db_path": None if args.db is None else Path(args.db)}
    settings = replace(settings, **{name: value for name, value in overrides.items() if value is not None})

    # Both graph gateways start children with this process's environment, so the Intel GPU variables are set here, before anything
    # spawns. No torch import.
    from hardware.env import set_perf_env  # noqa: PLC0415

    set_perf_env()

    container = build_container(settings)
    container.journal.add("info", "server", "server started")
    app = create_app(container.services, static_dir=PROJECT_ROOT / "frontend")

    import uvicorn

    # Discovering the node classes imports the ML stack; doing it while the server starts keeps
    # that cost out of the first page load.
    threading.Thread(target=warm_catalog, args=(container.services,), name="catalog-warmup", daemon=True).start()

    PlannedRunsPump(container.services.graphs.start_execution.promote_planned).start()

    # Built by hand (what uvicorn.run does) because uvicorn's logging set-up drops handlers installed before it, and the
    # reveal has to be attached to its loggers afterwards.
    config = uvicorn.Config(app, host=settings.host, port=settings.port, log_level="info", access_log=settings.access_log)
    install_console_reveal(ConsoleReveal.for_this_process())
    install_journal_handler(container.journal)
    uvicorn.Server(config).run()
    return 0


def warm_catalog(services: ApplicationServices) -> None:
    try:
        services.graphs.node_catalog.execute()
    except Exception:  # noqa: BLE001 -- the first request builds it again and reports the real error
        logging.getLogger(__name__).exception("catalog warm-up failed")


if __name__ == "__main__":
    raise SystemExit(main())
