"""Configuration defaults read from the environment: which execution path a server starts with, and the memory constants it can pin.

Run directly: python backend/tests/test_config_defaults.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.tests.support import check, finish


def test_the_default_is_the_child() -> None:
    print("\n== the default is isolation, and stays that way ==")
    from backend.config import (
        DEFAULT_GRAPH_EXECUTION_MODE,
        GRAPH_EXECUTION_CHILD,
        Settings,
    )

    # The tests build their own gateway explicitly, so the default is the one thing they never exercise.
    check(DEFAULT_GRAPH_EXECUTION_MODE == GRAPH_EXECUTION_CHILD,
          f"the named default is the child gateway (got {DEFAULT_GRAPH_EXECUTION_MODE!r})")
    check(Settings.load({}).graph_execution_mode == GRAPH_EXECUTION_CHILD,
          "and an unset environment gets it")
    check(Settings(project_root=Path(".")).graph_execution_mode == GRAPH_EXECUTION_CHILD,
          "and so does a constructed Settings, whose field default and the "
          "env default are separate paths that could disagree")

    # The rollback to the in-process path keeps working.
    check(
        Settings.load({"BACKEND_GRAPH_EXECUTION": "inprocess"}).graph_execution_mode
        == "inprocess",
        "and the rollback still overrides it",
    )


def test_memory_mb_settings_from_env() -> None:
    print("\n== memory MB settings (ADR 0005 constants) ==")
    from backend.application.memory_ledger import (
        DEFAULT_FOREIGN_RESERVE_MB,
        DEFAULT_PROCESS_OVERHEAD_MB,
    )
    from backend.config import Settings

    plain = Settings.load({})
    check(
        plain.memory_foreign_reserve_mb == DEFAULT_FOREIGN_RESERVE_MB
        and plain.memory_process_overhead_mb == DEFAULT_PROCESS_OVERHEAD_MB,
        "unset environment gets the measured ADR defaults",
    )
    pinned = Settings.load({
        "BACKEND_MEMORY_FOREIGN_RESERVE_MB": "2048",
        "BACKEND_MEMORY_PROCESS_OVERHEAD_MB": "768.5",
    })
    check(
        pinned.memory_foreign_reserve_mb == 2048.0
        and pinned.memory_process_overhead_mb == 768.5,
        "and both constants pin from the environment",
    )
    garbage = Settings.load({"BACKEND_MEMORY_FOREIGN_RESERVE_MB": "lots"})
    check(
        garbage.memory_foreign_reserve_mb == DEFAULT_FOREIGN_RESERVE_MB,
        "garbage falls back to the default, not to a crash",
    )
    negative = Settings.load({"BACKEND_MEMORY_FOREIGN_RESERVE_MB": "-1"})
    check(
        negative.memory_foreign_reserve_mb == DEFAULT_FOREIGN_RESERVE_MB,
        "a negative reserve falls back -- it would admit past the card",
    )


def main() -> None:
    test_the_default_is_the_child()
    test_memory_mb_settings_from_env()
    finish()


if __name__ == "__main__":
    main()
