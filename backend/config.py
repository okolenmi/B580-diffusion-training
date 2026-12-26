"""Application settings: a frozen value object, loaded explicitly.

Nothing here touches the environment at import time: the CLI calls ``Settings.load()`` and hands the result to the composition root.
Every other module receives its configuration through constructor injection.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .application.memory_ledger import DEFAULT_FOREIGN_RESERVE_MB, DEFAULT_PROCESS_OVERHEAD_MB
from .defaults import DEFAULT_PORT, PROJECT_ROOT, database_path, parse_port

logger = logging.getLogger(__name__)

#: How a graph execution runs. ``child`` isolates it from the API server process (a device fault or an OOM kill takes the run down, not
#: the server, and a run survives a restart); ``inprocess`` runs the same producer on a thread here and is the fallback should the
#: child path break on some machine.
GRAPH_EXECUTION_CHILD = "child"
GRAPH_EXECUTION_INPROCESS = "inprocess"
GRAPH_EXECUTION_MODES = (GRAPH_EXECUTION_CHILD, GRAPH_EXECUTION_INPROCESS)
DEFAULT_GRAPH_EXECUTION_MODE = GRAPH_EXECUTION_CHILD
DEFAULT_HOST = "127.0.0.1"


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime configuration for one backend process."""

    project_root: Path
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    db_path: Path = database_path({})
    #: Which gateway the supervisor gets. An environment variable rather than a stored setting because it decides how this process is
    #: built, and has to be readable before anything is wired.
    graph_execution_mode: str = DEFAULT_GRAPH_EXECUTION_MODE
    #: Device-MB accounting (ADR 0005): capacity is ``total - foreign`` (the desktop and other applications sharing the card), and a
    #: grant in device MB is allocator MB plus the per-process overhead.
    memory_foreign_reserve_mb: float = DEFAULT_FOREIGN_RESERVE_MB
    memory_process_overhead_mb: float = DEFAULT_PROCESS_OVERHEAD_MB
    #: Level of the backend's own loggers (uvicorn configures only its own).
    log_level: str = "INFO"
    #: One line per request. Off by default: a page polls several routes a second and buries the lines that matter.
    access_log: bool = False

    @classmethod
    def load(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Settings from the environment: ``BACKEND_HOST``, ``BACKEND_PORT``, ``BACKEND_DB_PATH``, ``BACKEND_GRAPH_EXECUTION``,
        ``BACKEND_MEMORY_FOREIGN_RESERVE_MB``, ``BACKEND_MEMORY_PROCESS_OVERHEAD_MB``, ``BACKEND_LOG_LEVEL``, ``BACKEND_ACCESS_LOG``.

        A value that cannot be used is ignored with a warning: a typo in a convenience variable must not stop the server from starting.
        """
        env = os.environ if env is None else env
        return cls(
            project_root=PROJECT_ROOT,
            host=env.get("BACKEND_HOST", DEFAULT_HOST),
            port=_value(env, "BACKEND_PORT", parse_port, DEFAULT_PORT),
            db_path=database_path(env),
            graph_execution_mode=_value(env, "BACKEND_GRAPH_EXECUTION", _mode, DEFAULT_GRAPH_EXECUTION_MODE),
            memory_foreign_reserve_mb=_value(env, "BACKEND_MEMORY_FOREIGN_RESERVE_MB", _megabytes, DEFAULT_FOREIGN_RESERVE_MB),
            memory_process_overhead_mb=_value(env, "BACKEND_MEMORY_PROCESS_OVERHEAD_MB", _megabytes, DEFAULT_PROCESS_OVERHEAD_MB),
            log_level=_value(env, "BACKEND_LOG_LEVEL", _log_level, "INFO"),
            access_log=env.get("BACKEND_ACCESS_LOG", "").lower() in ("1", "true", "yes", "on"),
        )


def _value[T](env: Mapping[str, str], name: str, parse: Callable[[str], T], default: T) -> T:
    """The variable ``name`` through ``parse``; the default when it is absent, or (with a warning) when ``parse`` refuses it."""
    raw = env.get(name)
    if raw is None:
        return default
    try:
        return parse(raw)
    except ValueError as exc:
        logger.warning("ignoring %s=%r: %s", name, raw, exc)
        return default


def _mode(raw: str) -> str:
    if raw not in GRAPH_EXECUTION_MODES:
        raise ValueError(f"expected one of {', '.join(GRAPH_EXECUTION_MODES)}")
    return raw


def _megabytes(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("expected a number of MB") from None
    # A negative foreign reserve would raise the ledger's capacity above the physical card and admit past it.
    if not value >= 0:
        raise ValueError("expected a number of MB, not negative")
    return value


def _log_level(raw: str) -> str:
    level = raw.upper()
    if level not in logging.getLevelNamesMapping():
        raise ValueError("expected a logging level name")
    return level
