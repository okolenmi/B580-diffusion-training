"""What the launcher and the server must agree on: where the project is, the port, the database file.

Standard library only: ``first_run`` reads this before the server's packages exist.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 8766


def database_path(env: Mapping[str, str]) -> Path:
    """``BACKEND_DB_PATH``, or ``backend/data/backend.db`` in the project."""
    return Path(env.get("BACKEND_DB_PATH") or PROJECT_ROOT / "backend" / "data" / "backend.db")


def parse_port(raw: str) -> int:
    """A port number from text; ``ValueError`` when it is not one."""
    if not raw.isdigit() or not 0 < int(raw) < 65536:
        raise ValueError("expected a port number")
    return int(raw)
