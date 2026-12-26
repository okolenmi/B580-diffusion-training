"""The project's ``.env``: KEY=VALUE lines that fill in what the real environment leaves unset.

The same file ``run_server_linux.sh`` reads, so one file configures the launcher, the server and the test runner. A variable that is already set always wins
(``COMFY_DIR=/other ./run_server_linux.sh`` overrides the file for that one start). Not python-dotenv: this is a few lines of parsing.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from pathlib import Path


def read_env_file(path: Path) -> dict[str, str]:
    """``{}`` when the file does not exist. Blank lines, ``#`` comments and lines without ``=`` are skipped; one pair of quotes is stripped."""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key:
            values.setdefault(key, value.strip().strip('"').strip("'"))  # the first of a repeated key wins, as the launcher script does
    return values


def fill_environment(path: Path, environ: MutableMapping[str, str]) -> None:
    """Set each variable of the file that ``environ`` does not have yet (the children the server starts inherit them)."""
    for key, value in read_env_file(path).items():
        environ.setdefault(key, value)
