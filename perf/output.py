"""How the labs (perf, accept, lab) keep their results: whole files (never half of one, also after a power cut mid-write), a JSON file beside the Markdown."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from storage.atomic import AtomicFile


def write_markdown(path: str | Path, text: str | Iterable[str]) -> Path:
    """``text`` is a finished document, written as it is, or its lines."""
    return AtomicFile(path).write_text(text if isinstance(text, str) else "\n".join(text) + "\n")


def write_json(path: str | Path, data: Any) -> Path:
    """Indented; a value JSON has no form for is written as its text."""
    return AtomicFile(path).write_text(json.dumps(data, indent=1, default=str))


def read_json(path: str | Path, missing: Any = None) -> Any:
    """What ``write_json`` stored, or ``missing`` when there is no such file."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else missing


def write_result(folder: str | Path, name: str, markdown: str | Iterable[str], data: Any) -> Path:
    """``<folder>/<name>.json`` for programs and ``<name>.md`` for people; returns the Markdown file."""
    write_json(Path(folder) / f"{name}.json", data)
    return write_markdown(Path(folder) / f"{name}.md", markdown)
