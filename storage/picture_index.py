"""The index of a picture folder: which file is which picture. Written while pictures are saved, read to compare runs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .atomic import AtomicFile


class PictureIndex:
    """``index.json`` of one folder: a list of entries, each a ``file`` name and what made that picture (``recipe``, ``step`` and so on)."""

    FILE = "index.json"

    def __init__(self, directory: str | Path):
        self.path = Path(directory) / self.FILE

    def write(self, entries: Sequence[dict]) -> None:
        AtomicFile(self.path).write_json(list(entries), indent=1, sort_keys=True)

    def read(self) -> list[dict]:
        """The entries that name a file; empty for a folder without a readable index, which is then not a picture folder."""
        try:
            entries = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(entries, list):
            return []
        return [e for e in entries if isinstance(e, dict) and isinstance(e.get("file"), str)]
