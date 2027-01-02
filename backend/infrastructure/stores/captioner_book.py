"""FileCaptionerBook -- the saved captioners in one JSON file beside the server's data."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from storage.atomic import AtomicFile

from ...application.errors import InvalidQueryError
from ...application.ports.captioners import CaptionerBook


class FileCaptionerBook(CaptionerBook):
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, dict]:
        try:
            return {entry["name"]: entry for entry in json.loads(self._path.read_text(encoding="utf-8"))}
        except FileNotFoundError:
            return {}

    def _write(self, entries: dict[str, dict]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        AtomicFile(self._path).write_json([entries[name] for name in sorted(entries)], indent=1)

    def entries(self) -> list[dict]:
        with self._lock:
            entries = self._read()
        return [entries[name] for name in sorted(entries)]

    def save(self, entry: dict, *, replaces: str = "") -> None:
        with self._lock:
            entries = self._read()
            if entry["name"] != replaces and entry["name"] in entries:
                raise InvalidQueryError(f"there is already a captioner called {entry['name']!r}")
            entries.pop(replaces, None)
            entries[entry["name"]] = entry
            self._write(entries)

    def delete(self, name: str) -> None:
        with self._lock:
            entries = self._read()
            if entries.pop(name, None) is None:
                raise InvalidQueryError(f"no saved captioner called {name!r}")
            self._write(entries)
