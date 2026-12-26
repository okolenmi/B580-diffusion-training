"""FileJournal -- the Journal port as a bounded list in memory with a JSON-lines file behind it.

The newest ``keep`` entries are held; the file is appended to and cut back to ``keep`` lines when it has grown to twice that, so it
neither grows forever nor is rewritten on every line. A restart reads it back and numbers on from the last entry. A journal that starts with no entries (a new
project, or the file deleted) numbers on from ``start``: pages remember the numbers they have seen and cleared, and a count that began again at
1 would be hidden from them.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from storage.atomic import AtomicFile

from ...application.ports.journal import LEVELS, Journal, JournalEntry

logger = logging.getLogger(__name__)

MAX_TEXT = 4000


class FileJournal(Journal):
    def __init__(self, path: Path, *, keep: int = 2000, start: int = 0) -> None:
        self._path = path
        self._keep = keep
        self._lock = threading.Lock()
        self._entries: deque[JournalEntry] = deque(maxlen=keep)
        self._lines_on_disk = 0
        self._seq = start
        self._load()

    def _load(self) -> None:
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError:
            return
        lines = text.splitlines()
        # A file that ends mid-line is rewritten at the next entry: appending would glue that entry to the torn one and lose both.
        self._lines_on_disk = len(lines) if not text or text.endswith("\n") else 2 * self._keep
        for line in lines:
            try:
                raw = json.loads(line)
                self._entries.append(JournalEntry(int(raw["seq"]), float(raw["at"]), str(raw["level"]), str(raw["source"]), str(raw["text"])))
            except (ValueError, KeyError, TypeError):
                continue  # a torn line from a power cut costs that line only
        if self._entries:
            self._seq = self._entries[-1].seq

    def add(self, level: str, source: str, text: str) -> JournalEntry:
        text = text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + " ..."
        with self._lock:
            self._seq += 1
            entry = JournalEntry(self._seq, time.time(), level if level in LEVELS else "info", source[:40], text)
            self._entries.append(entry)
            self._append(entry)
        return entry

    def _append(self, entry: JournalEntry) -> None:
        try:
            if self._lines_on_disk >= 2 * self._keep:
                AtomicFile(self._path).write_text("".join(map(self._line, self._entries)))
                self._lines_on_disk = len(self._entries)
                return
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a", encoding="utf-8") as handle:
                handle.write(self._line(entry))
            self._lines_on_disk += 1
        except OSError as error:
            # Not logged through ``logging``: the journal listens to it, and a failing disk would then write about itself without end.
            self._lines_on_disk = 0
            print(f"journal: could not write {self._path}: {error}")

    @staticmethod
    def _line(entry: JournalEntry) -> str:
        return json.dumps(asdict(entry)) + "\n"

    def after(self, seq: int, limit: int) -> tuple[JournalEntry, ...]:
        with self._lock:
            fresh = [e for e in self._entries if e.seq > seq]
        return tuple(fresh[-limit:])

    def last_seq(self) -> int:
        with self._lock:
            return self._seq
