"""One SQLite file with a schema of its own: how it is opened, brought up to date and closed."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Self

BUSY_SECONDS = 30.0  # how long a writer waits for another one before giving up


class SqliteFile:
    """A subclass gives ``SCHEMA`` ("create ... if not exists" statements) and raises ``VERSION`` when the schema grows.

    A file that is up to date is opened without writing, so it opens while another connection writes. A file opened with
    ``create=False`` has to exist and is left as it is. ``THREADED`` lets other threads use the connection; the subclass
    then holds ``self._lock`` around each read and writes inside ``transaction``.
    """

    SCHEMA = ""
    VERSION = 1
    THREADED = False

    def __init__(self, path: str | Path, *, create: bool = True):
        self.path = Path(path)
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise sqlite3.OperationalError(f"{self.path} does not exist")
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, timeout=BUSY_SECONDS, check_same_thread=not self.THREADED)
        try:
            self._configure()
            if create and self._db.execute("pragma user_version").fetchone()[0] < self.VERSION:
                self._upgrade()
                self._db.execute(f"pragma user_version = {int(self.VERSION)}")
                self._db.commit()
        except BaseException:
            self._db.close()
            raise

    def _configure(self) -> None:
        """Settings that belong to the connection, set each time the file is opened."""

    def _upgrade(self) -> None:
        self._db.executescript(self.SCHEMA)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """The connection for one unit of work: committed when the block ends, rolled back when it raises."""
        with self._lock, self._db:
            yield self._db

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
