"""SqlitePeakStore -- remembered memory peaks, one SQLite file.

Recording is one ``INSERT ... ON CONFLICT DO UPDATE`` that keeps the maximum, so processes recording at the same instant cannot lose each
other's peak. The file is a cache: it is opened for each operation, and one SQLite could not have written is discarded and made again
(damage reads as unknown and costs a re-measure, never correctness).

Implements the application's ``PeakStore`` port: admission reads through ``peak_mb``, the supervisor's watcher writes through ``record``.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from storage.sqlite import SqliteFile

from ...application.ports.peak_store import PeakStore

logger = logging.getLogger(__name__)

#: The only header a SQLite database can start with.
_SQLITE_HEADER = b"SQLite format 3\x00"


class _PeakFile(SqliteFile):
    SCHEMA = """
    create table if not exists memory_peaks (
        fingerprint text primary key,
        peak_mb real not null,
        samples integer not null default 1,
        updated_at text not null default (datetime('now'))
    );
    """


def _identity(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


class SqlitePeakStore(PeakStore):
    """Remembered peaks, per configuration; safe to share between threads and processes."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        with self._transaction():
            pass  # make the file now, so a folder that cannot be written fails at start-up

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """One connection and one transaction on a usable file, closed afterwards."""
        self._discard_if_not_a_database()
        with _PeakFile(self._db_path) as file, file.transaction() as db:
            yield db

    def _discard_if_not_a_database(self) -> bool:
        """Discard a file SQLite could not have written. True when discarded.

        The header is checked rather than ``sqlite3.DatabaseError`` caught around statements: a healthy but busy database raises that too
        (``database is locked``), and discarding it would throw away real measurements.

        **An empty file is not damage.** ``sqlite3.connect`` creates the file at zero length and writes the header at the first commit, so a
        peer that is creating the store right now looks exactly like a file with no header, and deleting it would pull the file from under
        the peer's open connection. SQLite treats a zero-length file as a new database.

        A file with other content is not ours and is discarded, but only if it is still the very file that was inspected: of two processes
        that both found the same bad file, the second would otherwise delete the clean store the first had just written.
        """
        try:
            with open(self._db_path, "rb") as fh:
                header = fh.read(16)
                inspected = os.fstat(fh.fileno())
        except FileNotFoundError:
            return False
        except OSError as exc:
            # Unreadable is not the same as damaged: leave the file be
            # and let SQLite fail with the real reason.
            logger.warning(
                "peak store %s unreadable before connect: %s", self._db_path, exc
            )
            return False
        if header == _SQLITE_HEADER or header == b"":
            return False
        try:
            now = os.stat(self._db_path)
            # Identity is more than the inode number: a filesystem hands a
            # freed inode straight to the next file created, so a peer's
            # replacement can carry the same number. Size and modification
            # time tell the two files apart.
            if _identity(now) != _identity(inspected):
                return False  # a peer already replaced it; theirs is the clean one
            self._db_path.unlink()
        except FileNotFoundError:
            return False  # a peer discarded it first
        except OSError as exc:
            # Not removed: the next statement surfaces the same truth
            # instead of a silent fake-miss.
            logger.warning(
                "peak store %s is not a database and could not be discarded: %s",
                self._db_path, exc,
            )
            return False
        logger.warning(
            "peak store %s did not have a SQLite header; discarded "
            "-- a damaged cache costs a re-measure, not correctness",
            self._db_path,
        )
        return True

    def record(self, fingerprint: str, peak_mb: float) -> float:
        with self._transaction() as db:
            db.execute(
                "insert into memory_peaks (fingerprint, peak_mb) values (?, ?) "
                "on conflict(fingerprint) do update set peak_mb = max(peak_mb, excluded.peak_mb), "
                "samples = samples + 1, updated_at = datetime('now')",
                (fingerprint, float(peak_mb)),
            )
            return float(db.execute("select peak_mb from memory_peaks where fingerprint = ?", (fingerprint,)).fetchone()[0])

    def peak_mb(self, fingerprint: str) -> float | None:
        with self._transaction() as db:
            row = db.execute("select peak_mb from memory_peaks where fingerprint = ?", (fingerprint,)).fetchone()
        return None if row is None else float(row[0])

    def forget(self, fingerprint: str) -> None:
        with self._transaction() as db:
            db.execute("delete from memory_peaks where fingerprint = ?", (fingerprint,))
