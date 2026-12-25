"""The SQLite side of ``NamedLibrary``: one table per library, ``name`` as its key, ``created_at`` and ``updated_at`` in every row."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime
from typing import Any, ClassVar

from ...application.ports.clock import Clock
from ...application.ports.named_library import LibraryEntry, NamedLibrary
from .sqlite import SqliteDatabase


class SqliteNamedLibrary[E: LibraryEntry](NamedLibrary[E], ABC):
    #: The table, and the columns ``_decode`` reads besides the four every entry has. Both are constants of the class, never input.
    TABLE: ClassVar[str]
    COLUMNS: ClassVar[tuple[str, ...]]

    def __init__(self, db: SqliteDatabase, clock: Clock) -> None:
        self._db = db
        self._clock = clock

    @abstractmethod
    def _decode(self, common: dict[str, Any], row) -> E:
        """The entry of ``row``; ``common`` holds the fields every entry has."""

    def _entry(self, row) -> E:
        common = {"name": row["name"], "description": row["description"], "created_at": datetime.fromisoformat(row["created_at"]),
                  "updated_at": datetime.fromisoformat(row["updated_at"])}
        return self._decode(common, row)

    def _select(self, tail: str) -> str:
        columns = ", ".join(("name", "description", "created_at", "updated_at", *self.COLUMNS))
        return f"SELECT {columns} FROM {self.TABLE} {tail}"

    def _upsert(self, name: str, new: Mapping[str, Any], replace: str, arguments: Mapping[str, Any]) -> tuple[E, bool]:
        """``new`` are the columns of a first save; ``replace`` is the SET clause of a later one, with ``:name`` parameters from ``arguments``.

        Insert-or-ignore, then update: two tabs saving one name cannot race, and ``created`` falls out of the insert's row count."""
        now = self._clock.now().isoformat()
        row = {"name": name, **new, "created_at": now, "updated_at": now}
        with self._db.connection() as conn:
            cursor = conn.execute(f"INSERT OR IGNORE INTO {self.TABLE} ({', '.join(row)}) VALUES ({', '.join(':' + c for c in row)})", row)
            created = cursor.rowcount > 0
            if not created:
                conn.execute(f"UPDATE {self.TABLE} SET {replace}, updated_at = :updated_at WHERE name = :name",
                             {**arguments, "updated_at": now, "name": name})
            stored = conn.execute(self._select("WHERE name = ?"), (name,)).fetchone()
        return self._entry(stored), created

    def get(self, name: str) -> E | None:
        with self._db.connection() as conn:
            row = conn.execute(self._select("WHERE name = ?"), (name,)).fetchone()
        return self._entry(row) if row else None

    def entries(self) -> tuple[E, ...]:
        with self._db.connection() as conn:
            rows = conn.execute(self._select("ORDER BY updated_at DESC, name ASC")).fetchall()
        return tuple(self._entry(row) for row in rows)

    def delete(self, name: str) -> bool:
        with self._db.connection() as conn:
            cursor = conn.execute(f"DELETE FROM {self.TABLE} WHERE name = ?", (name,))
        return cursor.rowcount > 0
