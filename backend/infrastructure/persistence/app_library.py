"""SqliteAppLibrary -- the AppLibrary port over ``apps``.

The version moves inside the UPDATE statement, so it is decided against the row as it is at that moment, not as a tab last read it. The stored
document is returned exactly as written.
"""

from __future__ import annotations

import json
from typing import Any

from ...application.ports.app_library import AppLibrary, SavedApp
from .named_library import SqliteNamedLibrary

# A replace empties the page values, and the version moves only when the graph changed.
_REPLACE = ("description = :description, doc = :doc, values_json = NULL, "
            "version = CASE WHEN graph_hash != :graph_hash THEN version + 1 ELSE version END, graph_hash = :graph_hash")


class SqliteAppLibrary(SqliteNamedLibrary[SavedApp], AppLibrary):
    TABLE = "apps"
    COLUMNS = ("version", "graph_hash", "doc", "values_json")

    def _decode(self, common: dict[str, Any], row) -> SavedApp:
        return SavedApp(**common, version=row["version"], graph_hash=row["graph_hash"], doc=json.loads(row["doc"]),
                        values=json.loads(row["values_json"]) if row["values_json"] else {})

    def save(self, name: str, doc: dict, *, graph_hash: str, description: str = "") -> tuple[SavedApp, bool]:
        values = {"description": description, "doc": json.dumps(doc), "graph_hash": graph_hash}
        return self._upsert(name, {**values, "version": 1}, _REPLACE, values)

    def put_values(self, name: str, values: dict) -> bool:
        with self._db.connection() as conn:
            cursor = conn.execute("UPDATE apps SET values_json = ? WHERE name = ?", (json.dumps(values), name))
        return cursor.rowcount > 0
