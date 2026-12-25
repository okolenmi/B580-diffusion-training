"""SqliteGraphLibrary -- the GraphLibrary port over ``saved_graphs``. The stored ``graph`` JSON is returned exactly as written."""

from __future__ import annotations

import json
from typing import Any

from ...application.ports.graph_library import GraphLibrary, SavedGraph
from .named_library import SqliteNamedLibrary


class SqliteGraphLibrary(SqliteNamedLibrary[SavedGraph], GraphLibrary):
    TABLE = "saved_graphs"
    COLUMNS = ("graph",)

    def _decode(self, common: dict[str, Any], row) -> SavedGraph:
        return SavedGraph(**common, graph=json.loads(row["graph"]))

    def save(self, name: str, graph: dict, *, description: str = "") -> tuple[SavedGraph, bool]:
        values = {"description": description, "graph": json.dumps(graph)}
        return self._upsert(name, values, "description = :description, graph = :graph", values)
