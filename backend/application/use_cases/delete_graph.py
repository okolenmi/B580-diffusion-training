"""DeleteGraph -- remove one saved graph (404 when unknown)."""

from __future__ import annotations

from ..dto import DeleteGraphResult
from ..errors import GraphNotFoundError
from ..names import GRAPH_NAME
from ..ports.graph_library import GraphLibrary


class DeleteGraph:
    def __init__(self, library: GraphLibrary) -> None:
        self._library = library

    def execute(self, name: str) -> DeleteGraphResult:
        clean_name = GRAPH_NAME.require(name)
        if not self._library.delete(clean_name):
            raise GraphNotFoundError(f"no saved graph named {clean_name!r}")
        return DeleteGraphResult(deleted=True)
