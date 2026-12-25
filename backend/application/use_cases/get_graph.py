"""GetGraph -- one saved graph's stored payload, verbatim.

404 ``graph_not_found`` when the name is unknown; the payload is never
re-validated here (validation belongs to running the graph).
"""

from __future__ import annotations

from ..dto import SavedGraphDTO, to_saved_graph_dto
from ..errors import GraphNotFoundError
from ..names import GRAPH_NAME
from ..ports.graph_library import GraphLibrary


class GetGraph:
    def __init__(self, library: GraphLibrary) -> None:
        self._library = library

    def execute(self, name: str) -> SavedGraphDTO:
        clean_name = GRAPH_NAME.require(name)
        saved = self._library.get(clean_name)
        if saved is None:
            raise GraphNotFoundError(f"no saved graph named {clean_name!r}")
        return to_saved_graph_dto(saved)
