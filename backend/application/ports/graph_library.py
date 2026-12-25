"""GraphLibrary port -- named server-side graph storage.

Saving never validates class names or edges: a graph saved while a class is missing still loads later, because validation runs at *run* time.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

from .named_library import LibraryEntry, NamedLibrary

__all__ = ["GraphLibrary", "SavedGraph"]


@dataclass(frozen=True, slots=True)
class SavedGraph(LibraryEntry):
    """``graph`` is the decoded stored payload."""

    graph: dict

    @property
    def node_count(self) -> int:
        """Nodes in the stored graph (0 when absent/malformed payload)."""
        nodes = self.graph.get("nodes")
        return len(nodes) if isinstance(nodes, list) else 0


class GraphLibrary(NamedLibrary[SavedGraph]):
    @abstractmethod
    def save(self, name: str, graph: dict, *, description: str = "") -> tuple[SavedGraph, bool]:
        """Upsert; ``(row, created)`` -- ``created`` distinguishes 201 from 200 at the API boundary."""
        raise NotImplementedError
