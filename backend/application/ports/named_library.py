"""A library of documents kept under a name: what saved graphs and saved apps have in common.

The document is stored verbatim, unknown keys included. A missing name is an answer, never an error: ``get`` gives None and ``delete`` False.
How an entry is written differs between libraries, so each names its own ``save``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class LibraryEntry:
    """One row of a library."""

    name: str
    description: str
    created_at: datetime
    updated_at: datetime


class NamedLibrary[E: LibraryEntry](ABC):
    @abstractmethod
    def get(self, name: str) -> E | None:
        raise NotImplementedError

    @abstractmethod
    def entries(self) -> tuple[E, ...]:
        """Most recently updated first."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, name: str) -> bool:
        """Remove one entry; False when there was none."""
        raise NotImplementedError
