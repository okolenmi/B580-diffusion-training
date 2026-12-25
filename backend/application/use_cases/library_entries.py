"""What a person can do with a library of named documents, whatever it keeps: look one up, list them, drop one.

Each kind of library writes in its own way (``save_graph``, ``save_app``); what its entries are called and how a bad request about one
is answered is its ``EntryKind``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..errors import ApplicationError, AppNotFoundError, GraphNotFoundError, InvalidQueryError
from ..limits import MAX_APP_DESCRIPTION, MAX_GRAPH_DESCRIPTION
from ..names import APP_NAME, GRAPH_NAME, NameRule
from ..ports.named_library import LibraryEntry, NamedLibrary


@dataclass(frozen=True, slots=True)
class EntryKind:
    """What one library's entries are called, and the limit and the refusals that go with them."""

    noun: str
    names: NameRule
    unknown: type[ApplicationError]
    description_limit: int

    def missing(self, name: str) -> ApplicationError:
        return self.unknown(f"no saved {self.noun} named {name!r}")

    def find[E: LibraryEntry](self, library: NamedLibrary[E], raw: str) -> E:
        name = self.names.require(raw)
        entry = library.get(name)
        if entry is None:
            raise self.missing(name)
        return entry

    def require_description(self, description: str) -> None:
        if len(description) > self.description_limit:
            raise InvalidQueryError(f"description must be at most {self.description_limit} characters")


GRAPHS = EntryKind("graph", GRAPH_NAME, GraphNotFoundError, MAX_GRAPH_DESCRIPTION)
APPS = EntryKind("app", APP_NAME, AppNotFoundError, MAX_APP_DESCRIPTION)


class GetEntry[E: LibraryEntry, D]:
    def __init__(self, library: NamedLibrary[E], kind: EntryKind, present: Callable[[E], D]) -> None:
        self._library = library
        self._kind = kind
        self._present = present

    def execute(self, name: str) -> D:
        return self._present(self._kind.find(self._library, name))


class ListEntries[E: LibraryEntry, S]:
    """Summaries without the documents, most recently updated first: what a picker shows before anything is opened."""

    def __init__(self, library: NamedLibrary[E], present: Callable[[E], S]) -> None:
        self._library = library
        self._present = present

    def execute(self) -> tuple[S, ...]:
        return tuple(map(self._present, self._library.entries()))


class DeleteEntry[E: LibraryEntry]:
    def __init__(self, library: NamedLibrary[E], kind: EntryKind) -> None:
        self._library = library
        self._kind = kind

    def execute(self, name: str) -> None:
        clean = self._kind.names.require(name)
        if not self._library.delete(clean):
            raise self._kind.missing(clean)
