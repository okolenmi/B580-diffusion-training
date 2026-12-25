"""The writes of the app library: save one, keep what was typed into its page, and replace the graph it owns.

The shape check in ``domain/app.py`` runs on save, so a document the frontend cannot render never reaches the table -- while whether
a card's *target* still exists is deliberately not checked here (an app whose snapshot changed must still be loadable; see
``ResolveBoard``).
"""

from __future__ import annotations

import json

from ...domain.app import graph_hash, normalize_app_doc, validate_app_doc
from ..dto import (
    SaveAppGraphResult,
    SaveAppResult,
    to_saved_app_dto,
)
from ..errors import AppInvalidError, InvalidQueryError
from ..limits import MAX_APP_VALUES
from ..ports.app_library import AppLibrary
from .graph_modules import STATUS_OK, STATUS_WIRED, ResolveBoard
from .library_entries import APPS
from .save_graph import normalize_graph_payload


class SaveApp:
    def __init__(self, library: AppLibrary) -> None:
        self._library = library

    def execute(self, name: str, doc: dict, *, description: str = "") -> SaveAppResult:
        clean = APPS.names.require(name)
        APPS.require_description(description)
        problems = validate_app_doc(doc)
        if problems:
            raise AppInvalidError(f"app has {len(problems)} problem(s)", details=problems)
        stored = normalize_app_doc(doc)
        # The snapshot obeys the library's own rules (format stamp, memory block checked by value): one definition of a storable graph.
        stored["graph"] = normalize_graph_payload(stored["graph"])
        saved, created = self._library.save(clean, stored, graph_hash=graph_hash(stored["graph"]), description=description)
        return SaveAppResult(app=to_saved_app_dto(saved), created=created)


class SaveAppValues:
    """Keep what a person typed into an app's page, so that opening the page again shows it. Using an app is not publishing it: no version, no new document."""

    def __init__(self, library: AppLibrary) -> None:
        self._library = library

    def execute(self, name: str, values: dict) -> None:
        clean = APPS.names.require(name)
        unknown = [key for key in values if key not in ("nodes", "memory")]
        if unknown or any(not isinstance(values.get(key, {}), dict) for key in ("nodes", "memory")):
            raise InvalidQueryError("values must be {\"nodes\": {...}, \"memory\": {...}}")
        if len(json.dumps(values)) > MAX_APP_VALUES:
            raise InvalidQueryError(f"values must be at most {MAX_APP_VALUES} bytes")
        if not self._library.put_values(clean, values):
            raise APPS.missing(clean)


class SaveAppGraph:
    """Replace the graph an app owns: the graph editor's Save in app mode.

    The graph is the app's own (copied in when the app was made, never linked to the library), so the page, style and description stay
    as they are; what changes is what the page's cards can still reach, which the answer lists (``orphaned_cards``) so the editor can say
    so. A changed run (``graph_hash``) makes the next version, as for any other save.
    """

    def __init__(self, library: AppLibrary, resolve: ResolveBoard) -> None:
        self._library = library
        self._resolve = resolve

    def execute(self, name: str, graph: dict) -> SaveAppGraphResult:
        saved = APPS.find(self._library, name)
        new = normalize_graph_payload(graph)
        doc = {**saved.doc, "graph": new}
        stored, _ = self._library.save(saved.name, doc, graph_hash=graph_hash(new), description=saved.description)
        resolution = self._resolve.execute(doc, graph=new)
        return SaveAppGraphResult(
            app=to_saved_app_dto(stored),
            orphaned_cards=tuple(b["id"] for b in resolution.blocks if b["status"] not in (STATUS_OK, STATUS_WIRED)),
        )
