"""The saved captioners: list, save, delete, and compose the run that uses some of them.

A captioner node's port groups say when a value is chosen: some are saved with the captioner, some at every captioning.
"""

from __future__ import annotations

from ..errors import InvalidQueryError
from ..ports.captioners import CaptionerBook, CaptionGraphs
from ..ports.node_catalog import NodeCatalog

KIND = "Captioners"  # the catalog category of the captioner nodes
SAVED = ("model", "run")  # port groups a saved captioner keeps: which files, and how they load
PER_STEP = ("output", "more", "text")  # port groups chosen for each step of a captioning: what gets written


def _ports(catalog: NodeCatalog, node: str, groups: tuple[str, ...]) -> dict[str, dict]:
    kinds = {n["class_name"]: n for n in catalog.catalog()["nodes"] if n["category"] == KIND}
    if node not in kinds:
        raise InvalidQueryError(f"{node!r} is not a captioner; the kinds are: {', '.join(sorted(kinds))}")
    return {port["name"]: port for port in kinds[node]["inputs"] if port["group"] in groups}


class ListCaptioners:
    def __init__(self, book: CaptionerBook) -> None:
        self._book = book

    def execute(self) -> list[dict]:
        return self._book.entries()


class SaveCaptioner:
    def __init__(self, book: CaptionerBook, catalog: NodeCatalog) -> None:
        self._book, self._catalog = book, catalog

    def execute(self, name: str, node: str, params: dict, replaces: str = "") -> list[dict]:
        name = name.strip()
        if not name:
            raise InvalidQueryError("a captioner needs a name")
        ports = _ports(self._catalog, node, SAVED)
        stray = sorted(set(params) - set(ports))
        if stray:
            raise InvalidQueryError(f"{node} keeps no setting called: {', '.join(stray)}")
        missing = [key for key, port in ports.items() if port.get("required") and not str(params.get(key, "")).strip()]
        if missing:
            raise InvalidQueryError(f"give: {', '.join(missing)}")
        self._book.save({"name": name, "node": node, "params": params}, replaces=replaces)
        return self._book.entries()


class DeleteCaptioner:
    def __init__(self, book: CaptionerBook) -> None:
        self._book = book

    def execute(self, name: str) -> list[dict]:
        self._book.delete(name)
        return self._book.entries()


class BuildCaptionGraph:
    def __init__(self, book: CaptionerBook, graphs: CaptionGraphs, catalog: NodeCatalog) -> None:
        self._book, self._graphs, self._catalog = book, graphs, catalog

    def execute(self, run: dict, steps: list[dict]) -> dict:
        saved = {entry["name"]: entry for entry in self._book.entries()}
        unknown = sorted({step["captioner"] for step in steps} - set(saved))
        if unknown:
            raise InvalidQueryError(f"no saved captioner called: {', '.join(unknown)}")
        return self._graphs.build(run, [self._step(saved[step["captioner"]], step) for step in steps])

    def _step(self, entry: dict, step: dict) -> dict:
        options = step.get("options") or {}
        stray = sorted(set(options) - set(_ports(self._catalog, entry["node"], PER_STEP)))
        if stray:
            raise InvalidQueryError(f"{entry['name']} has no option called: {', '.join(stray)}")
        return {**entry, "params": {**entry["params"], **options}, "channel": step["channel"]}
