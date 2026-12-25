"""A graph document written as named nodes and wires; uids are derived from the node order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields

from graph import AddonSpec, Edge, GraphDoc, NodeSpec


@dataclass(frozen=True)
class Starter:
    """One ready-made graph: the choices it takes (a dataclass of them, with their defaults) and how the graph is built from them.

    Called with keyword arguments: the fields of ``options`` become an instance of it, the others (files, ``settings``, ``overrides``, ``source``)
    go to ``build_graph`` beside it."""

    options: type
    build_graph: Callable[..., GraphDoc]

    def __call__(self, **arguments) -> GraphDoc:
        chosen = {f.name for f in fields(self.options)} & arguments.keys()
        options = self.options(**{name: arguments.pop(name) for name in chosen})
        return self.build_graph(options, **arguments)


@dataclass
class Builder:
    nodes: list[tuple[str, str, dict]] = field(default_factory=list)
    wires: list[tuple[str, str, str, str]] = field(default_factory=list)
    events: list[tuple[str, str, str, str]] = field(default_factory=list)
    addons: list[tuple[str, str, str, dict]] = field(default_factory=list)  # (host label or "graph", id, kind, params)

    def add(self, label: str, class_name: str, **params) -> None:
        self.nodes.append((label, class_name, params))

    def addon(self, host: str, addon_id: str, kind: str, **params) -> None:
        self.addons.append((host, addon_id, kind, params))

    def override(self, overrides: dict[str, dict] | None) -> None:
        """Extra parameters by node or addon name, over the ones the starter set."""
        nodes = {name: params for name, _, params in self.nodes}
        addons = {name: params for _, name, _, params in self.addons}
        for name, extra in (overrides or {}).items():
            if name not in nodes and name not in addons:
                raise ValueError(f"no node or addon called {name!r} in this graph (nodes: {', '.join(nodes)}; addons: {', '.join(addons)}); "
                                 f"settings such as memory.vram_max_mb are not node parameters")
            nodes.get(name, addons.get(name)).update(extra)

    def uid(self, name: str) -> str:
        return "n_" + "abcdefghijklmnopqrstuvwxyz"[[n for n, _, _ in self.nodes].index(name)] * 6

    def doc(self, settings: dict) -> GraphDoc:
        edge = lambda w: Edge(self.uid(w[0]), w[1], self.uid(w[2]), w[3])  # noqa: E731
        on = lambda host: tuple(AddonSpec(i, kind, True, params) for h, i, kind, params in self.addons if h == host)  # noqa: E731
        specs = tuple(NodeSpec(self.uid(n), cls, params, title=n, addons=on(n)) for n, cls, params in self.nodes)
        return GraphDoc(specs, tuple(map(edge, self.wires)), tuple(map(edge, self.events)), settings, addons=on("graph"))
