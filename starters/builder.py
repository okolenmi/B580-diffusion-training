"""A graph document written as named nodes and wires; uids are derived from the node order."""

from __future__ import annotations

from dataclasses import dataclass, field

from graph import AddonSpec, Edge, GraphDoc, NodeSpec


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

    def uid(self, name: str) -> str:
        return "n_" + "abcdefghijklmnopqrstuvwxyz"[[n for n, _, _ in self.nodes].index(name)] * 6

    def doc(self, settings: dict) -> GraphDoc:
        edge = lambda w: Edge(self.uid(w[0]), w[1], self.uid(w[2]), w[3])  # noqa: E731
        on = lambda host: tuple(AddonSpec(i, kind, True, params) for h, i, kind, params in self.addons if h == host)  # noqa: E731
        specs = tuple(NodeSpec(self.uid(n), cls, params, title=n, addons=on(n)) for n, cls, params in self.nodes)
        return GraphDoc(specs, tuple(map(edge, self.wires)), tuple(map(edge, self.events)), settings, addons=on("graph"))
