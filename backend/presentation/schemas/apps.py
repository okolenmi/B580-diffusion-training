"""Apps: documents, their graph, runs, modules and resolution."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...domain.graph import GraphDefinition
from .base import WireModel
from .memory import MemoryOverridesIn


class AppIn(BaseModel):
    """``PUT /apps/{name}``: the app document plus a description.

    ``doc`` is deliberately an open object here: its shape is checked by ``domain/app.validate_app_doc`` (which reports *every* problem
    with a path), not by a pydantic model that would stop at the first and could not carry the keys a newer frontend adds.
    """

    description: str = ""
    doc: dict[str, Any]


class SavedAppSummaryOut(WireModel):
    name: str
    description: str = ""
    version: int
    card_count: int
    node_count: int
    created_at: datetime
    updated_at: datetime


class SavedAppOut(SavedAppSummaryOut):
    graph_hash: str
    doc: dict[str, Any]
    #: What was set on the page since the last save, in the shape a run takes; the page puts it over the document's values.
    values: dict[str, Any] = Field(default_factory=dict)


class SavedAppListOut(WireModel):
    apps: list[SavedAppSummaryOut]
    count: int


class AppValuesIn(BaseModel):
    """``PUT /apps/{name}/values``: the page's current values, in the shape of a run's ``values``."""

    values: dict[str, Any]


class AppGraphIn(BaseModel):
    """``PUT /apps/{name}/graph``: the graph the app owns from now on (the editor's document, layout included)."""

    graph: dict[str, Any]


class AppGraphOut(WireModel):
    """The saved app, and the cards whose target the new graph no longer has."""

    app: SavedAppOut
    orphaned_cards: list[str]


class AppRunIn(BaseModel):
    """``POST /apps/{name}/run``.

    ``values`` is ``{"nodes": {node_id: {port: value}}, "memory": {key: value}}`` and may only name fields the app exposes."""

    values: dict[str, Any] = Field(default_factory=dict)
    memory_overrides: MemoryOverridesIn | None = None
    #: As for ``POST /graphs/run``: ``queue`` waits behind whatever lives or waits (the page's "Add to queue").
    mode: Literal["auto", "parallel", "queue"] = "auto"


class ModulesIn(BaseModel):
    """``POST /boards/modules``: a graph document (the editor's payload shape)."""

    graph: dict[str, Any]

    def to_definition(self) -> GraphDefinition:
        return GraphDefinition.from_dict(self.graph)


class GraphModulesOut(WireModel):
    """Everything a page could bind to. The per-node and per-module dicts
    are open on purpose -- they mirror ``nodes/ui.py`` descriptors, which
    grow without a schema release."""

    nodes: list[dict[str, Any]]
    graph_fields: list[dict[str, Any]]
    graph_displays: list[dict[str, Any]]


class ResolveIn(BaseModel):
    """``POST /boards/resolve``: a draft board (a view, or an app's document), optionally with the graph to resolve it against."""

    doc: dict[str, Any]
    graph: dict[str, Any] | None = None


class BlockStatusOut(WireModel):
    id: str
    status: str
    detail: str = ""


class ResolveOut(WireModel):
    modules: GraphModulesOut
    blocks: list[BlockStatusOut]
    issues: list[dict[str, Any]]


__all__ = ["AppIn", "SavedAppOut", "SavedAppSummaryOut", "SavedAppListOut", "AppGraphIn", "AppGraphOut", "AppRunIn", "AppValuesIn", "ModulesIn", "GraphModulesOut", "ResolveIn", "BlockStatusOut", "ResolveOut"]
