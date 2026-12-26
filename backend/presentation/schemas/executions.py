"""Graph executions: summaries, results, commands, streams."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from ...domain.value_objects import GraphStatus
from .base import WireModel


class NodeResultOut(WireModel):
    node_id: str
    ok: bool
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0.0


class ExecutionSummaryOut(WireModel):
    execution_id: int
    status: GraphStatus
    error: str | None = None
    name: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    #: ``{app, version, values}`` when an app started the run, None for the editor's Run.
    origin: dict[str, Any] | None = None


class ExecutionOut(ExecutionSummaryOut):
    results: list[NodeResultOut]
    graph: dict[str, Any]
    memory: dict[str, Any] | None = None


class ActionIn(BaseModel):
    """Which node's action to trigger. Nothing else travels: the node's declaration builds the event."""

    node: str = Field(min_length=1, max_length=64)
    action: str = Field(min_length=1, max_length=64)


class ActionQueuedOut(WireModel):
    command_id: str
    node: str
    action: str
    #: Always "queued": whether the node handled it arrives on the node's stream as ``{"kind": "action", "id", "status"}`` frames.
    status: str = "queued"


class ExecutionRenameIn(BaseModel):
    name: str | None = Field(default=None, max_length=200)


class ExecutionListOut(WireModel):
    executions: list[ExecutionSummaryOut]
    count: int


class ExecutionStreamsOut(BaseModel):
    streams: list[str]


class ExecutionFramesOut(BaseModel):
    stream: str
    frames: list[dict[str, Any]]


class DeleteExecutionsOut(WireModel):
    deleted: int


__all__ = ["NodeResultOut", "ExecutionSummaryOut", "ExecutionOut", "ActionIn", "ActionQueuedOut", "ExecutionRenameIn", "ExecutionListOut", "ExecutionStreamsOut", "ExecutionFramesOut", "DeleteExecutionsOut"]
