"""DTOs -- the data shapes use cases accept and return.

Use cases never hand domain entities to presentation: entities carry behaviour and an event buffer that must not leak across the
boundary. The mapping functions here are the single conversion point. Frozen port rows (saved graphs, saved apps) carry neither and go out
as they are.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ..domain.entities.graph_execution import GraphExecution
from ..domain.graph import NodeResult
from ..domain.value_objects import GraphStatus
from .ports.graph_runtime import GraphIssue
from .ports.graph_library import SavedGraph
from .ports.app_library import SavedApp

# --------------------------------------------------------------------------
# Use-case inputs / outputs

@dataclass(frozen=True, slots=True)
class ReconcileResult:
    """Outcome of a startup sweep of unfinished rows.

    Used by the graph-execution reconciler; ``adopted`` exists because ``adopted`` exists on a type a reconciler that adopts nothing can
    still produce: a graph run lives in its own session and can outlive
    the server that started it, so that sweep has a second outcome
    besides "row moved out of an unfinished state" and counting them
    together would hide how much work was thrown away.

    ``cleaned`` is the count that failed; ``adopted`` is the count that
    was re-attached to and is still running.

    ``still_running`` is the count that was left alone *because* something
    of it is alive and cannot be adopted -- a child whose event file is
    gone, or two children claiming one id. It is neither of the other two:
    the row did not leave an unfinished state (``cleaned``) and nobody is
    watching the process (``adopted``). Counting it as either would report
    discarded work or supervised work, and both would be false, which is
    why it is reported rather than folded in. It is 0 for a reconciler
    whose runs are threads, which cannot outlive the server.
    """

    cleaned: int
    adopted: int = 0
    still_running: int = 0


# --------------------------------------------------------------------------
# Graphs (M4)
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class GraphExecutionSummaryDTO:
    """List-page projection: identity and lifecycle, no results, no graph snapshot."""

    execution_id: int
    status: GraphStatus
    error: str | None
    name: str | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    #: What started the run when it was not the editor's Run: ``{app, version, values}``.
    origin: dict | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class GraphExecutionDTO(GraphExecutionSummaryDTO):
    """One whole run: also the per-node results and the graph snapshot of what actually ran."""

    results: tuple[NodeResult, ...]
    graph: dict  # {"format": 1, "nodes": [...], "edges": [...]}
    #: What admission decided for this run (effective settings, demand and where it came from) and what it holds in
    #: the ledger; None for a row that predates the columns.
    memory: dict | None = None


def _summary_fields(execution: GraphExecution) -> dict:
    if execution.id is None:
        raise ValueError("cannot project an unpersisted execution (no id yet)")
    return {
        "execution_id": execution.id,
        "status": execution.status,
        "error": execution.error,
        "name": execution.name,
        "created_at": execution.created_at,
        "updated_at": execution.updated_at,
        "started_at": execution.started_at,
        "finished_at": execution.finished_at,
        "origin": execution.origin,
    }


def to_execution_summary_dto(execution: GraphExecution) -> GraphExecutionSummaryDTO:
    return GraphExecutionSummaryDTO(**_summary_fields(execution))


def to_execution_dto(execution: GraphExecution) -> GraphExecutionDTO:
    """Map a domain entity to its full read-side projection."""
    return GraphExecutionDTO(
        **_summary_fields(execution),
        results=execution.results,
        graph=execution.graph.as_dict(),
        memory=None if execution.memory is None else {**execution.memory.as_dict(), "reserved_mb": execution.reserved_mb},
    )


@dataclass(frozen=True, slots=True)
class ExecutionListResult:
    executions: tuple[GraphExecutionSummaryDTO, ...]
    count: int


@dataclass(frozen=True, slots=True)
class GraphMemoryPreview:
    """What admission would decide for a graph that has not started.

    Every optional field is an explicit unknown rather than a zero
    (task rule 2): a null ``peak_mb`` means this configuration has never
    been measured, which is a different fact from "it needs nothing",
    and a null ``device_demand_mb`` means there was no ledger to measure
    free space against.
    """

    fingerprint_key: str | None
    #: The remembered high-water mark for this fingerprint, allocator MB.
    peak_mb: float | None
    #: Allocator MB the run would need, and where that number came from
    #: ("stated" / "observed" / "unknown").
    demand_mb: float | None
    demand_source: str
    exploratory: bool
    #: Allocator demand plus the per-process overhead -- the quantity the
    #: ledger actually compares against free space. None with no ledger.
    device_demand_mb: float | None
    #: "fits" / "does_not_fit" / "unknown" / "exploratory".
    verdict: str
    #: Why the verdict is what it is, or None when it fits.
    reason: str | None
    capacity_mb: float | None
    free_mb: float | None
    held_mb: float | None
    foreign_reserve_mb: float | None
    #: Who holds the card, straight from the ledger snapshot the UI
    #: already reads for /health.
    holders: dict[str, dict]


@dataclass(frozen=True, slots=True)
class GraphValidationResult:
    """``ok`` is "no error-severity issue"; warnings never block."""

    ok: bool
    issues: tuple[GraphIssue, ...]


@dataclass(frozen=True, slots=True)
class DeleteGraphExecutionsResult:
    deleted: int


@dataclass(frozen=True, slots=True)
class SaveGraphResult:
    graph: SavedGraph
    created: bool  # True on first save (201), False on replace (200)


# --------------------------------------------------------------------------
# Apps (published pages over a frozen graph)

@dataclass(frozen=True, slots=True)
class SaveAppResult:
    app: SavedApp
    created: bool  # True on first save (201), False on replace (200)


@dataclass(frozen=True, slots=True)
class SaveAppGraphResult:
    app: SavedApp
    orphaned_cards: tuple[str, ...]  # cards whose target the new graph no longer has (they stay, shown as orphans)
