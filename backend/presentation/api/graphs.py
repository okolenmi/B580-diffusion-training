"""Node-graph endpoints -- catalog, validation, executions, library (M4).

Resource-oriented contract over ``services.graphs``
(archive/old-documentation/design/backend/05-graph-runtime.md section 6):

* ``POST /api/v1/graphs/nodes/{class_name}/diagnostics`` -- live per-input
  hints (the palette and shapes are ``/api/v1/catalog``);
* ``POST /validate`` -- complete issue list, always 200 (``ok=false``
  = the run endpoint would reject);
* ``POST /run`` -- 201 + summary; 422 ``graph_invalid`` carrying *all*
  issues, 409 ``graph_execution_active`` while another runs (single
  B580, deliberate);
* ``GET/DELETE /executions`` -- newest-first history / wipe; ``GET
  /executions/{id}``; ``POST /executions/{id}/stop`` (409 while
  terminal, 404 unknown);
* ``GET/PUT/DELETE /library[/{name}]`` -- saved graphs (PUT: 201 first
  save, 200 replace; names are trimmed, 1..120 chars).

Every error leaves as the one envelope; see ``presentation/errors.py``.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import PlainTextResponse

from ...application.limits import DEFAULT_EXECUTION_PAGE_SIZE
from ...application.services import ApplicationServices
from ..deps import get_services
from ..schemas import (
    ActionIn,
    ActionQueuedOut,
    DeleteExecutionsOut,
    DeleteGraphOut,
    MemoryPreviewOut,
    DiagnosticsIn,
    DiagnosticsOut,
    ExecutionFramesOut,
    ExecutionListOut,
    ExecutionRenameIn,
    ExecutionStreamsOut,
    ExecutionOut,
    GraphRunIn,
    ExecutionSummaryOut,
    LibraryGraphIn,
    SavedGraphListOut,
    SavedGraphOut,
    ValidateOut,
    execution_list_out,
    execution_out,
    execution_summary_out,
    graph_issue_out,
    saved_graph_list_out,
    saved_graph_out,
)

router = APIRouter(prefix="/api/v1/graphs", tags=["graphs"])

_ERROR_404 = {"description": "execution or saved graph not found"}
_ERROR_409 = {"description": "no room on the device (mode parallel) / the execution is already terminal"}
_ERROR_422 = {"description": "graph_invalid: every issue, or invalid limit/name"}


@router.post(
    "/nodes/{class_name}/diagnostics",
    response_model=DiagnosticsOut,
    responses={400: {"description": "the node's diagnostics() rejected these params"},
               404: {"description": "unknown node class"}},
)
def node_diagnostics(
    class_name: str,
    body: DiagnosticsIn,
    services: ApplicationServices = Depends(get_services),
):
    """Per-input hint lines for one node under mid-edit params."""
    return DiagnosticsOut(
        messages=services.graphs.diagnostics.execute(class_name, dict(body.params))
    )


@router.post("/memory-preview", response_model=MemoryPreviewOut)
def preview_graph_memory(
    body: GraphRunIn, services: ApplicationServices = Depends(get_services)
):
    """The learned peak for this graph's fingerprint and whether it fits.

    A dry run of the same arithmetic admission performs, so the panel's
    "will it fit" cannot promise something the run endpoint would then
    refuse. Always 200: a preview reports, it never rejects.
    """
    result = services.graphs.preview_memory.execute(body.to_definition())
    return MemoryPreviewOut(**asdict(result))


@router.post("/validate", response_model=ValidateOut)
def validate_graph(
    body: GraphRunIn, services: ApplicationServices = Depends(get_services)
):
    """Complete issue list (errors block a run; warnings never do)."""
    result = services.graphs.validate.execute(body.to_definition())
    return ValidateOut(
        ok=result.ok, issues=[graph_issue_out(issue) for issue in result.issues]
    )


@router.post(
    "/run",
    response_model=ExecutionSummaryOut,
    status_code=201,
    responses={409: _ERROR_409, 422: _ERROR_422},
)
def run_graph(
    body: GraphRunIn, services: ApplicationServices = Depends(get_services)
):
    """Validate (422 with all issues if bad), then admit against device memory and start the execution (201, status
    ``queued``), or, when there is no room and ``mode`` allows waiting, store it as ``planned`` (201); ``parallel``
    refuses instead (409 ``memory_unavailable``). ``memory_overrides`` are this run's overrides of the graph's memory
    settings; the effective values land on the execution row."""
    return execution_summary_out(
        services.graphs.start_execution.execute(
            body.to_definition(),
            memory_overrides=(
                body.memory_overrides.as_overrides()
                if body.memory_overrides else None
            ),
            mode=body.mode,
            name=body.name,
        )
    )


@router.get("/executions", response_model=ExecutionListOut)
def list_executions(
    limit: int = Query(DEFAULT_EXECUTION_PAGE_SIZE),
    app: str | None = Query(None, description="only runs an App started (its history card)"),
    services: ApplicationServices = Depends(get_services),
):
    """Newest-first page; ``limit`` must be 1..500 (else 422)."""
    return execution_list_out(services.graphs.list_executions.execute(limit=limit, app=app))


@router.delete("/executions", response_model=DeleteExecutionsOut)
def delete_executions(services: ApplicationServices = Depends(get_services)):
    """Wipe execution history (active rows lose their CAS and stop)."""
    return DeleteExecutionsOut(
        deleted=services.graphs.delete_executions.execute().deleted
    )


@router.patch(
    "/executions/{execution_id}",
    response_model=ExecutionSummaryOut,
    responses={404: _ERROR_404},
)
def rename_execution(
    execution_id: int,
    body: ExecutionRenameIn,
    services: ApplicationServices = Depends(get_services),
):
    """Name (or, with a blank name, unname) a run; allowed in any status."""
    return execution_summary_out(services.graphs.rename_execution.execute(execution_id, body.name))


@router.get(
    "/executions/{execution_id}",
    response_model=ExecutionOut,
    responses={404: _ERROR_404},
)
def get_execution(
    execution_id: int,
    services: ApplicationServices = Depends(get_services),
):
    """Full row: lifecycle, per-node results, submission snapshot."""
    return execution_out(services.graphs.get_execution.execute(execution_id))


@router.get(
    "/executions/{execution_id}/log",
    response_class=PlainTextResponse,
    responses={404: _ERROR_404},
)
def execution_log(
    execution_id: int,
    services: ApplicationServices = Depends(get_services),
):
    """The end of what the run's process printed (a traceback is there); only runs that failed or were stopped keep one."""
    return PlainTextResponse(services.graphs.execution_log.execute(execution_id))


@router.get(
    "/executions/{execution_id}/monitor",
    response_model=ExecutionStreamsOut,
    responses={404: _ERROR_404},
)
def execution_streams(
    execution_id: int,
    services: ApplicationServices = Depends(get_services),
):
    """Streams this run reported on (``node:<uid>`` for a node's displays); live runs and finished ones alike."""
    return ExecutionStreamsOut(streams=services.graphs.execution_metrics.streams(execution_id))


@router.get(
    "/executions/{execution_id}/monitor/{stream:path}",
    response_model=ExecutionFramesOut,
    responses={404: _ERROR_404},
)
def execution_frames(
    execution_id: int,
    stream: str,
    services: ApplicationServices = Depends(get_services),
):
    """The frames one stream of the run reported, in order, thinned to a few thousand; what the monitor boards replay."""
    return ExecutionFramesOut(stream=stream, frames=services.graphs.execution_metrics.frames(execution_id, stream))


@router.post(
    "/executions/{execution_id}/stop",
    response_model=ExecutionOut,
    responses={404: _ERROR_404, 409: _ERROR_409},
)
def stop_execution(
    execution_id: int,
    services: ApplicationServices = Depends(get_services),
):
    """Request cancel, then CAS to ``stopped`` (409 if it already
    reached a terminal state, whose status rides in the envelope)."""
    return execution_out(services.graphs.stop_execution.execute(execution_id))


@router.post(
    "/executions/{execution_id}/actions",
    response_model=ActionQueuedOut,
    status_code=202,
    responses={404: _ERROR_404, 409: {"description": "the run is not running / nothing in the graph can act on the action"}},
)
def send_action(
    execution_id: int,
    body: ActionIn,
    services: ApplicationServices = Depends(get_services),
):
    """Ask a node of a running execution to do something it declared (an ``ActionModule``), e.g. ``save_now`` on the trainer.
    202: queued in the run's command inbox; the node's own frames say whether it was delivered."""
    queued = services.graphs.send_action.execute(execution_id, body.node, body.action)
    return ActionQueuedOut(command_id=queued.command_id, node=queued.node, action=queued.action)


@router.get("/library", response_model=SavedGraphListOut)
def list_library(services: ApplicationServices = Depends(get_services)):
    """Saved graphs, most recently updated first."""
    return saved_graph_list_out(services.graphs.list_graphs.execute())


@router.put(
    "/library/{name}",
    response_model=SavedGraphOut,
    responses={422: {"description": "invalid_query: empty or >120-char name"}},
)
def save_library_graph(
    name: str,
    body: LibraryGraphIn,
    response: Response,
    services: ApplicationServices = Depends(get_services),
):
    """Upsert: 201 first save, 200 replace; payload stored verbatim
    (format stamped), no class validation until a run."""
    result = services.graphs.save_graph.execute(
        name, body.to_payload(), description=body.description
    )
    response.status_code = 201 if result.created else 200
    return saved_graph_out(result.graph)


@router.get(
    "/library/{name}", response_model=SavedGraphOut, responses={404: _ERROR_404}
)
def get_library_graph(
    name: str, services: ApplicationServices = Depends(get_services)
):
    return saved_graph_out(services.graphs.get_graph.execute(name))


@router.delete(
    "/library/{name}", response_model=DeleteGraphOut, responses={404: _ERROR_404}
)
def delete_library_graph(
    name: str, services: ApplicationServices = Depends(get_services)
):
    services.graphs.delete_graph.execute(name)
    return DeleteGraphOut(deleted=True)
