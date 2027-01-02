"""Saved captioner endpoints.

* ``GET /api/v1/captioners`` -- ``{captioners: [{name, node, params}]}``;
* ``PUT /api/v1/captioners/{name}`` -- save one (``replaces`` renames); ``DELETE`` forgets it;
* ``POST /api/v1/captioners/graph`` -- the graph document that captions a dataset with some of them; the caller runs it like any graph.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...application.services import ApplicationServices
from ..deps import get_services
from ..schemas import CaptionerIn, CaptionRunIn

router = APIRouter(prefix="/api/v1/captioners", tags=["captioners"])


@router.get("")
def list_captioners(services: ApplicationServices = Depends(get_services)) -> dict:
    return {"captioners": services.captioners.list.execute()}


@router.post("/graph", responses={422: {"description": "unknown captioner, or a refused value"}})
def build_caption_graph(body: CaptionRunIn, services: ApplicationServices = Depends(get_services)) -> dict:
    run = body.model_dump(exclude={"steps"})
    return services.captioners.graph.execute(run, [step.model_dump() for step in body.steps])


@router.put("/{name}", responses={422: {"description": "not a captioner, a stray or missing setting, or a taken name"}})
def save_captioner(name: str, body: CaptionerIn, services: ApplicationServices = Depends(get_services)) -> dict:
    return {"captioners": services.captioners.save.execute(name, body.node, body.params, body.replaces)}


@router.delete("/{name}", responses={422: {"description": "unknown captioner"}})
def delete_captioner(name: str, services: ApplicationServices = Depends(get_services)) -> dict:
    return {"captioners": services.captioners.delete.execute(name)}
