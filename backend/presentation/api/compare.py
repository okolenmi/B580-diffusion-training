"""The Compare page's API: picture folders, their pictures side by side, and the votes of blind comparisons."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import FileResponse

from ...application.services import ApplicationServices
from ..deps import get_services
from ..schemas import VoteIn

router = APIRouter(prefix="/api/v1/compare", tags=["compare"])


@router.get("/folders")
def list_folders(root: str, services: ApplicationServices = Depends(get_services)) -> dict:
    """Picture folders under ``root``, which is relative to the project unless absolute."""
    return {"folders": services.compare.folders.execute(root)}


@router.get("/pictures")
def compare_pictures(root: str, folder: list[str] = Query(...), step: int | None = None,
                     services: ApplicationServices = Depends(get_services)) -> dict:
    """One column for each ``folder``, one row for each prompt, seed and strength. ``step`` picks a training step; without it each folder's latest."""
    return services.compare.pictures.execute(root, folder, step)


@router.get("/picture", responses={404: {"description": "artifact_not_found"}})
def get_picture(root: str, folder: str, file: str, services: ApplicationServices = Depends(get_services)) -> FileResponse:
    return FileResponse(services.compare.picture.execute(root, folder, file), media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.post("/votes", status_code=204)
def cast_vote(body: VoteIn, services: ApplicationServices = Depends(get_services)) -> Response:
    services.compare.vote.execute(body.pair, body.better)
    return Response(status_code=204)
