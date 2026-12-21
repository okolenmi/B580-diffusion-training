"""The Datasets page's API: image libraries (images, captions, sets, caches) and folder imports."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, Field

from ...application.services import ApplicationServices
from ..deps import get_services

router = APIRouter(prefix="/api/v1/datasets", tags=["datasets"])


class CreateIn(BaseModel):
    name: str


class CaptionEditIn(BaseModel):
    """Change one caption channel. ``ids`` null means everything the set and query select."""

    ids: list[str] | None = None
    set: str = "all"
    query: str = ""
    channel: str = "text"
    mode: str = Field(description="set | prepend | append | replace | clear")
    text: str = ""
    find: str = ""


class RangeIn(BaseModel):
    """A noise range for images, as the clean fraction: 0 is pure noise, 1 a clean image. ``low`` null (or the whole scale) takes it away."""

    ids: list[str]
    low: float | None = Field(None, ge=0.0, le=1.0)
    high: float | None = Field(None, ge=0.0, le=1.0)


class IdsIn(BaseModel):
    ids: list[str]
    set: str | None = None


class SetIn(BaseModel):
    name: str
    ids: list[str]


class RepairIn(BaseModel):
    """Mend problems ``/health`` reported. ``keys`` null means every problem that offers the action; ``folder`` is where "relink" looks for moved files."""

    action: Literal["relink", "adopt", "remove", "clean"]
    keys: list[str] | None = None
    folder: str = ""
    deep: bool = False


class ExportIn(BaseModel):
    folder: str
    name: str = "dataset"
    set: str = "all"
    channel: str = "text"
    repeats: int = 1
    resolution: int = 1024
    link: bool = False


class ImportIn(BaseModel):
    folder: str
    recursive: bool = True
    set: str = "all"


@router.get("")
def list_datasets(services: ApplicationServices = Depends(get_services)) -> dict:
    return {"datasets": services.libraries.list.execute()}


@router.post("", status_code=201)
def create_dataset(body: CreateIn, services: ApplicationServices = Depends(get_services)) -> dict:
    return services.libraries.create.execute(body.name)


@router.delete("/{name}", status_code=204)
def delete_dataset(name: str, services: ApplicationServices = Depends(get_services)) -> Response:
    services.libraries.delete.execute(name)
    return Response(status_code=204)


@router.get("/{name}/images")
def list_images(name: str, set: str = "all", q: str = "", missing: str = "", offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=300),
                services: ApplicationServices = Depends(get_services)) -> dict:
    """One page of a set. ``missing`` is a caption channel (text, tags, desc): only images without a caption there."""
    return services.libraries.images.execute(name, set_name=set, query=q, missing=missing, offset=offset, limit=limit)


@router.get("/{name}/image-shapes")
def list_image_shapes(name: str, set: str = "all", q: str = "", missing: str = "", services: ApplicationServices = Depends(get_services)) -> dict:
    """Every image the filters select, as ``ids`` and ``ratios`` (width / height): a whole set can be laid out, and "select all" can
    reach every id, before any picture is loaded."""
    return services.libraries.image_shapes.execute(name, set_name=set, query=q, missing=missing)


class LookUpIn(BaseModel):
    ids: list[str] = Field(max_length=300)


@router.post("/{name}/images/lookup")
def look_up_images(name: str, body: LookUpIn, services: ApplicationServices = Depends(get_services)) -> dict:
    """The images of ``/images`` for the ids asked, in that order (ids that no longer exist are left out)."""
    return {"items": services.libraries.image_lookup.execute(name, body.ids)}


@router.get("/{name}/report")
def library_report(name: str, channel: str = "text", services: ApplicationServices = Depends(get_services)) -> dict:
    """What is worth checking before a run: sizes, empty and repeated captions, the most used tags."""
    return services.libraries.report.execute(name, channel)


@router.get("/{name}/health")
def check_dataset(name: str, deep: bool = False, services: ApplicationServices = Depends(get_services)) -> dict:
    """Broken references and leftovers: picture files, thumbnails, latent caches, hex folders. ``deep`` reads every picture file."""
    return {"problems": services.libraries.check.execute(name, deep=deep)}


@router.post("/{name}/health/repair")
def repair_dataset(name: str, body: RepairIn, services: ApplicationServices = Depends(get_services)) -> dict:
    return services.libraries.repair.execute(name, body.action, keys=body.keys, folder=body.folder, deep=body.deep)


@router.get("/{name}/images/{image_id}/file", response_class=Response)
def read_image(name: str, image_id: str, thumb: int | None = Query(None, ge=16, le=1024),
               services: ApplicationServices = Depends(get_services)) -> Response:
    content, media_type = services.libraries.read_image.execute(name, image_id, thumb)
    return Response(content=content, media_type=media_type, headers={
        "Cache-Control": "private, max-age=300", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; sandbox"})


@router.post("/{name}/captions")
def edit_captions(name: str, body: CaptionEditIn, services: ApplicationServices = Depends(get_services)) -> dict:
    changed = services.libraries.edit_captions.execute(
        name, ids=body.ids, set_name=body.set, query=body.query, channel=body.channel, mode=body.mode, text=body.text, find=body.find)
    return {"changed": changed}


@router.post("/{name}/export/kohya")
def export_kohya(name: str, body: ExportIn, services: ApplicationServices = Depends(get_services)) -> dict:
    """Write one set as a kohya sd-scripts dataset (images, ``.txt`` captions of one channel, ``dataset.toml``)."""
    return services.libraries.export_kohya.execute(
        name, set_name=body.set, channel=body.channel, folder=body.folder, dataset_name=body.name, repeats=body.repeats, resolution=body.resolution, link=body.link)


@router.post("/{name}/ranges")
def set_ranges(name: str, body: RangeIn, services: ApplicationServices = Depends(get_services)) -> dict:
    return {"changed": services.libraries.set_ranges.execute(name, body.ids, body.low, body.high)}


@router.post("/{name}/images/remove")
def remove_images(name: str, body: IdsIn, services: ApplicationServices = Depends(get_services)) -> dict:
    """Out of one set (``set``), or out of the library when ``set`` is null; the files stay on disk."""
    return {"removed": services.libraries.remove_images.execute(name, body.ids, body.set)}


@router.post("/{name}/sets")
def add_to_set(name: str, body: SetIn, services: ApplicationServices = Depends(get_services)) -> dict:
    return {"name": body.name, "members": services.libraries.add_to_set.execute(name, body.name, body.ids)}


@router.delete("/{name}/sets/{set_name}", status_code=204)
def delete_set(name: str, set_name: str, services: ApplicationServices = Depends(get_services)) -> Response:
    services.libraries.delete_set.execute(name, set_name)
    return Response(status_code=204)


@router.delete("/{name}/caches/{vae}", status_code=204)
def delete_cache(name: str, vae: str, services: ApplicationServices = Depends(get_services)) -> Response:
    services.libraries.delete_cache.execute(name, vae)
    return Response(status_code=204)


@router.post("/{name}/imports", status_code=202)
def start_import(name: str, body: ImportIn, services: ApplicationServices = Depends(get_services)) -> dict:
    return services.libraries.start_import.execute(name, body.folder, recursive=body.recursive, set_name=body.set)


@router.get("/{name}/imports")
def list_imports(name: str, services: ApplicationServices = Depends(get_services)) -> dict:
    return {"imports": services.libraries.imports.execute(name)}
