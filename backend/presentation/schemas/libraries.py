"""Requests of the Datasets page (image libraries); its answers are the use cases' own documents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ...application.ports.image_libraries import ImageScope


class CreateIn(BaseModel):
    name: str


class ScopeIn(BaseModel):
    """Which images of a library a request works on: ``ids``, or when null everything the set, search and missing-caption filter select."""

    ids: list[str] | None = None
    set: str = "all"
    query: str = ""
    missing: str = ""

    def scope(self) -> ImageScope:
        return ImageScope(None if self.ids is None else tuple(self.ids), self.set, self.query, self.missing)


class CaptionEditIn(ScopeIn):
    """Change one caption channel of the images in the scope."""

    channel: str = "text"
    mode: str = Field(description="set | prepend | append | replace | clear")
    text: str = ""
    find: str = ""


class ChannelIn(BaseModel):
    """Change the list of a dataset's caption channels."""

    action: str = Field(description="add | rename | delete")
    channel: str
    to: str = ""  # the new name, for rename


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


class ExportIn(ScopeIn):
    folder: str
    name: str = "dataset"
    channel: str = "text"
    repeats: int = 1
    resolution: int = 1024
    link: bool = False


class ImportIn(BaseModel):
    folder: str
    recursive: bool = True
    set: str = "all"


class LookUpIn(BaseModel):
    ids: list[str] = Field(max_length=300)


__all__ = ["CreateIn", "ScopeIn", "CaptionEditIn", "ChannelIn", "RangeIn", "IdsIn", "SetIn", "RepairIn", "ExportIn", "ImportIn", "LookUpIn"]
