"""Saved captioner requests."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CaptionerIn(BaseModel):
    node: str  # a captioner node class of the catalog
    params: dict = Field(default_factory=dict)
    replaces: str = ""  # the name it had before, when this is an edit


class CaptionStepIn(BaseModel):
    captioner: str
    channel: str
    options: dict = Field(default_factory=dict)  # what this step writes: values of the captioner node's per-step ports


class CaptionRunIn(BaseModel):
    dataset: str
    steps: list[CaptionStepIn]
    set: str = "all"
    only: str = ""  # image ids: caption just these of the set
    overwrite: bool = False
    limit: int = Field(0, ge=0)


__all__ = ["CaptionRunIn", "CaptionStepIn", "CaptionerIn"]
