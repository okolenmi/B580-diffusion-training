"""Journal wire shapes (``GET/POST /api/v1/journal``)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from .base import WireModel


class JournalEntryOut(WireModel):
    seq: int
    at: float
    level: Literal["info", "success", "warn", "error"]
    source: str
    text: str


class JournalOut(WireModel):
    entries: list[JournalEntryOut]
    #: The number of the newest entry there is; equal to the page's cursor when nothing new came.
    last: int


class JournalLineIn(BaseModel):
    level: Literal["info", "success", "warn", "error"] = "info"
    text: str


__all__ = ["JournalEntryOut", "JournalOut", "JournalLineIn"]
