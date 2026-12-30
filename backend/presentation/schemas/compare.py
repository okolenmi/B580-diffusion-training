"""Requests of the Compare page; its answers are the use cases' own documents."""

from __future__ import annotations

from pydantic import BaseModel


class VoteIn(BaseModel):
    pair: tuple[str, str]
    better: str | None = None  # one of the pair, "" for neither, null to take the vote back

__all__ = ["VoteIn"]
