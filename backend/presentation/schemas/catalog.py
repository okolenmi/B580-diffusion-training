"""Node catalog requests; the answers are the contract's documents, passed through as they are."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResolveNodeIn(BaseModel):
    params: dict = Field(default_factory=dict)
    settings: dict = Field(default_factory=dict)
    wired: dict = Field(default_factory=dict)  # input name -> output-port names of the wires feeding it


class StarterIn(BaseModel):
    options: dict = Field(default_factory=dict)


__all__ = ["ResolveNodeIn", "StarterIn"]
