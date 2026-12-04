"""How pictures are drawn apart from what they show."""

from __future__ import annotations

from dataclasses import dataclass

from .recipe import Recipe


@dataclass(frozen=True)
class SamplingSpec:
    """The settings a node that draws shares with the others (steps, guidance, sampler, size, first seed), as a recipe with no prompt."""

    template: Recipe
