"""Named sets of starter options that were tested together; a recipe fills the options a caller did not give."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    name: str
    doc: str
    options: Mapping[str, object]


BEST_SO_FAR = Recipe(
    "best-so-far",
    "Three timesteps per image (nine at the start, falling over 120 batches) with each region's gradient scaled to one length, a 50-step warmup, "
    "a gradient-aligned start from 4 batches and LoRA+ 4: the combination that looked best by eye (docs/experiment-results.md). "
    "Rate, steps and resolution stay yours.",
    {"regions": 3, "regions_from": 9, "regions_span": 120, "warmup": 50, "aligned_init": 4, "lora_plus": 4.0},
)

RECIPES: dict[str, Recipe] = {recipe.name: recipe for recipe in (BEST_SO_FAR,)}


def recipe_options(name: str) -> dict[str, object]:
    """The options of the recipe ``name`` (empty for no recipe)."""
    if not name:
        return {}
    if name not in RECIPES:
        raise ValueError(f"no recipe called {name!r}; choose from {', '.join(RECIPES)}")
    return dict(RECIPES[name].options)
