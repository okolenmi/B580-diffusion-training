"""Rendering a grid of images (prompt x seed x strength) with one model, and keeping what produced each image with it."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import torch
from torch import Tensor

from engine.generate.recipe import Image, Recipe
from engine.generate.sampling import NoiseTable
from engine.generate.scheme import EpsScheme
from storage.record import Record


@dataclass(frozen=True)
class Grid(Record):
    """Prompts, seeds and strengths to cross, with the sampling settings they share."""

    prompts: tuple[str, ...]
    seeds: tuple[int, ...] = (1, 2, 3, 4)
    strengths: tuple[float, ...] = (0.5, 1.0)
    negative: str = ""
    steps: int = 25
    cfg: float = 6.0
    sampler: str = "dpmpp_2m"
    scheduler: str = "normal"
    width: int = 1024
    height: int = 1024

    def recipes(self, strengths: Sequence[float] | None = None) -> list[Recipe]:
        shared = {k: getattr(self, k) for k in ("negative", "steps", "cfg", "sampler", "scheduler", "width", "height")}
        return [Recipe(prompt=p, seed=s, strength=x, **shared) for p in self.prompts for s in self.seeds for x in (strengths if strengths is not None else self.strengths)]


class Backend(Protocol):
    """What rendering needs from a model. ``stage`` lets a backend keep only what the current stage uses on the device."""

    def stage(self, name: str) -> None: ...

    def condition(self, prompt: str, size: tuple[int, int]) -> Any: ...

    def predict(self, x_in: Tensor, t: Tensor, conditioning: Any, strength: float) -> Tensor: ...

    def decode(self, latents: Tensor) -> Tensor: ...


class Renderer:
    """Samples every recipe's latent first and decodes afterwards, so the network and the decoder never share the device."""

    def __init__(self, backend: Backend, table: NoiseTable | None = None, device: str = "cpu"):
        self.backend, self.scheme, self.device = backend, EpsScheme(table), device

    def _latent(self, recipe: Recipe, conditionings: dict) -> Tensor:
        size = (recipe.height, recipe.width)
        positive, negative = conditionings[(recipe.prompt, size)], conditionings[(recipe.negative, size)]

        def network(x_in: Tensor, t: Tensor, is_positive: bool) -> Tensor:
            return self.backend.predict(x_in, t, positive if is_positive else negative, recipe.strength).float()

        with torch.no_grad():
            return self.scheme.sample((recipe,), lambda r: (1, 4, r.height // 8, r.width // 8), network, self.device)

    def render(self, recipes: Iterable[Recipe], meta: dict | None = None, on_image=None) -> list[Image]:
        recipes = list(recipes)
        self.backend.stage("encode")
        conditionings = {}
        for recipe in recipes:
            for prompt in (recipe.prompt, recipe.negative):
                key = (prompt, (recipe.height, recipe.width))
                if key not in conditionings:
                    conditionings[key] = self.backend.condition(prompt, key[1])
        self.backend.stage("sample")
        latents = [self._latent(recipe, conditionings) for recipe in recipes]
        self.backend.stage("decode")
        images = []
        for recipe, latent in zip(recipes, latents, strict=True):
            image = Image(recipe, self.backend.decode(latent)[0], {"recipe": asdict(recipe), **(meta or {})})
            images.append(image)
            if on_image is not None:
                on_image(image)
        return images
