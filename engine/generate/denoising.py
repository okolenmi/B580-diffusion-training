"""The denoising loop for recipes that share a size and a sampler: an encoded prompt in, latents out."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..handles import PromptEncoding
from .recipe import Recipe
from .scheme import scheme_for


class Denoising:
    """What the Sampler node and Training Samples both run. ``should_stop`` is polled before every prediction and raises ``InterruptedError``."""

    def __init__(self, family: Any, device: str, should_stop: Callable[[], bool] = lambda: False):
        self.scheme, self.spec = scheme_for(family), family.latent_spec
        self.device, self.should_stop = device, should_stop

    def check(self, recipe: Recipe) -> None:
        """Raises ``ValueError`` saying what the model's sampling scheme refuses in this recipe."""
        self.scheme.check(recipe)

    def latents(self, denoiser: Any, encoding: PromptEncoding, recipes: tuple[Recipe, ...],
                on_step: Callable[[int, int], None] | None = None, peek: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
        """The latents of ``recipes`` (same size, steps and sampler), as one batch. ``on_step(done, total)`` is called before each step's
        prediction, ``peek(index, estimate)`` after it with the clean-image estimate."""
        first = recipes[0]
        size, batch = (first.height, first.width), len(recipes)
        positive = encoding.condition(size, batch).to(self.device)
        negative = encoding.condition(size, batch, negative=True).to(self.device)
        total, done = first.steps, 0

        def network(x_in: torch.Tensor, t: torch.Tensor, is_positive: bool) -> torch.Tensor:
            nonlocal done
            if self.should_stop():
                raise InterruptedError("stopped")
            if is_positive:
                if on_step is not None:
                    on_step(done, total)
                done += 1
            return denoiser.predict(x_in.to(self.device), t.to(self.device), positive if is_positive else negative).float()

        cfg = 1.0 if first.prompt == first.negative else first.cfg  # equal prompts predict equal noise: the second pass would change nothing
        with torch.no_grad():
            return self.scheme.sample(recipes, lambda r: self.spec.noise_shape(r.height, r.width), network, cfg, self.device, peek)
