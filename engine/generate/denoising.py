"""The denoising loop for recipes that share a size and a sampler: an encoded prompt in, latents out."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..handles import PromptEncoding
from .recipe import Recipe
from .sampling import Trace
from .scheme import scheme_for


class Denoising:
    """What the Sampler node and Training Samples both run. ``should_stop`` is polled before every prediction and raises ``InterruptedError``."""

    def __init__(self, family: Any, device: str, should_stop: Callable[[], bool] = lambda: False):
        self.scheme, self.spec = scheme_for(family), family.latent_spec
        self.device, self.should_stop = device, should_stop

    def check(self, recipe: Recipe, traced: bool = False) -> None:
        """Raises ``ValueError`` saying what the model refuses in this recipe: its size, or what its sampling scheme does not take
        (``traced``: when every state of the path is wanted)."""
        multiple = self.spec.pixel_multiple
        if recipe.width % multiple or recipe.height % multiple:
            raise ValueError(f"the size {recipe.width}x{recipe.height} must be a multiple of {multiple} for this model")
        self.scheme.check(recipe, traced)

    def latents(self, denoiser: Any, encoding: PromptEncoding, recipes: tuple[Recipe, ...],
                on_step: Callable[[int, int], None] | None = None, peek: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
        """The latents of ``recipes`` (same size, steps and sampler), as one batch. ``on_step(done, total)`` is called before each step's
        prediction, ``peek(index, estimate)`` after it with the clean-image estimate."""
        size, batch = (recipes[0].height, recipes[0].width), len(recipes)
        positive = encoding.condition(size, batch).to(self.device)
        negative = encoding.condition(size, batch, negative=True).to(self.device)
        return self.run(denoiser, positive, negative, recipes, on_step, peek)

    def run(self, denoiser: Any, positive: Any, negative: Any, recipes: tuple[Recipe, ...], on_step: Callable[[int, int], None] | None = None,
            peek: Callable[[int, torch.Tensor], None] | None = None, trace: Trace | None = None) -> torch.Tensor:
        """``latents`` for conditionings of the batch already on the device (one row per recipe, so each recipe may have a prompt of its own).
        ``trace(index, state, sigma)`` is given every state of the path (``check(recipe, traced=True)`` says whether the sampler allows it)."""
        total, done = recipes[0].steps, 0

        def network(x_in: torch.Tensor, t: torch.Tensor, is_positive: bool) -> torch.Tensor:
            nonlocal done
            if self.should_stop():
                raise InterruptedError("stopped")
            if is_positive:
                if on_step is not None:
                    on_step(done, total)
                done += 1
            return denoiser.predict(x_in.to(self.device), t.to(self.device), positive if is_positive else negative).float()

        with torch.no_grad():
            return self.scheme.sample(recipes, lambda r: self.spec.noise_shape(r.height, r.width), network, self.device, peek, trace)
