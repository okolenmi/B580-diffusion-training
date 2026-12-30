"""Pictures of a model that is still training: the same prompts and seeds drawn with it as it is now."""

from __future__ import annotations

import gc
import os
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch

from hardware.accelerator import Accelerator
from ..handles import PromptEncoding, TrainableDenoiser
from ..runtime.memory import ResidencyManager
from .decoding import LatentDecoder
from .denoising import Denoising
from .recipe import Image, Recipe


@dataclass(frozen=True)
class Subject:
    """One picture of every round: a prompt with one seed, drawn with the adapter at ``strength`` times its weights (None: as a saved file applies it)."""

    encoding: PromptEncoding
    recipe: Recipe
    strength: float | None = None

    @property
    def _tail(self) -> str:
        return f"seed {self.recipe.seed}" + ("" if self.strength is None else f" · strength {self.strength:g}")

    @property
    def label(self) -> str:
        return f"{self.recipe.prompt[:90] or '(empty prompt)'} · {self._tail}"

    @property
    def title(self) -> str:
        return f"{self.recipe.prompt or '(empty prompt)'} · {self._tail}"

    @staticmethod
    def lineup(encodings: list[PromptEncoding], template: Recipe, seeds: int, strengths: tuple[float | None, ...] = (None,)) -> list[Subject]:
        """Every prompt with ``seeds`` seeds from the template's on, in the template's size and sampling, each at every strength."""
        return [Subject(e, replace(template, prompt=e.prompt, negative=e.negative_prompt, seed=template.seed + i), strength)
                for e in encodings for i in range(seeds) for strength in strengths]


class ProgressSampler:
    """Draws the subjects between two training steps. What the training keeps on the card leaves it for the visit: the optimizer's state while the
    model draws, and the model too while the VAE decodes, so the card holds least when the VAE is there. All of it is back before the next step."""

    def __init__(self, denoising: Denoising, subjects: list[Subject], load_vae: Callable[[], Any], residency: ResidencyManager | None = None,
                 say: Callable[[str], None] | None = None):
        self.denoising, self.subjects, self.load_vae, self.residency = denoising, subjects, load_vae, residency
        self._say = say  # a stopped visit still has to put the card back; saying so tells the supervisor the run is busy, not wedged
        self.accelerator = Accelerator(denoising.device)

    def draw(self, model: TrainableDenoiser, step: int) -> list[Image] | None:
        """One image per subject, or None when a stop was asked for meanwhile."""
        if self.denoising.should_stop():
            return None
        denoiser = model.denoiser
        was_training = denoiser.module().training
        denoiser.eval()
        try:
            with torch.no_grad(), self._aside("drawing training samples", lend=False):
                latents = []
                for s in self.subjects:  # no gate value: the adapter at full strength, as a saved file applies it
                    with model.gate.override(None if s.strength is None else torch.tensor([s.strength])):
                        latents.append(self.denoising.latents(denoiser, s.encoding, (s.recipe,)))
                with self._aside("decoding training samples", lend=True):
                    pixels = self._decode(latents)
        except InterruptedError:
            return None
        finally:
            denoiser.train(was_training)
            if self.denoising.should_stop() and self._say is not None:
                self._say("Stopping: the model and the optimizer's state are being put back on the card")
            self._settle()
        drawn = [s.recipe if s.strength is None else replace(s.recipe, strength=s.strength) for s in self.subjects]  # what each was drawn at
        return [Image(recipe, p, self._meta(model, step, recipe)) for recipe, p in zip(drawn, pixels, strict=True)]

    def _aside(self, why: str, lend: bool) -> AbstractContextManager:
        return self.residency.aside(why, lend=lend) if self.residency is not None else nullcontext()

    def _decode(self, latents: list[torch.Tensor]) -> list[torch.Tensor]:
        self._check_stop()
        self.accelerator.empty_cache()
        vae = self.load_vae()
        try:
            decode = LatentDecoder(vae.decode)
            pixels = []
            for one in latents:
                self._check_stop()
                pixels.append(decode(one)[0].cpu())
            return pixels
        finally:
            vae.release()
            self.accelerator.empty_cache()

    def _check_stop(self) -> None:
        if self.denoising.should_stop():
            raise InterruptedError("stopped")

    def _settle(self) -> None:
        gc.collect()
        if self.residency is not None:
            self.residency.after_side_passes("training samples")
        else:
            self.accelerator.empty_cache()

    @staticmethod
    def _meta(model: TrainableDenoiser, step: int, recipe: Recipe) -> dict:
        return {"step": step, "model": os.path.basename(model.part.source.path), "recipe": asdict(recipe),
                "adapter": {"kind": model.kind, "rank": model.rank, "alpha": model.alpha}}
