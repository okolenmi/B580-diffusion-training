"""Pictures of a model that is still training: the same prompts and seeds drawn again every few steps and kept side by side."""

from __future__ import annotations

import gc
import os
import textwrap
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch

from ..devices import Accelerator
from ..handles import PromptEncoding, TrainableDenoiser
from ..runtime.memory import ResidencyManager
from ..runtime.policy import MemoryBudgetExceeded
from .decoding import LatentDecoder
from .recipe import Image, Recipe
from .scheme import scheme_for


@dataclass(frozen=True)
class Subject:
    """One picture of every round: a prompt with one seed."""

    encoding: PromptEncoding
    recipe: Recipe

    @property
    def label(self) -> str:
        return f"{self.recipe.prompt[:90] or '(empty prompt)'} · seed {self.recipe.seed}"

    @staticmethod
    def lineup(encodings: list[PromptEncoding], template: Recipe, seeds: int) -> list[Subject]:
        """Every prompt with ``seeds`` seeds from the template's on, in the template's size and sampling."""
        return [Subject(e, replace(template, prompt=e.prompt, negative=e.negative_prompt, seed=template.seed + i))
                for e in encodings for i in range(seeds)]


class Stopped(Exception):
    """A stop was asked for while a round was being drawn."""


class ProgressSampler:
    """Draws the subjects with the model as it is now. It works between two training steps: the model stays on the card, the VAE is on it only
    while decoding, and what the round took is given back before the training goes on."""

    DECODE_MB_PER_MEGAPIXEL = 6144  # what the whole picture needs beside the weights; without it the picture is decoded in tiles

    def __init__(self, family: Any, subjects: list[Subject], load_vae: Callable[[], Any], device: str,
                 residency: ResidencyManager | None = None, should_stop: Callable[[], bool] = lambda: False):
        self.subjects, self.load_vae, self.device = subjects, load_vae, device
        self.residency, self.should_stop = residency, should_stop
        self.scheme, self.spec = scheme_for(family), family.latent_spec
        first = subjects[0].recipe
        self.decode_mb = self.DECODE_MB_PER_MEGAPIXEL * first.width * first.height / 1e6

    def draw(self, model: TrainableDenoiser, step: int) -> list[Image] | None:
        """One image per subject, or None when a stop was asked for meanwhile."""
        denoiser = model.denoiser
        was_training = denoiser.module().training
        denoiser.eval()
        try:
            with torch.no_grad(), model.gate.override(None):  # the adapter at full strength everywhere, as a saved file applies it
                latents = [self._latents(model, subject) for subject in self.subjects]
                pixels = self._decode(latents)
        except Stopped:
            return None
        finally:
            denoiser.train(was_training)
            self._settle()
        meta = {"step": step, "model": os.path.basename(model.part.source.path), "adapter": {"kind": model.kind, "rank": model.rank, "alpha": model.alpha}}
        return [Image(s.recipe, p, {**meta, "recipe": asdict(s.recipe)}) for s, p in zip(self.subjects, pixels, strict=True)]

    def _latents(self, model: TrainableDenoiser, subject: Subject) -> torch.Tensor:
        recipe = subject.recipe
        size = (recipe.height, recipe.width)
        positive = subject.encoding.condition(size, 1).to(self.device)
        negative = subject.encoding.condition(size, 1, negative=True).to(self.device)

        def network(x: torch.Tensor, t: torch.Tensor, is_positive: bool) -> torch.Tensor:
            if self.should_stop():
                raise Stopped
            return model.denoiser.predict(x.to(self.device), t.to(self.device), positive if is_positive else negative).float()

        cfg = 1.0 if recipe.prompt == recipe.negative else recipe.cfg  # equal prompts predict equal noise: the second pass would change nothing
        return self.scheme.sample((recipe,), lambda r: self.spec.noise_shape(r.height, r.width), network, cfg, self.device)

    def _decode(self, latents: list[torch.Tensor]) -> list[torch.Tensor]:
        Accelerator(self.device).empty_cache()
        vae, lent = self.load_vae(), []

        def lend() -> bool:
            if self.residency is None:
                return False
            try:
                lent.extend(self.residency.make_room(self.decode_mb, "decoding training samples", borrow=True))
            except MemoryBudgetExceeded:
                return False
            return bool(lent)

        decode = LatentDecoder(vae.decode, lend)
        try:
            return [decode(one)[0].cpu() for one in latents]
        finally:
            vae.release()
            Accelerator(self.device).empty_cache()
            if lent and self.residency is not None:
                self.residency.restore(lent)

    def _settle(self) -> None:
        gc.collect()
        if self.residency is not None:
            self.residency.after_side_passes("training samples")
        else:
            Accelerator(self.device).empty_cache()


class ProgressBoard:
    """What has been drawn: a column for every step, a row for every subject. It holds small copies only, for the sheet and for the page."""

    THUMB = 256
    LABEL_WIDTH = 190
    GAP, HEAD = 6, 22

    def __init__(self, labels: list[str]):
        self.labels = labels
        self.steps: list[int] = []
        self._thumbs: list[list[Any]] = []  # per column, per row
        self._paths: list[list[str]] = []

    def add(self, step: int, pixels: list[torch.Tensor], paths: list[str]) -> None:
        """The column of ``step`` (replaced when it is drawn again): the pictures and the paths the page asks for them by."""
        from PIL import Image as PILImage

        thumbs = []
        for one in pixels:
            thumb = PILImage.fromarray(one.permute(1, 2, 0).numpy())
            thumb.thumbnail((self.THUMB, self.THUMB))
            thumbs.append(thumb)
        if step in self.steps:
            at = self.steps.index(step)
            self._thumbs[at], self._paths[at] = thumbs, paths
            return
        self.steps.append(step)
        self._thumbs.append(thumbs)
        self._paths.append(paths)

    def payload(self) -> dict:
        """The grid as the ``compare`` display reads it: the steps (columns) and, for every row, its label and one path per column."""
        return {"columns": list(self.steps),
                "rows": [{"label": label, "cells": [column[row] for column in self._paths]} for row, label in enumerate(self.labels)]}

    def sheet(self) -> Any:
        """One picture of the whole grid, steps across, subjects down."""
        from PIL import Image as PILImage, ImageDraw

        gap, head = self.GAP, self.HEAD
        cell_w, cell_h = self._thumbs[0][0].size
        width = self.LABEL_WIDTH + len(self.steps) * (cell_w + gap) + gap
        height = head + len(self.labels) * (cell_h + gap) + gap
        sheet = PILImage.new("RGB", (width, height), (24, 24, 28))
        pen = ImageDraw.Draw(sheet)
        for column, step in enumerate(self.steps):
            left = self.LABEL_WIDTH + gap + column * (cell_w + gap)
            pen.text((left, 6), f"step {step}", fill=(235, 235, 235))
            for row, thumb in enumerate(self._thumbs[column]):
                sheet.paste(thumb, (left, head + gap + row * (cell_h + gap)))
        for row, label in enumerate(self.labels):
            pen.multiline_text((gap, head + gap + row * (cell_h + gap)), "\n".join(textwrap.wrap(label, 26)[:6]), fill=(200, 200, 200))
        return sheet
