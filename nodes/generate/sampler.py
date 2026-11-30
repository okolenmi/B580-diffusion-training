"""Sampler: noise to latents with a denoiser and an encoded prompt, one image per seed."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch

from engine.devices import resolve_dtype
from engine.generate.preview import LivePreview
from engine.generate.recipe import Recipe
from engine.generate.sampling import SAMPLERS, SigmaSchedule
from engine.generate.scheme import scheme_for
from engine.handles import Latents, PromptEncoding
from families.api.parts import DenoiserPart
from graph import AddonSlot, DisplayModule, Group, Inputs, Port
from nodes.base import EngineNode
from nodes.model.merges import apply_merges
from .shelf_access import shelf_of


class SamplerNode(EngineNode):
    DISPLAY_NAME = "Sampler"
    CATEGORY = "Generation"
    READS_SETTINGS = ("device.default", "precision.denoiser", "precision.vae")
    ADDON_SLOTS = (AddonSlot("preview", LivePreview, doc="A live look at the picture while it forms (the Live preview addon)."),)
    DEFAULT_ADDONS = ("LivePreviewAddon",)
    GROUPS = (Group("image", "Image"), Group("sampling", "Sampling"))
    INPUTS = {
        "denoiser": Port("denoiser", DenoiserPart, doc="From Load Model, optionally through Adapter Stack or Merge Adapter."),
        "encoding": Port("encoding", PromptEncoding),
        "seed": Port("seed", int, required=False, default=0, minimum=0,
                     doc="The first image's seed; image i of a batch uses seed + i, so every image can be made again alone.", group="sampling"),
        "steps": Port("steps", int, required=False, default=25, minimum=1, maximum=200, group="sampling"),
        "cfg": Port("cfg", float, required=False, default=6.0, minimum=1.0, step=0.5, label="Guidance",
                    doc="How hard the image follows the prompt over the negative one. 1 skips the negative pass.", group="sampling"),
        "sampler": Port("sampler", str, required=False, default="dpmpp_2m", choices=tuple(SAMPLERS), group="sampling",
                        doc="dpmpp_2m for SDXL. Anima samples with euler."),
        "scheduler": Port("scheduler", str, required=False, default="normal", choices=tuple(SigmaSchedule.NAMES), group="sampling"),
        "width": Port("width", int, required=False, default=1024, minimum=64, maximum=2048, step=8, unit="px", group="image"),
        "height": Port("height", int, required=False, default=1024, minimum=64, maximum=2048, step=8, unit="px", group="image"),
        "batch": Port("batch", int, required=False, default=1, minimum=1, maximum=16, group="image"),
        "eps_scale": Port("eps_scale", float, required=False, default=1.0, minimum=1.0, step=0.01, advanced=True,
                          doc="Epsilon scaling: the guided prediction is divided by this, since sampling errors make it a little too large.", group="sampling"),
    }
    OUTPUTS = {"latents": Port("latents", Latents)}
    MODULES = (DisplayModule("progress", "progress", "Sampling", value_key="step", total_key="total", size=(12, 2),
                             doc="Denoising steps done, of the steps asked for."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        part: DenoiserPart = inp.denoiser
        encoding: PromptEncoding = inp.encoding
        family = self.family(part.family_id)
        if encoding.family is not family:
            raise self.error("the prompt was encoded for a different model family than the denoiser")
        multiple = family.latent_spec.pixel_multiple
        if inp.width % multiple or inp.height % multiple:
            raise self.error(f"the size {inp.width}x{inp.height} must be a multiple of {multiple} for this model")
        recipes = tuple(Recipe(prompt=encoding.prompt, negative=encoding.negative_prompt, seed=inp.seed + i, steps=inp.steps, cfg=inp.cfg,
                               sampler=inp.sampler, scheduler=inp.scheduler, width=inp.width, height=inp.height, eps_scale=inp.eps_scale)
                        for i in range(inp.batch))
        first = recipes[0]
        scheme = scheme_for(family)
        try:
            scheme.check(first)
        except ValueError as error:
            raise self.error(str(error)) from error
        device = self.device
        precision = self.machine.precision(part.dtype, "precision.denoiser")
        shelf = shelf_of(self.context, device)
        key = (part.family_id, part.source.path, part.source.prefix, precision, part.merges)

        def load() -> Any:
            with self.context.task("Loading the denoiser"):
                return family.load_denoiser(part, device="cpu", dtype=resolve_dtype(precision, torch.bfloat16))

        def prepare(loaded: Any) -> None:
            apply_merges(family, loaded, part.merges, lambda: self.context.env.service("models"), self.context.task)
            loaded.eval()

        preview = self.addons.one("preview")
        if preview is not None:
            preview.begin(family)
        denoiser = shelf.acquire(key, load, prepare)
        try:
            latents = self._sample(denoiser, encoding, recipes, first, device, scheme, family.latent_spec, preview)
        finally:
            shelf.done(key, denoiser)
            del denoiser
            if preview is not None:
                preview.finish()
        adapters = [{"file": m.file, "strength": m.strength} for m in part.merges]
        return {"latents": Latents(latents, recipes, {"model": part.source.path.rsplit("/", 1)[-1], "adapters": adapters,
                                                      "recipes": [asdict(r) for r in recipes]})}

    def _sample(self, denoiser: Any, encoding: PromptEncoding, recipes: tuple[Recipe, ...], first: Recipe, device: str,
                scheme: Any, spec: Any, preview: LivePreview | None = None) -> torch.Tensor:
        size, batch = (first.height, first.width), len(recipes)
        positive = encoding.condition(size, batch).to(device)
        negative = encoding.condition(size, batch, negative=True).to(device)
        total, done = first.steps, 0

        def network(x_in: torch.Tensor, t: torch.Tensor, is_positive: bool) -> torch.Tensor:
            nonlocal done
            if self.context.should_cancel():
                raise InterruptedError("stopped")
            if is_positive:
                self.context.report(f"node:{self.uid}", {"step": done, "total": total})
                done += 1
            return denoiser.predict(x_in.to(device), t.to(device), positive if is_positive else negative).float()

        cfg = 1.0 if first.prompt == first.negative else first.cfg  # equal prompts predict equal noise: the second pass would change nothing
        with torch.no_grad(), self.context.task("Sampling", total=total):
            peek = (lambda index, estimate: preview(index + 1, total, estimate)) if preview is not None and preview.active else None
            latents = scheme.sample(recipes, lambda r: spec.noise_shape(r.height, r.width), network, cfg, device, peek)
        self.context.report(f"node:{self.uid}", {"step": total, "total": total})
        return latents
