"""Sampler: noise to latents with a denoiser and an encoded prompt, one image per seed."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

import torch

from engine.devices import resolve_dtype
from engine.generate.denoising import Denoising
from engine.generate.preview import LivePreview
from engine.generate.recipe import Recipe
from engine.generate.spec import SamplingSpec
from engine.handles import Latents, PromptEncoding
from families.api.parts import DenoiserPart
from graph import AddonSlot, DisplayModule, Inputs, Port
from nodes.base import EngineNode
from engine.adapter_merge import apply_merges
from .shelf_access import shelf_of


class SamplerNode(EngineNode):
    DISPLAY_NAME = "Sampler"
    CATEGORY = "Generation"
    READS_SETTINGS = ("device.default", "precision.denoiser", "precision.vae")
    ADDON_SLOTS = (AddonSlot("preview", LivePreview, doc="A live look at the picture while it forms (the Live preview addon)."),)
    DEFAULT_ADDONS = ("LivePreviewAddon",)
    INPUTS = {
        "denoiser": Port("denoiser", DenoiserPart, doc="From Load Model, optionally through Adapter Stack or Merge Adapter."),
        "encoding": Port("encoding", PromptEncoding),
        "sampling": Port("sampling", SamplingSpec, doc="From Sampling Settings: steps, guidance, sampler, size and the first seed."),
        "batch": Port("batch", int, required=False, default=1, minimum=1, maximum=16,
                      doc="Images drawn in one go; image i uses the settings' seed + i."),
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
        template = inp.sampling.template
        multiple = family.latent_spec.pixel_multiple
        if template.width % multiple or template.height % multiple:
            raise self.error(f"the size {template.width}x{template.height} must be a multiple of {multiple} for this model")
        recipes = tuple(replace(template, prompt=encoding.prompt, negative=encoding.negative_prompt, seed=template.seed + i) for i in range(inp.batch))
        first = recipes[0]
        denoising = Denoising(family, self.device, self.context.should_cancel)
        try:
            denoising.check(first)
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
            latents = self._sample(denoiser, encoding, recipes, denoising, preview)
        finally:
            shelf.done(key, denoiser)
            del denoiser
            if preview is not None:
                preview.finish()
        adapters = [{"file": m.file, "strength": m.strength} for m in part.merges]
        return {"latents": Latents(latents, recipes, {"model": part.source.path.rsplit("/", 1)[-1], "adapters": adapters, "stages": part.history(),
                                                      "recipes": [asdict(r) for r in recipes]})}

    def _sample(self, denoiser: Any, encoding: PromptEncoding, recipes: tuple[Recipe, ...], denoising: Denoising, preview: LivePreview | None = None) -> torch.Tensor:
        total = recipes[0].steps
        peek = (lambda index, estimate: preview(index + 1, total, estimate)) if preview is not None and preview.active else None
        with self.context.task("Sampling", total=total):
            latents = denoising.latents(denoiser, encoding, recipes, lambda done, of: self.context.report(f"node:{self.uid}", {"step": done, "total": of}), peek)
        self.context.report(f"node:{self.uid}", {"step": total, "total": total})
        return latents
