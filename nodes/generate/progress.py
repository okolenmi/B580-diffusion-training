"""Training Samples: the same prompts and seeds drawn with the model while it trains, round after round, to see the progress side by side."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from engine.generate.denoising import Denoising
from engine.generate.grid import ImageGrid, SheetPainter
from engine.generate.progress import ProgressSampler, Subject
from engine.generate.recipe import Recipe
from engine.generate.round_files import RoundFiles
from engine.handles import PromptEncoding, TrainableDenoiser
from engine.runtime.memory import is_out_of_memory
from families.api.parts import VAEPart
from graph import DisplayModule, EventIn, Inputs, Port
from graph.events import RunStarted, StepFinished
from nodes.base import EngineNode
from .sampler import SamplerNode

SAMPLING = ("seed", "steps", "cfg", "sampler", "scheduler", "width", "height", "eps_scale")


class TrainingSamplesNode(EngineNode):
    DISPLAY_NAME = "Training Samples"
    CATEGORY = "Output"
    READS_SETTINGS = ("device.default", "precision.vae")
    GROUPS = SamplerNode.GROUPS
    INPUTS = {
        "model": Port("model", TrainableDenoiser, doc="The model that trains: the same wire the Trainer and Save Adapter take."),
        "vae": Port("vae", VAEPart, doc="From Load Model."),
        "encodings": Port("encodings", PromptEncoding, multi=True, doc="One Encode Prompt for every prompt to draw; each is drawn with every seed."),
        "every": Port("every", int, required=False, default=250, minimum=1, unit="steps",
                      doc="Draw a round after every this many optimizer steps, and after the last one."),
        "baseline": Port("baseline", bool, required=False, default=True, label="Draw the start",
                         doc="Also draw before the first step: the column the later ones are compared with."),
        "seeds": Port("seeds", int, required=False, default=1, minimum=1, maximum=8, group="image",
                      doc="Pictures of each prompt: the seed, seed + 1, and so on."),
        **{name: SamplerNode.INPUTS[name] for name in SAMPLING},
        "directory": Port("directory", str, required=False, default="output/samples"),
        "name": Port("name", str, required=False, default="samples",
                     doc="The folder of this experiment under the directory: every round's PNGs (with their recipe) and `sheet.png`, the grid in one picture."),
    }
    INPUTS["steps"] = replace(INPUTS["steps"], default=20)
    OUTPUTS = {"drawn": Port("drawn", int, doc="Rounds drawn so far (0 at build time).")}
    EVENTS_IN = {"started": EventIn(RunStarted, handler="on_start", scoped=True), "step": EventIn(StepFinished, handler="on_step", scoped=True)}
    MODULES = (
        DisplayModule("grid", "compare", "Training samples", value_key="grid", size=(12, 6),
                      doc="One column for every round, one row for every prompt and seed: the same pictures at different steps."),
        DisplayModule("status", "line", "Last round", value_key="status", size=(12, 1), doc="The round drawn most recently and where its files are."),
    )

    def make(self, inp: Inputs) -> dict[str, Any]:
        model: TrainableDenoiser = inp.model
        denoising = Denoising(model.family, model.device, self.context.should_cancel)
        subjects = Subject.lineup(self._encodings(inp, model), self._template(inp, model, denoising), inp.seeds)
        vae_part: VAEPart = inp.vae
        vae_family = self.family(vae_part.family_id)
        dtype = self.machine.dtype(vae_part.dtype, "precision.vae", torch.float32)
        residency = getattr(self.context.runtime, "residency", None)
        artifacts = self.context.env.service("artifacts") if self.context.env.has("artifacts") else None
        self.model, self.every, self.baseline = model, inp.every, inp.baseline
        self.sampler = ProgressSampler(denoising, subjects, lambda: vae_family.load_vae(vae_part, device=model.device, dtype=dtype), residency)
        self.grid, self.painter = ImageGrid([s.label for s in subjects]), SheetPainter()
        self.files = RoundFiles(Path(inp.directory) / inp.name, artifacts, self.uid)
        self.failed = False
        return {"drawn": 0}

    def _encodings(self, inp: Inputs, model: TrainableDenoiser) -> list[PromptEncoding]:
        encodings = list(inp.encodings)
        if not encodings:
            raise self.error("wire at least one Encode Prompt")
        if any(e.family.id != model.family.id for e in encodings):
            raise self.error("a prompt was encoded for a different model family than the one that trains")
        return encodings

    def _template(self, inp: Inputs, model: TrainableDenoiser, denoising: Denoising) -> Recipe:
        multiple = model.family.latent_spec.pixel_multiple
        if inp.width % multiple or inp.height % multiple:
            raise self.error(f"the size {inp.width}x{inp.height} must be a multiple of {multiple} for this model")
        template = Recipe(prompt="", seed=inp.seed, steps=inp.steps, cfg=inp.cfg, sampler=inp.sampler, scheduler=inp.scheduler,
                          width=inp.width, height=inp.height, eps_scale=inp.eps_scale)
        try:
            denoising.check(template)
        except ValueError as error:
            raise self.error(str(error)) from error
        return template

    def on_start(self, event: RunStarted, _ctx) -> None:
        if self.baseline:
            self._round(event.step, "the start")

    def on_step(self, event: StepFinished, _ctx) -> None:
        if event.step % self.every == 0 or event.step == event.total:
            self._round(event.step, f"step {event.step}")

    def _round(self, step: int, when: str) -> None:
        if self.failed or step in self.grid.steps:
            return
        try:
            with self.context.task("Drawing training samples"):
                images = self.sampler.draw(self.model, step)
        except Exception as error:  # noqa: BLE001 - a look at the progress must never end the training it looks at
            self.failed = True
            hint = " Draw smaller or with fewer steps." if is_out_of_memory(error) else ""
            self.context.report("warning", {"node": self.uid, "message": f"Training Samples: the card could not draw a round, so there are no more for this run "
                                                                         f"({type(error).__name__}: {error}).{hint}"})
            return
        if images is None:
            return  # stopped meanwhile: the trainer ends at its next check
        self.grid.add(step, [image.pixels for image in images], self.files.write(step, images))
        self.files.write_sheet(self.painter.paint(self.grid))
        self.context.report(f"node:{self.uid}", {"step": step, "grid": self.grid.payload(),
                                                 "status": f"Drew {len(images)} at {when} ({len(self.grid.steps)} rounds) in {self.files.folder}"})
