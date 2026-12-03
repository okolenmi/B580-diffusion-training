"""Training Samples: the same prompts and seeds drawn with the model while it trains, round after round, to see the progress side by side."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from engine.generate.progress import ProgressBoard, ProgressSampler, Subject
from engine.generate.recipe import ImageStore, Recipe
from engine.generate.scheme import scheme_for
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
        encodings = list(inp.encodings)
        if not encodings:
            raise self.error("wire at least one Encode Prompt")
        if any(e.family.id != model.family.id for e in encodings):
            raise self.error("a prompt was encoded for a different model family than the one that trains")
        multiple = model.family.latent_spec.pixel_multiple
        if inp.width % multiple or inp.height % multiple:
            raise self.error(f"the size {inp.width}x{inp.height} must be a multiple of {multiple} for this model")
        template = Recipe(prompt="", seed=inp.seed, steps=inp.steps, cfg=inp.cfg, sampler=inp.sampler, scheduler=inp.scheduler,
                          width=inp.width, height=inp.height, eps_scale=inp.eps_scale)
        try:
            scheme_for(model.family).check(template)
        except ValueError as error:
            raise self.error(str(error)) from error
        subjects = Subject.lineup(encodings, template, inp.seeds)
        vae_part: VAEPart = inp.vae
        vae_family = self.family(vae_part.family_id)
        dtype = self.machine.dtype(vae_part.dtype, "precision.vae", torch.float32)
        self.model, self.every, self.baseline = model, inp.every, inp.baseline
        self.folder = Path(inp.directory) / inp.name
        self.store: ImageStore | None = None
        self.board = ProgressBoard([s.label for s in subjects])
        self.sampler = ProgressSampler(model.family, subjects, lambda: vae_family.load_vae(vae_part, device=model.device, dtype=dtype), model.device,
                                       getattr(self.context.runtime, "residency", None), self.context.should_cancel)
        self.failed = False
        return {"drawn": 0}

    def on_start(self, event: RunStarted, _ctx) -> None:
        if self.baseline:
            self._round(event.step, "the start")

    def on_step(self, event: StepFinished, _ctx) -> None:
        if event.step % self.every == 0 or event.step == event.total:
            self._round(event.step, f"step {event.step}")

    def _round(self, step: int, when: str) -> None:
        if self.failed or step in self.board.steps:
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
        if self.store is None:
            self.store = ImageStore(self.folder)
        for index, image in enumerate(images):
            self.store.save(image, f"step{step:06d}_{index:02d}_seed{image.recipe.seed}")
        has_page = self.context.env.has("artifacts")
        paths = [self.context.env.service("artifacts").put_thumb(self.uid, f"step{step:06d}_{index:02d}", image.pixels) if has_page else None
                 for index, image in enumerate(images)]
        self.board.add(step, [image.pixels for image in images], paths)
        self.board.sheet().save(self.folder / "sheet.png")
        self.context.report(f"node:{self.uid}", {"step": step, "grid": self.board.payload(),
                                                 "status": f"Drew {len(images)} at {when} ({len(self.board.steps)} rounds) in {self.folder}"})
