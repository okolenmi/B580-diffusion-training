"""Sampling Settings: how pictures are drawn, one place for every node that draws (Sampler, Training Samples)."""

from __future__ import annotations

from typing import Any

from engine.generate.recipe import Recipe
from engine.generate.sampling import SAMPLERS, SigmaSchedule
from engine.generate.spec import SamplingSpec
from graph import Group, Inputs, Node, Port


class SamplingSettingsNode(Node):
    DISPLAY_NAME = "Sampling Settings"
    CATEGORY = "Generation"
    GROUPS = (Group("image", "Image"), Group("sampling", "Sampling"))
    INPUTS = {
        "seed": Port("seed", int, required=False, default=0, minimum=0,
                     doc="The first image's seed; image i of a batch uses seed + i, so every image can be made again alone.", group="sampling"),
        "steps": Port("steps", int, required=False, default=20, minimum=1, maximum=200, group="sampling"),
        "cfg": Port("cfg", float, required=False, default=6.0, minimum=1.0, step=0.5, label="Guidance",
                    doc="How hard the image follows the prompt over the negative one. 1 skips the negative pass.", group="sampling"),
        "sampler": Port("sampler", str, required=False, default="dpmpp_2m", choices=tuple(SAMPLERS), group="sampling",
                        doc="dpmpp_2m for SDXL. Anima samples with euler."),
        "scheduler": Port("scheduler", str, required=False, default="normal", choices=tuple(SigmaSchedule.NAMES), group="sampling"),
        "width": Port("width", int, required=False, default=1024, minimum=64, maximum=2048, step=8, unit="px", group="image"),
        "height": Port("height", int, required=False, default=1024, minimum=64, maximum=2048, step=8, unit="px", group="image"),
        "eps_scale": Port("eps_scale", float, required=False, default=1.0, minimum=1.0, step=0.01, advanced=True,
                          doc="Epsilon scaling: the guided prediction is divided by this, since sampling errors make it a little too large.", group="sampling"),
    }
    OUTPUTS = {"sampling": Port("sampling", SamplingSpec, doc="Wire it to every node that draws with these settings.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        template = Recipe(prompt="", seed=inp.seed, steps=inp.steps, cfg=inp.cfg, sampler=inp.sampler, scheduler=inp.scheduler,
                          width=inp.width, height=inp.height, eps_scale=inp.eps_scale)
        return {"sampling": SamplingSpec(template)}
