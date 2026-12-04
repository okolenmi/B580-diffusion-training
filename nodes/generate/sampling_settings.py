"""Sampling Settings: how pictures are drawn, one place for every node that draws."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from engine.generate.recipe import Recipe
from engine.generate.spec import SamplingSpec
from graph import Inputs, Node, Port
from .sampler import SamplerNode

NAMES = ("seed", "steps", "cfg", "sampler", "scheduler", "width", "height", "eps_scale")


class SamplingSettingsNode(Node):
    DISPLAY_NAME = "Sampling Settings"
    CATEGORY = "Generation"
    GROUPS = SamplerNode.GROUPS
    INPUTS = {name: SamplerNode.INPUTS[name] for name in NAMES}
    INPUTS["steps"] = replace(INPUTS["steps"], default=20)
    OUTPUTS = {"sampling": Port("sampling", SamplingSpec, doc="Wire it to every node that draws with these settings (Training Samples).")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        template = Recipe(prompt="", seed=inp.seed, steps=inp.steps, cfg=inp.cfg, sampler=inp.sampler, scheduler=inp.scheduler,
                          width=inp.width, height=inp.height, eps_scale=inp.eps_scale)
        return {"sampling": SamplingSpec(template)}
