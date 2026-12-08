"""Learning-rate schedule nodes."""

from __future__ import annotations

from typing import Any

from engine.step.schedule import Constant, Cosine, LRModifier, LRSchedule, StagedModifier, WarmupModifier
from graph import Addon, AddonSlot, Inputs, Node, Port

MODIFIERS = AddonSlot("lr_modifier", LRModifier, many=True,
                      doc="Changes the schedule from the base outward: a warmup sits inside a staged rate, whatever the saved order.")


def modified(schedule: LRSchedule, modifiers: list[LRModifier]) -> LRSchedule:
    for modifier in sorted(modifiers, key=lambda item: item.rank):
        schedule = modifier.wrap(schedule)
    return schedule


class ConstantLRNode(Node):
    DISPLAY_NAME = "Constant LR"
    CATEGORY = "Schedule"
    INPUTS = {"lr": Port("lr", float, default=1e-4, minimum=0.0)}
    OUTPUTS = {"schedule": Port("schedule", LRSchedule)}
    ADDON_SLOTS = (MODIFIERS,)

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"schedule": modified(Constant(inp.lr), self.addons.all("lr_modifier"))}


class CosineLRNode(Node):
    DISPLAY_NAME = "Cosine LR"
    CATEGORY = "Schedule"
    INPUTS = {"lr": Port("lr", float, default=1e-4, minimum=0.0),
              "total_steps": Port("total_steps", int, required=False, minimum=1,
                                doc="Optimizer steps over which the rate decays; empty follows the length of the run (steps or epochs)."),
              "min_fraction": Port("min_fraction", float, required=False, default=0.05, minimum=0.0, maximum=1.0, step=0.01)}
    OUTPUTS = {"schedule": Port("schedule", LRSchedule)}
    ADDON_SLOTS = (MODIFIERS,)

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"schedule": modified(Cosine(inp.lr, inp.total_steps, inp.min_fraction), self.addons.all("lr_modifier"))}


class WarmupAddon(Addon):
    DISPLAY_NAME = "Warmup"
    SLOT = "lr_modifier"
    INPUTS = {"steps": Port("steps", int, default=100, minimum=0, doc="Optimizer steps (accumulation windows) spent ramping."),
              "start": Port("start", float, required=False, default=0.0, minimum=0.0,
                            doc="Absolute rate at the very start, not a fraction of the schedule's rate. 0 (default) is a cold start: "
                                "the first step applies target / steps. Above the schedule's own rate the rate falls over the warmup "
                                "(a warm-down); with the Warmup restart addon that early stretch becomes a scout phase whose weights are discarded.")}

    def make(self, inp: Inputs) -> Any:
        return WarmupModifier(inp.steps, inp.start)


class StagedRateAddon(Addon):
    DISPLAY_NAME = "Staged rate"
    SLOT = "lr_modifier"
    INPUTS = {"boundaries": Port("boundaries", str, default="", doc="Comma-separated steps where a stage ends, for example `600,1000`."),
              "ratios": Port("ratios", str, default="", doc="Comma-separated factors of the schedule's rate, one more than there are boundaries, for example `1,0.25,0.05`."),
              "warmup": Port("warmup", int, required=False, default=20, minimum=0, doc="Steps each stage after the first spends ramping up from zero.")}

    def make(self, inp: Inputs) -> Any:
        boundaries = tuple(int(x) for x in inp.boundaries.split(",") if x.strip())
        ratios = tuple(float(x) for x in inp.ratios.split(",") if x.strip())
        return StagedModifier(boundaries, ratios, inp.warmup)
