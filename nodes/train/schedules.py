"""Learning-rate schedule nodes."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from engine.step.schedule import Constant, Cosine, LRModifier, LRSchedule, StagedModifier
from graph import Addon, AddonSlot, Inputs, Node, Port
from storage.text import items

MODIFIERS = AddonSlot("lr_modifier", LRModifier, many=True,
                      doc="Changes the schedule (the warmup is the Trainer's own).")


class ScheduleNode(Node, base=True):
    """A learning-rate schedule, with its modifiers put around it."""

    CATEGORY = "Schedule"
    OUTPUTS = {"schedule": Port("schedule", LRSchedule)}
    ADDON_SLOTS = (MODIFIERS,)

    @abstractmethod
    def schedule(self, inp: Inputs) -> LRSchedule:
        """The schedule before its modifiers."""

    def make(self, inp: Inputs) -> dict[str, Any]:
        schedule = self.schedule(inp)
        for modifier in self.addons.all("lr_modifier"):
            schedule = modifier.wrap(schedule)
        return {"schedule": schedule}


class ConstantLRNode(ScheduleNode):
    DISPLAY_NAME = "Constant LR"
    INPUTS = {"lr": Port("lr", float, default=1e-4, minimum=0.0)}

    def schedule(self, inp: Inputs) -> LRSchedule:
        return Constant(inp.lr)


class CosineLRNode(ScheduleNode):
    DISPLAY_NAME = "Cosine LR"
    INPUTS = {"lr": Port("lr", float, default=1e-4, minimum=0.0),
              "total_steps": Port("total_steps", int, required=False, minimum=1,
                                doc="Optimizer steps over which the rate decays; empty follows the length of the run (steps or epochs)."),
              "min_fraction": Port("min_fraction", float, required=False, default=0.05, minimum=0.0, maximum=1.0, step=0.01)}

    def schedule(self, inp: Inputs) -> LRSchedule:
        return Cosine(inp.lr, inp.total_steps, inp.min_fraction)


class StagedRateAddon(Addon):
    DISPLAY_NAME = "Staged rate"
    SLOT = "lr_modifier"
    INPUTS = {"boundaries": Port("boundaries", str, default="", doc="Comma-separated steps where a stage ends, for example `600,1000`."),
              "ratios": Port("ratios", str, default="", doc="Comma-separated factors of the schedule's rate, one more than there are boundaries, for example `1,0.25,0.05`."),
              "warmup": Port("warmup", int, required=False, default=20, minimum=0, doc="Steps each stage after the first spends ramping up from zero.")}

    def make(self, inp: Inputs) -> Any:
        return StagedModifier(items(inp.boundaries, int), items(inp.ratios, float), inp.warmup)
