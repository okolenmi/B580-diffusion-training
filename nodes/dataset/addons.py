"""Addons of the Noiser and the Batcher: per-image noise ranges, and how the first batches of a run differ from the rest."""

from __future__ import annotations

from typing import Any

from data.ladder import RandomExtra, RegionLadder
from data.noise import NoiseWindows
from data.ramp import BatchRamp
from graph import Addon, Inputs, Port


class RegionLadderAddon(Addon):
    DISPLAY_NAME = "Region Ladder"
    SLOT = "ladder"
    INPUTS = {"start": Port("start", int, default=9, minimum=1, doc="Timesteps per image in the first batch."),
              "span": Port("span", int, required=False, default=120, minimum=1, unit="batches",
                           doc="Batches over which the count falls in equal parts to the Noiser's `regions`."),
              "skip": Port("skip", int, required=False, default=0, minimum=0, unit="batches",
                           doc="Batches already trained, when training is continued: the ladder then starts that far in (past its span: no extra timesteps).")}

    def make(self, inp: Inputs) -> Any:
        """More timesteps per image make the first updates, which set the direction the adapter takes, less dependent on one random
        draw; with a gradient policy every extra region costs a full pass."""
        return RegionLadder(inp.start, inp.span, inp.skip)


class RandomExtraAddon(Addon):
    DISPLAY_NAME = "Random Extra Timesteps"
    SLOT = "extra"
    INPUTS = {"one_in": Port("one_in", int, default=9, minimum=1, doc="One batch in this many, picked at random, gets the extra timesteps (1: every batch)."),
              "regions": Port("regions", int, required=False, default=3, minimum=2, doc="Timesteps per image of a picked batch, far apart in the range."),
              "seed": Port("seed", int, required=False, default=None, advanced=True, doc="Which batches are picked; empty: the batcher's seed.")}

    def make(self, inp: Inputs) -> Any:
        """A few pictures get more passes than the rest. With the Gradient policy `separate` each pass is an update of its own."""
        return RandomExtra(inp.one_in, inp.regions, inp.seed)


class BatchRampAddon(Addon):
    DISPLAY_NAME = "Batch Ramp"
    SLOT = "ramp"
    INPUTS = {"size": Port("size", int, default=1, minimum=1, doc="Samples per batch in the first batches."),
              "batches": Port("batches", int, required=False, default=200, minimum=1, unit="batches",
                              doc="How many batches of the run use the smaller size; after them the Batcher's own batch size applies."),
              "skip": Port("skip", int, required=False, default=0, minimum=0, unit="batches",
                           doc="Batches already trained, when training is continued: the small batches then end that much sooner.")}

    def make(self, inp: Inputs) -> Any:
        """A small batch at the start gives each update one picture's direction (more variety), a large one at the end averages
        several pictures (steadier, more detail)."""
        return BatchRamp(inp.size, inp.batches, inp.skip)


class NoiseWindowsAddon(Addon):
    DISPLAY_NAME = "Noise Windows"
    SLOT = "windows"
    INPUTS = {"soft": Port("soft", float, required=False, default=0.0, minimum=0.0, maximum=0.5, unit="of the noise scale",
                           doc="Soft edge: each window is widened by this much on both sides and the loss fades out across the widened part, "
                               "so detail an image is poor at is not cut off at a line. 0 = hard edges.")}

    def make(self, inp: Inputs) -> Any:
        """Switches the per-image noise ranges of the dataset on: an image then trains only inside its own range (a good composition
        and poor detail: only the noisy part of the scale). Without it the ranges are ignored."""
        return NoiseWindows(inp.soft)
