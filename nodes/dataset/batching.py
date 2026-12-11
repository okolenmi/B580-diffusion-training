"""Bucketer, Noiser and Batcher: how samples are grouped, noised and served."""

from __future__ import annotations

from typing import Any

from data.batcher import Batcher
from data.bucketing import BucketPolicy, padding_stats
from data.ladder import RegionLadder
from data.ramp import BatchRamp
from data.noise import NoiseWindows, Noiser, TimestepPolicy
from data.padding import FILLS
from engine.step.balance import TimeBalance
from families.api.parts import DenoiserPart
from graph import AddonSlot, EventOut, Group, Inputs, Node, Port
from nodes.base import EngineNode
from graph.events import EpochEnding, EpochStarted, PromptsChanged
from .handles import LatentSet, PromptTable


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(float(v) for v in text.split(",") if v.strip())


class BucketerNode(Node):
    DISPLAY_NAME = "Bucketer"
    CATEGORY = "Dataset"
    GROUPS = (Group("shapes", "Shapes"), Group("batches", "Batches"), Group("padding", "Padding", collapsed=True))
    MEMORY_FIELDS = ("multiple", "max_shapes", "batch_area", "pack")
    INPUTS = {
        "latents": Port("latents", LatentSet),
        "multiple": Port("multiple", int, required=False, default=1, minimum=1, unit="latent px",
                         doc="Round every latent side up to this multiple and pad; 1 keeps shapes as they are.", group="shapes"),
        "max_shapes": Port("max_shapes", int, required=False, default=0, minimum=0,
                           doc="At most this many padded shapes: the cheapest ones are merged into a common size until it holds. "
                               "Every shape the model meets for the first time costs seconds and driver memory; 0 keeps them all.", group="shapes"),
        "batch_area": Port("batch_area", float, required=False, default=0.0, minimum=0.0, unit="x base area",
                           doc="Samples up to this many times the area of the base resolution's square run in full batches; a batch holds at "
                               "most batch size times that area in total, so bigger samples run in smaller batches, down to one. Bounds the memory a step can take. 0 = no limit.", group="batches"),
        "pack": Port("pack", float, required=False, default=0.3, minimum=0.0, maximum=0.9, unit="share of area",
                     doc="Fill short batches: samples left over after a shape's full batches are moved into a larger existing shape "
                         "(never a new one) when no sample ends up more than this share padding. The batch-area limit still holds. 0 = off.", group="padding"),
        "fill": Port("fill", str, required=False, default="zero", choices=FILLS,
                     doc="What the padded part of the input holds. zero: a blank strip (noised like the rest). mirror: a reflection of the "
                         "sample's own noisy input, so normalisation and attention see image-like content; it adds no information. "
                         "mirror-signal: a reflection of the clean sample, noised on its own, so the strip is image-like but not a copy of the noise. "
                         "The loss ignores the padding in every case.", group="padding"),
        "keep_incomplete": Port("keep_incomplete", bool, required=False, default=False,
                                doc="Train on a short last batch of a group instead of dropping it (when shuffling).", group="batches"),
    }
    OUTPUTS = {"buckets": Port("buckets", BucketPolicy)}

    def diagnostics(self, inp: Inputs) -> dict[str, list[str]]:
        if inp.latents is None:
            return {}
        stats = padding_stats(list(inp.latents.shapes.values()), inp.multiple, inp.max_shapes)
        if stats["samples"] and stats["padded_samples"]:
            return {"multiple": [f"{stats['padded_samples']}/{stats['samples']} samples padded; mean padding "
                                 f"{stats['pad_mean']:.0%}, worst {stats['pad_max']:.0%}"]}
        return {}

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"buckets": BucketPolicy(multiple=inp.multiple, keep_incomplete=inp.keep_incomplete, max_shapes=inp.max_shapes,
                                         batch_area=inp.batch_area, pack=inp.pack, fill=inp.fill)}


class NoiserNode(EngineNode):
    DISPLAY_NAME = "Noiser"
    ADDON_SLOTS = (AddonSlot("ladder", RegionLadder, doc="More timesteps per image in the first batches."),
                   AddonSlot("windows", NoiseWindows, doc="Confines every image to the noise range set on it in the dataset."))
    CATEGORY = "Dataset"
    GROUPS = (Group("objective", "Objective", collapsed=True), Group("timesteps", "Timesteps"),)
    INPUTS = {
        "denoiser": Port("denoiser", DenoiserPart, doc="Tells which family's objective to use."),
        "parameterization": Port("parameterization", str, required=False, default="eps", choices=("eps", "v"), group="objective",
                                 doc="SDXL only; flow families (Anima) always predict the velocity."),
        "zero_terminal_snr": Port("zero_terminal_snr", bool, required=False, default=False, group="objective",
                                  doc="Rescale the schedule so the last step is pure noise (v-prediction)."),
        "shift": Port("shift", float, required=False, default=None, minimum=0.1, group="objective",
                      doc="Flow families (Anima): pushes the drawn timesteps toward noise; empty = the family's (3.0)."),
        "scale": Port("scale", float, required=False, default=None, minimum=0.1, group="objective",
                      doc="Flow families (Anima): spread of the sigmoid / logit_normal sampler; empty = 1."),
        "mode": Port("mode", str, required=False, default="uniform", group="timesteps",
                     choices=("uniform", "low", "mid", "high", "logit_normal", "sigmoid", "cosmap"),
                     doc="SDXL: uniform, low, mid, high, logit_normal. Flow families (Anima): uniform, sigmoid, logit_normal, cosmap. "
                         "The graph says which of these the connected model takes."),
        "low": Port("low", float, required=False, default=None, group="timesteps", doc="Smallest timestep; empty = objective's."),
        "high": Port("high", float, required=False, default=None, group="timesteps", doc="Largest timestep; empty = objective's."),
        "balance": Port("balance", TimeBalance, required=False, doc="Steers the draw towards the thirds of the range that are behind."),
        "values": Port("values", str, required=False, default="", group="timesteps", advanced=True,
                       doc="Comma-separated timesteps to choose from instead of a distribution."),
        "regions": Port("regions", int, required=False, default=1, minimum=1, group="timesteps",
                        doc="Timesteps per image in one step: every image of a batch appears this many times, each copy at its own timestep "
                            "(the batch is this many times larger; the loss is the mean over all copies). Replaces the distribution, `values` and the balance. "
                            "With a gradient policy on the trainer the copies are the regions the policy reconciles."),
        "perturb": Port("perturb", str, required=False, default="", group="timesteps", advanced=True,
                        doc="Input perturbation: extra noise of this strength (a multiple of the noise at that timestep) in the network input only, "
                            "the target stays the real noise, so the model learns to answer from inputs that are slightly off, as a sampler's are. "
                            "Comma-separated strengths go to the regions in turn (a shorter list repeats), e.g. `0,0.05,0.1`; empty = off."),
        "layout": Port("layout", str, required=False, default="even", choices=("even", "strata"), group="timesteps",
                       doc="even: copies equally far apart around the range from a random phase (one step covers the range evenly). "
                           "strata: copy r always draws from the r-th equal part of the range."),
    }
    OUTPUTS = {"noiser": Port("noiser", Noiser)}

    @staticmethod
    def _mode(mode: str, offered: tuple[str, ...]) -> str:
        """SDXL's logit-normal draw is called ``logit`` by its objective; the node names it the way the flow families do."""
        return "logit" if mode == "logit_normal" and mode not in offered and "logit" in offered else mode

    def diagnostics(self, inp: Inputs) -> dict[str, list[str]]:
        if inp.denoiser is None:
            return {}
        offered = tuple(self.family(inp.denoiser.family_id).objective.timestep_modes)
        if self._mode(inp.mode, offered) in offered:
            return {}
        names = tuple("logit_normal" if m == "logit" else m for m in offered)
        return {"mode": [f"this model's objective takes {', '.join(names)}, not {inp.mode}"]}

    def make(self, inp: Inputs) -> dict[str, Any]:
        family = self.family(inp.denoiser.family_id)
        given = {"parameterization": inp.parameterization, "zero_terminal_snr": inp.zero_terminal_snr, "shift": inp.shift, "scale": inp.scale}
        objective = family.objective(**{name: given[name] for name in family.objective.OPTIONS})
        policy = TimestepPolicy(self._mode(inp.mode, tuple(objective.timestep_modes)), inp.low, inp.high, _numbers(inp.values), regions=inp.regions, layout=inp.layout,
                                perturb=_numbers(inp.perturb))
        return {"noiser": Noiser(objective, policy, inp.balance, self.addons.one("ladder"), self.addons.one("windows"))}


class BatcherNode(Node):
    DISPLAY_NAME = "Batcher"
    ADDON_SLOTS = (AddonSlot("ramp", BatchRamp, doc="A smaller batch for the first batches of the run."),)
    CATEGORY = "Dataset"
    READS_SETTINGS = ("seed.base",)
    GROUPS = (Group("batching", "Batching"), Group("worker", "Worker", collapsed=True))
    MEMORY_FIELDS = ("batch_size",)
    INPUTS = {
        "latents": Port("latents", LatentSet),
        "prompts": Port("prompts", PromptTable),
        "noiser": Port("noiser", Noiser),
        "buckets": Port("buckets", BucketPolicy, required=False),
        "batch_size": Port("batch_size", int, required=False, default=1, minimum=1, group="batching"),
        "shuffle": Port("shuffle", bool, required=False, default=True, group="batching"),
        "seed": Port("seed", int, required=False, minimum=0, group="batching",
                     doc="One number for data order, padding offsets, timesteps and noise; empty derives it from the graph's base seed."),
        "start_epoch": Port("start_epoch", int, required=False, default=0, minimum=0, group="batching",
                            doc="Epoch to start from when resuming; prompts and data order follow from it."),
        "skip": Port("skip", int, required=False, default=0, minimum=0, group="batching",
                     doc="Batches already handed out, when a run is resumed (wire it from Resume): the data continues from there, in the middle of an epoch if need be."),
        "prefetch": Port("prefetch", int, required=False, default=2, minimum=1, group="worker",
                         doc="Batches prepared ahead of the training step."),
    }
    OUTPUTS = {"batches": Port("batches", Batcher, doc="Iterable of batches; one pass is one epoch.")}
    EVENTS_OUT = {
        "epoch_started": EventOut(EpochStarted, doc="Before the epoch's prompts are computed; handlers may edit captions."),
        "epoch_ending": EventOut(EpochEnding, doc="After the last batch has been handed out."),
        "prompts_changed": EventOut(PromptsChanged, doc="The active prompts differ from the previous epoch's."),
    }

    def make(self, inp: Inputs) -> dict[str, Any]:
        buckets = inp.buckets or BucketPolicy()
        port = {EpochStarted: "epoch_started", EpochEnding: "epoch_ending", PromptsChanged: "prompts_changed"}
        emit = lambda event: self.emit(port[type(event)], event)  # noqa: E731
        prompts: PromptTable = inp.prompts
        prompts.listener = emit
        batcher = Batcher(inp.latents, prompts, inp.noiser, batch_size=inp.batch_size, shuffle=inp.shuffle,
                          keep_incomplete=buckets.keep_incomplete, multiple=buckets.multiple, max_shapes=buckets.max_shapes,
                          batch_area=buckets.batch_area, pack=buckets.pack, fill=buckets.fill, seed=self.derived_seed(inp.seed),
                          depth=inp.prefetch, start_epoch=inp.start_epoch, skip=inp.skip, ramp=self.addons.one("ramp"), emit=emit)
        self.context.report("buckets", {"node": self.uid, **batcher.shape_summary()})
        return {"batches": batcher}
