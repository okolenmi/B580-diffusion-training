"""Addons of the Trainer: optional parts of the training step that need the model and the data stream, which exist only when the trainer is built."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from engine.handles import TrainableDenoiser
from engine.step.aligned_init import AlignedInit
from engine.step.anchor import PROMPTS, AnchorLoss
from engine.step.cleaner import MODES as CLEAN_MODES, SCOPES as CLEAN_SCOPES, Event, LoraCleaner
from engine.step.perceptual import SelfPerceptual, SelfPerceptualLoss
from engine.step.policy import make_policy
from engine.step.regional import RegionalUpdate
from engine.step.restart import WarmupRestart
from engine.step.warmup import Warmup
from engine.step.trend import MODES, TrendTracker
from graph import Addon, Group, Inputs, Port


class ModelBound(ABC):
    """What the trainer's ``perceptual`` and ``initializer`` slots hold: a part that is made once the model and the batches are known."""

    @abstractmethod
    def attach(self, model: TrainableDenoiser, batches: Any) -> Any: ...


class ConditionerBound(ABC):
    """What the trainer's ``anchor`` slot holds: a part that is made once the model and the conditioner are known."""

    @abstractmethod
    def attach(self, model: TrainableDenoiser, conditioner: Any, accumulation: int) -> Any: ...


class TrainerBound(ABC):
    """What the trainer's ``restart`` slot holds: a part that is made once the model and its optimizer are known."""

    @abstractmethod
    def attach(self, model: TrainableDenoiser, optimizer: Any, ema: Any) -> Any: ...


class _Anchor(ConditionerBound):
    def __init__(self, weight: float, every: int, prompts: tuple[str, ...]):
        self.weight, self.every, self.prompts = weight, every, prompts

    def attach(self, model: TrainableDenoiser, conditioner: Any, accumulation: int) -> AnchorLoss:
        return AnchorLoss(model.denoiser, conditioner, model.gate, self.prompts, self.weight, self.every, accumulation)


class AnchorAddon(Addon):
    DISPLAY_NAME = "Anchor loss"
    SLOT = "anchor"
    INPUTS = {
        "weight": Port("weight", float, default=1.0, minimum=0.0,
                       doc="Every few steps the network is also asked about the batch's noisy images under a random prompt unrelated to the dataset, with and "
                           "without the adapter; the squared difference of the two predictions, times this weight, is added to the gradient. It keeps the adapter "
                           "from changing the model's behaviour for other prompts. Reported as loss_anchor (before the weight). Plain optimizer, no graph; "
                           "an anchor step costs about one more forward and backward."),
        "every": Port("every", int, required=False, default=2, minimum=1, unit="steps", doc="Steps between anchor passes (with regions, every region's pass of that step runs one)."),
        "prompts": Port("prompts", str, required=False, default="",
                        doc="The anchor prompts separated by `|`; empty uses a built-in list of eight unrelated scenes and portraits."),
    }

    def make(self, inp: Inputs) -> ConditionerBound:
        text = inp.prompts.strip()
        prompts = tuple(p.strip() for p in text.split("|") if p.strip()) if text else PROMPTS
        return _Anchor(inp.weight, inp.every, prompts)


class _Warmup(TrainerBound):
    def __init__(self, steps: int, start: float, scout: bool, moments: bool):
        self.steps, self.start, self.scout, self.moments = steps, start, scout, moments

    def attach(self, model: TrainableDenoiser, optimizer: Any, ema: Any) -> Warmup:
        restart = WarmupRestart(model.adapted.layers, optimizer, ema, moments=self.moments) if self.scout else None
        return Warmup(self.steps, self.start, restart)


class WarmupAddon(Addon):
    DISPLAY_NAME = "Warmup"
    SLOT = "warmup"
    INPUTS = {
        "steps": Port("steps", int, default=100, minimum=0, doc="Optimizer steps (accumulation windows) spent ramping."),
        "start": Port("start", float, required=False, default=0.0, minimum=0.0,
                      doc="Absolute rate at the very start, not a fraction of the schedule's rate. 0 (default) is a cold start: the first step applies "
                          "target / steps. Above the schedule's rate the rate falls over the warmup (a warm-down): the scout's way of looking for directions."),
        "scout": Port("scout", bool, required=False, default=False,
                      doc="The warmup only looks for directions: where it ends the adapter's factors go back to how they entered the run, and the "
                          "optimizer's moments (which levers moved the loss) stay, so the first step at the main rate starts from the original factors. "
                          "Use it with a `start` above the main rate. A resumed run must start after the warmup."),
        "moments": Port("moments", bool, required=False, default=False,
                        doc="With `scout`: also clear the optimizer's moments and its step count, so the run truly starts cold. Off keeps the "
                            "directions the warmup found, which is the point."),
    }

    def make(self, inp: Inputs) -> TrainerBound:
        return _Warmup(inp.steps, inp.start, inp.scout, inp.moments)


class _Clean(ModelBound):
    def __init__(self, **options: Any):
        self.options = options

    def attach(self, model: TrainableDenoiser, batches: Any) -> LoraCleaner:
        family, at = model.family, self.options["at"]
        scheme = family.schemes["kohya"] if family.schemes["kohya"].can_write(model.kind) else family.schemes["native"]

        def save(path: str) -> None:
            family.save_adapter(path, scheme.export(model.adapted), {"family": family.id, "kind": model.kind, "rank": model.rank, "alpha": model.alpha,
                                                                     "step": at, "scheme": scheme.name, "cleaned": "1"})

        return LoraCleaner(model.adapted.layers, save=save, **self.options)


def _events(text: str) -> tuple[Event, ...]:
    try:
        return tuple(Event(int(step), float(keep), mode) for step, keep, mode in (item.split(":") for item in text.split(",") if item.strip()))
    except ValueError as error:
        raise ValueError(f"cleaner events are `step:keep:mode`, comma-separated; got {text!r}") from error


class CleanerAddon(Addon):
    DISPLAY_NAME = "LoRA cleaner"
    SLOT = "cleaner"
    GROUPS = (Group("cut", "What is cut"), Group("when", "When"), Group("gates", "Gate training"), Group("after", "Afterwards"))
    INPUTS = {
        "keep": Port("keep", float, group="cut", default=0.15, minimum=0.001, maximum=0.999,
                     doc="The share of the adapter that stays. Every weight (element) or every rank direction (component) gets a gate; the adapter is frozen and only the gates "
                         "train for `steps` steps with the training loss (and the anchor loss when it is on). The highest gates stay, the rest are removed."),
        "at": Port("at", int, group="when", required=False, default=0, minimum=0, unit="step", doc="The step the cleaning happens before: 0 for an adapter given with --init-adapter, later for one trained in this run."),
        "steps": Port("steps", int, group="gates", required=False, default=200, minimum=1, doc="Steps of gate training (one batch each)."),
        "mode": Port("mode", str, group="cut", required=False, default="element", choices=CLEAN_MODES,
                     doc="element: a gate per weight of A and of B. component: each layer is first rewritten into its singular directions (the same adapter), then one gate per direction. "
                         "Without training (steps are ignored): magnitude keeps the largest weights; product the weights that contribute most to the change (|weight| times the size of the "
                         "factor row or column it multiplies); singular the largest singular directions of each layer's change."),
        "events": Port("events", str, group="when", required=False, default="", advanced=True,
                       doc="Several cleanings in one run, comma-separated `step:keep:mode` (for example `600:0.08:magnitude,1000:0.15:magnitude`); empty uses `at`, `keep` and `mode` as one cleaning. "
                           "After the first, `keep` is the share of the whole adapter that is frozen in total: what is frozen stays, and the largest weights trained since fill the share up. "
                           "A cleaning at step N, the number of steps, runs at the end of the run."),
        "scope": Port("scope", str, group="cut", required=False, default="global", choices=CLEAN_SCOPES,
                      doc="What `keep` is counted over: the whole adapter (layers with larger weights keep more), each layer (every layer keeps the same share), or each kind of layer (attn1, attn2, ff, ...)."),
        "drop": Port("drop", str, group="cut", required=False, default="",
                     doc="Comma-separated parts or regions that are removed completely (attn1, attn2, ff, proj_in, proj_out, emb_layers, in_layers, out_layers, skip, input_blocks, middle_block, output_blocks); "
                         "`keep` is counted over the rest."),
        "rescale": Port("rescale", bool, group="cut", required=False, default=False,
                        doc="After the cut, scale each layer's up-projection so that the size of its change (Frobenius norm of B A) is what it was before, up to 20 times."),
        "lr": Port("lr", float, group="gates", required=False, default=0.1, minimum=0.0, doc="Learning rate of the gate logits (they start at 3, a gate of 0.95)."),
        "sparsity": Port("sparsity", float, group="gates", required=False, default=0.0, minimum=0.0, advanced=True,
                         doc="A pull toward closed gates, in units of the typical gradient of the gate tensor. 0: only the loss moves the gates; the kept share is set by `keep` anyway."),
        "freeze": Port("freeze", bool, group="after", required=False, default=True,
                       doc="Keep what was kept fixed for the rest of the run; the removed part starts from zero (a removed direction from a fresh row) and trains. Off: everything trains on."),
        "directory": Port("directory", str, group="after", required=False, default="", doc="Where the cleaned adapter (`lora_cleaned.safetensors`), the kept mask and a summary are written; the mask is needed to resume."),
    }

    def make(self, inp: Inputs) -> ModelBound:
        return _Clean(keep=inp.keep, at=inp.at, steps=inp.steps, mode=inp.mode, lr=inp.lr,
                      sparsity=inp.sparsity, freeze=inp.freeze, directory=inp.directory,
                      events=_events(inp.events), scope=inp.scope, drop=tuple(p.strip() for p in inp.drop.split(",") if p.strip()), rescale=bool(inp.rescale))


class _Perceptual(ModelBound):
    def __init__(self, weight: float):
        self.weight = weight

    def attach(self, model: TrainableDenoiser, batches: Any) -> SelfPerceptualLoss:
        objective = batches.noiser.objective
        process = getattr(objective, "process", None)
        if process is None or process.parameterization.name != "eps":
            raise ValueError("the self-perceptual loss is defined for eps prediction")
        return SelfPerceptualLoss(SelfPerceptual(model.denoiser, objective, model.gate), self.weight)


class _AlignedStart(ModelBound):
    def __init__(self, batches: int):
        self.batches = batches

    def attach(self, model: TrainableDenoiser, batches: Any) -> AlignedInit:
        return AlignedInit(model.adapted.layers, self.batches)


class SelfPerceptualAddon(Addon):
    DISPLAY_NAME = "Self-perceptual loss"
    SLOT = "perceptual"
    INPUTS = {"weight": Port("weight", float, minimum=0.0,
                             doc="The prediction is turned into an image estimate, estimate and true image are noised again at a random timestep, "
                                 "and the frozen base network (the adapter switched off) compares them by its middle-block features. Added to the "
                                 "loss with this weight; the reported loss stays the plain one and the term is reported as loss_perceptual. Needs an "
                                 "adapter with eps prediction, no graph; costs about half a forward and backward more per step.")}

    def make(self, inp: Inputs) -> ModelBound:
        return _Perceptual(inp.weight)


class AlignedInitAddon(Addon):
    DISPLAY_NAME = "Gradient-aligned start"
    SLOT = "initializer"
    INPUTS = {"batches": Port("batches", int, default=8, minimum=1,
                              doc="Before the first step the adapter's down-projection factors (A) are set to the main directions of the loss gradient "
                                  "measured on the first N batches (two passes over them, no update; B stays zero, so the model is unchanged). These "
                                  "batches are consumed from the data stream, so training starts N batches in (the region ladder too). "
                                  "LoRA only, a fresh adapter, plain optimizer, no graph.")}

    def make(self, inp: Inputs) -> ModelBound:
        return _AlignedStart(inp.batches)


class _Trend(ModelBound):
    def __init__(self, **options: Any):
        self.options = options

    def attach(self, model: TrainableDenoiser, batches: Any) -> TrendTracker:
        return TrendTracker(**self.options)


class TrendWeightingAddon(Addon):
    DISPLAY_NAME = "Trend weighting"
    SLOT = "region_weights"
    INPUTS = {
        "boost": Port("boost", float, default=0.5, minimum=0.0,
                      doc="A region whose part of the timestep range is doing better than usual gets weight 1 + boost * (how much better, in typical successes). "
                          "0 changes nothing. Applied after each region's gradient is scaled to unit length (the `equal` policy), so it changes the direction "
                          "and, by the average weight, the length of the update."),
        "mode": Port("mode", str, required=False, default="trend", choices=MODES,
                     doc="trend: the loss of the region's bins has recently been falling (fast average below slow). current: the region's own loss is "
                         "below the slow average of its bins (noisier: a loss is mostly the draw of image and noise)."),
        "penalty": Port("penalty", float, required=False, default=0.0, minimum=0.0,
                        doc="Lowers the weight (to at least 0.25) of a region doing worse than usual the same way. 0: nothing is taken away."),
        "bins": Port("bins", int, required=False, default=12, minimum=2, advanced=True,
                     doc="Parts the timestep range is cut into; a sample counts for the two nearest in proportion to its closeness."),
        "window": Port("window", int, required=False, default=300, minimum=2, unit="steps", advanced=True, doc="Memory of the slow average."),
        "recent": Port("recent", int, required=False, default=60, minimum=1, unit="steps", advanced=True, doc="Memory of the fast average."),
        "limit": Port("limit", float, required=False, default=3.0, minimum=0.1, advanced=True, doc="Most typical successes that count."),
    }

    def make(self, inp: Inputs) -> ModelBound:
        return _Trend(**{k: inp[k] for k in ("boost", "mode", "penalty", "bins", "window", "recent", "limit")})


class RegionPolicy(ModelBound):
    """What the trainer's ``gradient_policy`` slot holds: how the regions of a batch are reconciled, and how often they run alone."""

    @abstractmethod
    def calibrate_every(self, batches: Any) -> int: ...


class _Policy(RegionPolicy):
    def __init__(self, kind: str, normalize: bool, floor: float, calibrate_every: int):
        self.kind, self.normalize, self.floor, self._calibrate_every = kind, normalize, floor, calibrate_every

    def attach(self, model: TrainableDenoiser, batches: Any) -> RegionalUpdate:
        if batches.noiser.max_regions < 2:
            raise ValueError(f"gradient policy {self.kind!r} reconciles regions: set the noiser's regions to 2 or more")
        policy = make_policy(self.kind, self.floor, int(getattr(batches, "seed", 0)))
        return RegionalUpdate(policy, self.normalize or self.kind == "equal")

    def calibrate_every(self, batches: Any) -> int:
        noiser = batches.noiser
        if self._calibrate_every and (self.kind != "equal" or noiser.max_regions != 3 or noiser.policy.layout != "strata"):
            raise ValueError("calibrating needs gradient policy equal and the noiser's regions 3 with the strata layout")
        return self._calibrate_every


class GradientPolicyAddon(Addon):
    DISPLAY_NAME = "Gradient policy"
    SLOT = "gradient_policy"
    INPUTS = {
        "policy": Port("policy", str, default="equal", choices=("equal", "project", "common"),
                     doc="How the regions of a batch (see the noiser's `regions`) are reconciled. equal: each region's gradient is scaled to unit length, "
                         "then averaged, so every region counts the same whatever its loss weight. project: a region's gradient loses the part that points "
                         "against another region's. common: the shortest vector among the regions' gradients, which lowers every region's loss to first order. "
                         "The last two run each region's backward alone (more memory-light but slower) and need the plain optimizer, no graph. "
                         "Without this addon the batch is one loss (the plain mean)."),
        "normalize": Port("normalize", bool, required=False, default=True,
                          doc="Scale each region's gradient to unit length before combining, so heavily down-weighted regions count as much as the rest."),
        "floor": Port("floor", float, required=False, default=0.0, minimum=0.0, maximum=1.0, visible_when=("policy", "common"),
                      doc="Skip the update when the shared direction keeps less than this share of the average squared gradient norm "
                          "(1 = regions identical, 1 / regions = unrelated, 0 = they cancel). 0 never skips."),
        "calibrate_every": Port("calibrate_every", int, required=False, default=0, minimum=0, visible_when=("policy", "equal"),
                                doc="0: every step runs each region alone (one forward and backward per region). N: only every Nth step does, and measures each "
                                    "region's gradient norm; the steps between run the regions as one batch (one forward and backward), each region's loss weighted "
                                    "by the inverse of its measured norm. Needs `--time-balance gradnorm`, 3 regions with the `strata` layout."),
    }

    def make(self, inp: Inputs) -> RegionPolicy:
        return _Policy(inp.policy, inp.normalize, inp.floor, inp.calibrate_every)
