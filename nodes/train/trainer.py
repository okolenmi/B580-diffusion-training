"""The trainer and its trigger."""

from __future__ import annotations

import contextlib
import time
from dataclasses import replace
from typing import Any

import torch

from data.batcher import Batcher
from data.conditioning_cache import DEFAULT_CACHE_MB
from data.order import BatchOrder
from data.scores import Strengths
from engine.caches import CacheManager, CacheRun, CaptionCache, TrainerBudget, host_room_mb
from engine.conditioner import Conditioner
from engine.adapter_build import AdapterBuilder
from engine.adapter_plan import AdapterInit, AdapterPlan
from hardware.accelerator import Accelerator, resolve_dtype, seeded
from hardware.env import cache_capacity_note
from engine.handles import TrainableDenoiser
from engine.optim.handle import FusedOptimizer, Optimizer
from engine.optim.spec import OptimizerSpec
from engine.runtime.checkpoint_choice import BlockPlacement, CheckpointChoice, CheckpointShare
from engine.runtime.profiler import BlockProfiler
from engine.session import TrainingSession
from engine.step.alignment import GradientAlignment
from engine.step.balance import TimeBalance
from engine.step.ema import EmaSpec
from engine.step.graphed import GraphedCompute
from engine.step.loss import LossWeighting
from engine.step.probe import TimeProbe
from engine.step.schedule import LRSchedule
from engine.step.trainer import Trainer
from families.api.parts import AdapterWeights, DenoiserPart
from graph import AddonSlot, Completion, EventIn, EventOut, Group, Inputs, Port
from graph.modules import ActionModule, DisplayModule, Series
from graph.events import CheckpointDue, RunOpening, RunStarted, SaveRequested, StepFinished
from graph.settings import AUTO
from nodes.base import EngineNode
from nodes.datasets import datasets_of
from .addons import GradientPolicyAddon, TrainerPartAddon, TrainerSetup


class DiffusionTrainerNode(EngineNode):
    DISPLAY_NAME = "Diffusion Trainer"
    CATEGORY = "Training"
    READS_SETTINGS = ("device.default", "precision.denoiser", "runtime.profile", "perf.dir", "perf.ceilings", "perf.warmup_steps", "perf.steps", "perf.modules", "perf.trace", "perf.provenance", "seed.base", "conditioning.prewarm", "conditioning.cache_mb", "memory.ram_max_mb")
    GROUPS = (Group("loop", "Loop"), Group("speed", "Speed", collapsed=True), Group("diagnostics", "Diagnostics", collapsed=True, advanced=True))
    ADDON_SLOTS = (AddonSlot("perceptual", TrainerPartAddon, doc="An extra loss term from the base network's features."),
                   AddonSlot("budget", TrainerBudget, doc="Memory limits of this trainer alone (Trainer Budget)."),
                   AddonSlot("caches", CacheManager, doc="The caches and the room they share (Cache Manager)."),
                   AddonSlot("order", BatchOrder, doc="The order the batches are served in and where the run starts (Batch Order)."),
                   AddonSlot("initializer", TrainerPartAddon, doc="Sets the adapter's starting point from the first batches."),
                   AddonSlot("warmup", TrainerPartAddon, doc="The ramp at the start of the run; as a scout it only looks for directions and the adapter starts over where it ends."),
                   AddonSlot("gradient_policy", GradientPolicyAddon, doc="How the regions of a batch are reconciled (the plain mean without it)."),
                   AddonSlot("cleaner", TrainerPartAddon, doc="Finds the useful part of a trained adapter, keeps it and clears the rest."),
                   AddonSlot("anchor", TrainerPartAddon, doc="Keeps the adapter from changing the model's predictions under prompts unrelated to the dataset."),
                   AddonSlot("region_weights", TrainerPartAddon, doc="Weights the regions of a step by how their part of the timestep range is doing."))
    MEMORY_FIELDS = ("accumulation", "graph", "graph_attention", "fused_geglu", "tune_checkpointing")
    INPUTS = {
        "batches": Port("batches", Batcher),
        "model": Port("model", AdapterPlan, doc="The model to train: a denoiser with the adapter described by Inject Adapter. The trainer builds its own copy, "
                                                "so one plan may feed several trainers."),
        "conditioner": Port("conditioner", Conditioner),
        "optimizer": Port("optimizer", OptimizerSpec),
        "ema": Port("ema", EmaSpec, required=False, doc="Weight averages to keep while training; Save Adapter writes a file for each."),
        "schedule": Port("schedule", LRSchedule),
        "weighting": Port("weighting", LossWeighting),
        "strengths": Port("strengths", Strengths, required=False,
                          doc="From Score Strength: each image trains with the adapter at the strength its score asks for (the adapter's output is multiplied per image, so the "
                              "weights are scaled for that image only). The saved adapter holds the weights at strength 1; generate an image at the strength its score maps to. "
                              "Needs no graph."),
        "balance": Port("balance", TimeBalance, required=False, doc="Weights the loss by how each third of the timestep range is doing."),
        "steps": Port("steps", int, required=False, default=1000, minimum=0, group="loop",
                      doc="Optimizer steps. 0 means no step limit (set epochs). With both set, the run ends at whichever comes first."),
        "epochs": Port("epochs", int, required=False, default=0, minimum=0, group="loop",
                       doc="Passes over the data (an epoch is the batcher's batches; with accumulation, steps are batches / accumulation). "
                           "0 means no epoch limit. With both set, the run ends at whichever comes first."),
        "accumulation": Port("accumulation", int, required=False, default=1, minimum=1, group="loop",
                             doc="Batches per optimizer step; their gradients average."),
        "start_step": Port("start_step", int, required=False, default=0, minimum=0, group="loop",
                           doc="Step to start from when resuming (the schedule and the logs continue from it)."),
        "tune_checkpointing": Port("tune_checkpointing", bool, required=False, default=False, group="speed",
                                   doc="Before step 1, measure what the card allows and recompute fewer transformer blocks in backward "
                                       "(faster steps) as long as the largest batch still fits the memory budget."),
        "checkpoint_by": Port("checkpoint_by", str, required=False, default="share", choices=("share", "measured"), group="speed",
                              visible_when=("tune_checkpointing", True),
                              doc="How blocks are picked. share: an even share of the transformer blocks (residual blocks always recompute). "
                                  "measured: the step times each block's recompute and counts its activation memory, then keeps the blocks "
                                  "that save the most time per megabyte, residual blocks included, as far as the largest batch fits."),
        "probe_every": Port("probe_every", int, required=False, default=0, minimum=0, group="diagnostics",
                            doc="Every N steps, measure whether the adapter makes any third of the timestep range worse than the "
                                "frozen model on fixed training samples (probe_rel_t_*: above 1 is worse; 0 = off). Costs a few "
                                "batch-1 forwards each time."),
        "probe_alignment": Port("probe_alignment", bool, required=False, default=False, group="diagnostics",
                                doc="With the probe: also measure whether the timestep thirds pull the adapter the same way "
                                    "(gc_*: gradient norm share, cosines between thirds, cosine with the sum, split-half noise floor). "
                                    "Costs a backward per probe point at every probe."),
        "probe_items": Port("probe_items", int, required=False, default=2, minimum=1, group="diagnostics",
                            doc="Training samples the probe keeps (the first ones seen)."),
        "probe_points": Port("probe_points", int, required=False, default=2, minimum=1, group="diagnostics",
                             doc="Fixed timesteps per third of the range."),
        "graph": Port("graph", bool, required=False, default=False, group="speed",
                      doc="Replay forward and backward from a captured device graph once a shape has been seen a few times: "
                          "about twice as fast per step where the step is bound by kernel launches. Costs memory for the graph "
                          "(shared by the shapes) and needs no dropout, no gate and no fused optimizer. Shapes that cannot be "
                          "captured keep running eagerly."),
        "graph_attention": Port("graph_attention", str, required=False, default="triton", choices=("math", "math_bf16", "chunked_bf16", "triton"), group="speed",
                                visible_when=("graph", True),
                                doc="The attention a captured graph runs (the default fast kernel cannot be captured). triton (default): the fused kernel from xpu-kernels, capturable and about as fast as the default one; chunked_bf16 where it cannot run (the log says which). math: the stock math backend (fp32 products, exact). "
                                    "math_bf16: the same with bf16 products. chunked_bf16: bf16 products over blocks of query rows, probabilities recomputed in backward "
                                    "(no score matrix kept). The bf16 modes round the scores before the softmax; compare the loss with math over a few hundred steps."),
        "fused_geglu": Port("fused_geglu", bool, required=False, default=True, group="speed",
                            doc="Run the feed-forward activation (split, gelu, multiply, and their gradient) as one kernel pass each way, from the "
                                "xpu-kernels package. The kernel checks itself against the eager chain first and stays off, with a warning, if it differs."),
        "graph_shapes": Port("graph_shapes", int, required=False, default=8, minimum=1, group="speed", visible_when=("graph", True),
                             doc="Most shapes that get a graph; the rest run eagerly."),
        "timing": Port("timing", bool, required=False, default=False, group="diagnostics",
                       doc="Measure each phase of the step (synchronizes the device, so it slows training slightly)."),
    }
    OUTPUTS = {
        "session": Port("session", TrainingSession, doc="The run while it lives: what Save Adapter, Training Samples and Resume Saver attach to."),
        "model": Port("model", AdapterPlan, when="final", doc="The model as it is after training (or after stopping): the plan again, starting from the trained adapter, "
                                                               "so another Trainer can continue it with other settings."),
        "denoiser": Port("denoiser", DenoiserPart, when="final", doc="The stage after training, as a denoiser part: the part the run started from with the trained adapter added to "
                                                        "its changes. A Sampler loads it like any part, so the trained adapter can be tried without saving a file."),
        "adapter": Port("adapter", AdapterWeights, when="final", doc="What was trained, alone: a snapshot of the adapter as it was when training ended."),
        "adapters": Port("adapters", list, when="final", doc="Every adapter of the stage after training, in the order they apply: those the part already carried, then the trained one."),
    }
    # Every key is one of the step's metrics (engine/step/trainer.py); a key a step does not carry is a gap in the chart.
    MODULES = (
        DisplayModule("progress", "progress", "Progress", value_key="step", total_key="total", doc="Optimizer step out of the run's total."),
        DisplayModule("loss", "chart", "Loss", scale="symlog", size=(12, 7), group="loss",
                      series=(Series("loss", "loss", "#6c8cff"), Series("loss_t_low", "t low", "#4caf50"), Series("loss_t_mid", "t mid", "#ffb300"),
                              Series("loss_t_high", "t high", "#ff5252")),
                      doc="Training loss and the loss over the low, mid and high third of the timestep range (a third no sample hit is a gap)."),
        DisplayModule("lr", "chart", "Learning rate", series=(Series("lr", "lr", "#ab47bc"),), group="loss"),
        DisplayModule("speed", "chart", "Step time", size=(6, 4), group="speed", series=(Series("step_ms", "step", "#cfd8dc", "ms"),),
                      doc="Wall time of one optimizer step."),
        DisplayModule("memory", "chart", "Device memory", size=(12, 6), group="memory",
                      series=(Series("device_mb", "in use", "#6c8cff", "MB"), Series("step_peak_mb", "step peak", "#ff9800", "MB"),
                              Series("reserved_mb", "reserved", "#4caf50", "MB")),
                      doc="What the step used on the device, its peak inside the step, and what the allocator holds."),
        DisplayModule("loss_now", "scalar", "Loss (latest)", series=(Series("loss", "loss", "#6c8cff"),)),
        DisplayModule("loss_by_t", "bars", "Loss by timestep", size=(6, 3), group="loss",
                      series=(Series("loss_t_low", "t low", "#4caf50"), Series("loss_t_mid", "t mid", "#ffb300"), Series("loss_t_high", "t high", "#ff5252"))),
        DisplayModule("timing", "chart", "Step phases", size=(12, 5), pattern="*_ms", exclude=("step_ms",), group="speed", on_by_default=False,
                      doc="Milliseconds per phase of the step (present with `timing` on)."),
        DisplayModule("status", "line", "Status", value_key="status", doc="What the trainer is doing, in one sentence."),
        DisplayModule("result", "result", "Result", series=(Series("step", "steps done"), Series("total", "of"), Series("loss", "last loss")),
                      doc="Where training got to: the latest step, the planned total and the last loss."),
    )
    EVENTS_IN = {"save_now": EventIn(SaveRequested, handler="on_save_now", label="Save now",
                                     doc="Ask for a checkpoint after the current step (a page's \"Save now\" button sends it).")}
    EVENTS_OUT = {"step_finished": EventOut(StepFinished, doc="After every optimizer step."),
                  "ended": EventOut(CheckpointDue, doc="Once when training ends, finished or stopped: wire it to a saver for the final file."),
                  "checkpoint": EventOut(CheckpointDue, doc="A checkpoint a person asked for while training: a Save Adapter in the graph writes it."),
                  "opening": EventOut(RunOpening, doc="Once, first thing in the run, before anything touches the model: where saved state is put back."),
                  "started": EventOut(RunStarted, doc="Once, when the preparation is done and the first step is next: the model as the run starts.")}
    ACTIONS = (ActionModule("save_now", "Save now", "save_now", needs=CheckpointDue, needs_label="a Save Adapter node",
                            doc="Write the adapter as it is after the current step, without waiting for the next scheduled save."),)

    def _step_finished(self, event: StepFinished) -> None:
        """The event for wired nodes, and the flat per-step report the monitor boards draw (`step`, `total`, then the metrics).
        Commands a page posted meanwhile are delivered here, between two steps, where the weights are consistent."""
        self._step = event.step
        self._session.after_step(event.step)
        rate = event.metrics.get("step_ms")
        status = f"Training · step {event.step} of {event.total}" + (f" · {rate / 1000:.1f} s/step" if isinstance(rate, (int, float)) else "")
        self.show({"step": event.step, "total": event.total, **event.metrics, "status": status})
        self.emit("step_finished", event)
        if self.context.events is not None:
            self.context.events.drain()

    def on_save_now(self, event: SaveRequested, ctx) -> None:
        self.emit("checkpoint", CheckpointDue(self._step, event.reason))

    def make(self, inp: Inputs) -> dict[str, Any]:
        self._step = 0
        self.show_status("Preparing: loading data and building the step", inp.start_step)
        self.listen_now()
        self._plan = plan = inp.model
        self._session = session = self._open_session(plan, inp)
        model, optimizer = session.trainee, session.optimizer
        if inp.strengths is not None:
            model.info = {**model.info, "strength": inp.strengths.summary()}
        accelerator = Accelerator(model.device)
        self._warn_slow_int8(model, inp)
        self._enable_speed_options(model, inp)
        residency = self.machine.residency
        budget = self._budget = self.addons.one("budget") or TrainerBudget()
        if residency is not None:
            residency.ensure_started()
            residency.cap.narrow(budget.vram_mb)
            self._claim_memory(residency, model, optimizer)
        checkpointing = self._checkpoint_choice(residency, model, accelerator, inp)
        weighting = self._weighting(inp)
        graph = self._graph_factory(inp, model, optimizer, accelerator, residency) if inp.graph else None
        if order := self.addons.one("order"):
            inp.batches.follow(order)
        total = self._total_steps(inp)
        schedule = inp.schedule.fitted(total)
        setup = TrainerSetup(model, inp.batches, inp.conditioner, optimizer, session.ema, inp.accumulation, self.resolve_seed())
        warmup = self._part("warmup", setup)
        for note in [*schedule.notes(total), *(warmup.notes(schedule.value(warmup.steps)) if warmup is not None else [])]:
            self.warn(note)
        # Reported, not warned: a low mean against the peak is what a cosine decay (or a scout warmup) is for, and a warning
        # would fire on every such run. The numbers are on the schedule stream for whoever wants them.
        self.note("schedule", **schedule.summary(total, warmup))
        self.note("notes", cache_capacity_note())
        inp.conditioner.require(inp.batches.latents.samples)
        ceiling = self.context.settings.get("memory.ram_max_mb")
        arriving = self._caches(budget).open(CacheRun(inp.conditioner, inp.batches, lambda name: datasets_of(self.context).caches(name),
                                                      self.context.task, self.note),
                                             budget.ram_mb, host_room_mb(None if ceiling in (None, AUTO) else float(ceiling)))
        trainer = Trainer(batches=inp.batches, denoiser=model.denoiser, conditioner=inp.conditioner,
                          optimizer=optimizer, schedule=schedule, weighting=weighting,
                          steps=total, accumulation=inp.accumulation, device=model.device,
                          gate=model.gate, gate_window=model.gate_window, strengths=inp.strengths,
                          emit=self._step_finished, should_stop=self.context.should_cancel,
                          synchronize=accelerator.synchronize,
                          timed=bool(inp.timing or self.context.settings.get("runtime.profile")),
                          residency=residency, checkpointing=checkpointing, balance=inp.balance,
                          probe=self._time_probe(model, inp), task=self.context.task, graph=graph,
                          plan_chunks=getattr(getattr(self.context.runtime, "determinism", None), "plans_chunks", True),
                          perf=self._perf_session(model, accelerator), regional=self._part("gradient_policy", setup),
                          perceptual=self._part("perceptual", setup), calibrate_every=self._calibrate_every(setup),
                          initializer=self._part("initializer", setup), trend=self._part("region_weights", setup),
                          anchor=self._part("anchor", setup), cleaner=self._part("cleaner", setup),
                          warmup=warmup, arriving=arriving,
                          say=lambda message: self.note("notes", message),
                          started=lambda: self.emit("started", RunStarted(inp.start_step)),
                          opening=lambda: self.emit("opening", RunOpening(inp.start_step)),
                          warn=self.warn)
        self._trainer, self._inp = trainer, inp
        return {"session": session}

    def _open_session(self, plan: AdapterPlan, inp: Inputs) -> TrainingSession:
        part = plan.part
        dtype = resolve_dtype(self.machine.precision(part.dtype, "precision.denoiser"), torch.bfloat16)
        builder = AdapterBuilder(self.family(part.family_id), self.device, dtype, lambda: self.context.env.service("models"), self.context.task,
                                 self.note, self.error)
        # The adapter's starting factors are drawn from the global generator: unseeded, every run would start from another adapter.
        with seeded(self.device, self.resolve_seed()):
            return TrainingSession.open(plan, builder, inp.optimizer, inp.ema)

    def run(self) -> dict[str, Any]:
        session, trainer, inp = self._session, self._trainer, self._inp
        model = session.trainee
        start = inp.start_step
        self._step = start
        try:
            # Dropout draws from the global generator too, and a warm process carries its state over from the run before.
            with seeded(self.device, self.resolve_seed()), self._attention_for_determinism(model, inp):
                result = trainer.run(start)
        finally:
            if self.machine.residency is not None and self._budget.vram_mb is not None:
                self.machine.residency.cap.narrow(None)
        if done := trainer.summaries():
            model.info = {**model.info, **done}
        final = start + result.steps_done
        self.show_status(f"{'Stopped' if result.stopped else 'Finished'} at step {final} of {result.total}", final)
        self.emit("ended", CheckpointDue(final, "stopped" if result.stopped else "finished"))
        if result.stopped:
            self.report_completion(Completion.unfinished_at(start + result.steps_done, result.total))
        denoiser, adapter = session.stage_after(final)
        return {"model": replace(self._plan, init=AdapterInit(weights=adapter)), "denoiser": denoiser, "adapter": adapter, "adapters": list(denoiser.merges)}

    def _caches(self, budget: TrainerBudget) -> CacheManager:
        """The wired Cache Manager, or the usual one: the captions, at the size the settings give within the trainer's budget."""
        if manager := self.addons.one("caches"):
            return manager
        size = self.context.settings.get("conditioning.cache_mb")
        size = DEFAULT_CACHE_MB if size in (None, AUTO) else float(size)
        return CacheManager([CaptionCache(size if budget.ram_mb is None else min(size, budget.ram_mb),
                                          ahead=bool(self.context.settings.get("conditioning.prewarm")))])

    def _part(self, slot: str, setup: TrainerSetup) -> Any:
        """What the addon in ``slot`` adds to the step, or None without one."""
        addon = self.addons.one(slot)
        return addon.part(setup) if addon is not None else None

    def _calibrate_every(self, setup: TrainerSetup) -> int:
        policy = self.addons.one("gradient_policy")
        return policy.calibrate_every(setup) if policy is not None else 0

    def _weighting(self, inp: Inputs) -> LossWeighting:
        """The wired weighting for what the Noiser's objective has the network predict."""
        with self.refusing():
            return inp.weighting.for_prediction(inp.batches.noiser.objective.prediction)

    def _attention_for_determinism(self, model: TrainableDenoiser, inp: Inputs):
        """Deterministic kernels leave the stock attention for one that materialises the whole score matrix, which does not
        fit at large sizes; blockwise attention is deterministic and keeps the memory low. A graph run picks its own."""
        determinism = getattr(self.context.runtime, "determinism", None)
        scopes = model.denoiser.attention_scopes()
        if not (getattr(determinism, "enabled", False) and not inp.graph and "chunked_bf16" in scopes):
            return contextlib.nullcontext()
        self.warn("deterministic mode: attention runs blockwise with bf16 scores (the stock kernel's deterministic form needs far more memory)")
        return scopes["chunked_bf16"]()

    def _warn_slow_int8(self, model: TrainableDenoiser, inp: Inputs) -> None:
        if (model.info or {}).get("base_precision") == "int8" and not inp.graph:
            self.warn("an int8 base launches about twice the kernels per layer: measured about 37% slower than native "
                      "per eager step, about 10% with graph replay (it saves about 2 GB)")

    def _enable_speed_options(self, model: TrainableDenoiser, inp: Inputs) -> None:
        """Switch on what the model family offers for speed; an option the family lacks stays off, with a warning."""
        if inp.fused_geglu:
            reason = model.denoiser.enable_fused_geglu(model.device)
            if reason:
                self.warn(f"fused_geglu stays off: {reason}")

    @staticmethod
    def _claim_memory(residency, model: TrainableDenoiser, optimizer: Optimizer) -> None:
        """Everything that stays on the device for the whole run is claimed first, then the cache is handed back once."""
        residency.claim("model", model, rank=10, pinned=True, lendable=True,
                        purpose="frozen weights, adapter factors and whatever else the denoiser keeps")
        residency.claim("optimizer", optimizer, rank=1, purpose="optimizer state (moments), one set per adapter factor")
        residency.claim("gradients", optimizer.hold_grads(), pinned=True,
                        purpose="adapter gradients, allocated once and zeroed in place so no step allocates between them")
        residency.settle()
        residency.start()

    @staticmethod
    def _checkpoint_choice(residency, model: TrainableDenoiser, accelerator: Accelerator, inp: Inputs) -> CheckpointChoice | None:
        """Who picks which blocks recompute in backward, or None to keep what the model was built with."""
        if not (inp.tune_checkpointing and residency is not None and model.checkpointer is not None):
            return None
        if inp.checkpoint_by == "measured":
            profiler = BlockProfiler(model.checkpointer, model.checkpoint_blocks(),
                                     lambda: accelerator.memory().get("allocated", 0.0), accelerator.synchronize)
            return BlockPlacement(residency.planner, model, profiler)
        return CheckpointShare(residency.planner, model)

    @staticmethod
    def _time_probe(model: TrainableDenoiser, inp: Inputs) -> TimeProbe | None:
        if not inp.probe_every:
            return None
        batches: Batcher = inp.batches
        alignment = GradientAlignment(model.adapted.trainable_parameters, model.denoiser.module) if inp.probe_alignment else None
        return TimeProbe(denoiser=model.denoiser, conditioner=inp.conditioner.unblended, gate=model.gate,
                         noiser=batches.noiser, item_of=batches.clean_item, device=model.device, every=inp.probe_every,
                         items=inp.probe_items, points=inp.probe_points, seed=batches.seed, alignment=alignment)

    def _perf_session(self, model: TrainableDenoiser, accelerator: Accelerator):
        settings = self.context.settings
        folder = settings.get("perf.dir")
        if not folder:
            return None
        from perf.session import PerfSession  # only a profiling run pays for the import
        return PerfSession(model.denoiser.module(), str(model.device), folder, warmup=int(settings.get("perf.warmup_steps")),
                           steps=int(settings.get("perf.steps")), modules=bool(settings.get("perf.modules")),
                           trace=bool(settings.get("perf.trace")), provenance=bool(settings.get("perf.provenance")), ceilings_path=settings.get("perf.ceilings") or None, say=lambda text: self.note("perf", text),
                           meta={"base_precision": (model.info or {}).get("base_precision", "native")})

    def _total_steps(self, inp: Inputs) -> int:
        """Optimizer steps of the run: the step limit, the epoch limit (batches per epoch / accumulation), whichever is smaller."""
        limits = []
        if inp.steps:
            limits.append(inp.steps)
        if inp.epochs:
            limits.append(max(1, inp.batches.batches_in(inp.epochs) // inp.accumulation))
        if not limits:
            raise self.error("set steps or epochs")
        return min(limits)

    def _graph_factory(self, inp: Inputs, model: TrainableDenoiser, optimizer: Optimizer, accelerator: Accelerator, residency):
        """What the Trainer calls with the eager phases to get the phase that replays a captured graph; refuses the
        configurations a replay would silently get wrong."""
        GraphedCompute.refuse_unless_capturable(model, optimizer, isinstance(optimizer, FusedOptimizer))
        xpu = getattr(torch, "xpu", None)
        capturable = accelerator.device.split(":")[0] == "xpu" and hasattr(xpu, "XPUGraph")
        if not capturable:
            self.note("graph", active=False, why="this device cannot capture graphs")
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # The default kernel (flash) uses work-group scratch memory, which graph capture does not support; the memory-efficient
        # backend is not implemented on XPU and would only warn and fall back to this one.
        scopes = model.denoiser.attention_scopes()
        mode = inp.graph_attention
        if mode != "math" and mode not in scopes:
            raise self.error(f"this model has no graph attention mode {mode!r}")
        if mode == "triton":
            why = model.denoiser.attention_status(mode, accelerator.device)
            self.note("graph", "graph attention: the fused kernel" if not why else f"graph attention: chunked_bf16 instead of the fused kernel, because {why}")
        attentions = [scopes.get(mode) or (lambda: sdpa_kernel(SDPBackend.MATH))]
        limit = inp.graph_shapes
        counts = inp.batches.shape_counts()
        wanted = frozenset(shape for shape, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:limit])  # the shapes most steps use
        return lambda eager: GraphedCompute(wanted=wanted, eager=eager, optimizer=optimizer,
                                            graph_api=xpu if capturable else None, synchronize=accelerator.synchronize,
                                            max_graphs=limit, attentions=attentions, clock=time.perf_counter,
                                            fits=residency.graph_fits if residency is not None else None,
                                            captured=residency.fix_addresses if residency is not None else None,
                                            used=lambda: accelerator.memory().get("device_used", 0.0),
                                            say=lambda text: self.note("graph", text))
