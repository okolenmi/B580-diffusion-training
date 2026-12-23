"""The training loop: optimizer steps made of ``accumulation`` micro-steps."""

from __future__ import annotations

import contextlib
import gc
import time
from dataclasses import dataclass
from contextlib import AbstractContextManager
from collections.abc import Callable, Iterable

import torch

from graph.events import StepFinished
from ..optim.handle import FusedOptimizer, Optimizer
from hardware.errors import is_out_of_memory

from ..runtime.memory import MemoryBudgetExceeded
from ..runtime.planner import chunk_sizes
from ..runtime.thrash import PrimitiveCacheMonitor
from .memory_probe import MemoryProbe
from .loss import LossWeighting, thirds_of_range
from .anchor import AnchorLoss
from .cleaner import LoraCleaner
from .perceptual import SelfPerceptualLoss
from .regional import RegionalUpdate
from .regional_window import RegionalWindow
from .phases import (Backward, EncodeConditioning, FetchBatch, Forward, Loss, Pipeline, PrepareInputs, StepPhase, Timed)
from .schedule import LRSchedule
from .warmup import Warmup
from .state import StepState, split_batch


@dataclass
class RunResult:
    steps_done: int
    total: int
    last_loss: float | None
    stopped: bool = False


class Trainer:
    """Runs optimizer steps over a batch source. Everything it needs arrives in the constructor; it owns none of it.

    ``emit`` receives a ``StepFinished`` after every optimizer step; ``should_stop`` is polled between steps, so
    stopping always leaves the adapters at a step boundary. ``opening`` is called once, before anything touches the model (saved state goes back here); ``started`` once, after the preparation and before the first step.

    With a memory controller the run starts with a probe (a sample and a few samples of the largest shape, gradients dropped)
    so the memory a batch needs is known before the first step, and every batch the controller predicts will not fit runs as
    chunks whose gradients add up to the whole batch's. A step that runs out of memory anyway is run again once, in
    twice as many chunks, after the memory it held is given back, as long as no update has been applied yet (a fused
    optimizer applies updates during the backward, so it reports whether one has landed).
    """

    OOM_RETRIES = 1

    def __init__(self, *, batches: Iterable[dict], denoiser, conditioner, optimizer: Optimizer, schedule: LRSchedule,
                 weighting: LossWeighting, steps: int, accumulation: int = 1, device="cpu", gate=None,
                 gate_window=None, strengths=None, emit: Callable[[StepFinished], None] | None = None,
                 should_stop: Callable[[], bool] | None = None, synchronize: Callable[[], None] | None = None,
                 timed: bool = False, residency=None, checkpointing=None, balance=None, probe=None, task: Callable[[str], AbstractContextManager] | None = None,
                 graph: Callable[[list[StepPhase]], StepPhase] | None = None,
                 warn: Callable[[str], None] | None = None, plan_chunks: bool = True, perf=None, regional: RegionalUpdate | None = None,
                 perceptual: SelfPerceptualLoss | None = None, calibrate_every: int = 0, initializer=None, trend=None, anchor: AnchorLoss | None = None, cleaner: LoraCleaner | None = None, warmup: Warmup | None = None, say=None,
                 started: Callable[[], None] | None = None, opening: Callable[[], None] | None = None):
        if accumulation < 1 or steps < 0:
            raise ValueError("steps must not be negative and accumulation must be at least 1")
        self.optimizer, self.schedule, self.steps, self.accumulation = optimizer, schedule, steps, accumulation
        self.device, self.emit, self.should_stop, self.residency = device, emit, should_stop, residency
        self._balance, self._plan_chunks = balance, plan_chunks
        self._perf = perf  # duck-typed: step(n) context manager, observe(metrics), close(); the engine does not know the profiler
        if strengths is not None and (gate is None or graph is not None):
            raise ValueError("per-image strengths change the adapter's scale with every batch: they need an adapter with a gate and no graph replay")
        if regional is not None and (isinstance(optimizer, FusedOptimizer) or graph is not None):
            raise ValueError("a gradient policy reads each region's gradient before the update: it needs the plain optimizer (not fused) and no graph replay")
        if calibrate_every and (regional is None or balance is None or not balance.wants_gradient_norm):
            raise ValueError("calibrating the regions' weights needs a gradient policy and the gradnorm time balance")
        if trend is not None and (regional is None or not regional.streams(1)):
            raise ValueError("trend weights are applied to the normalised regions of the plain average: they need the `equal` gradient policy")
        self._regional = None if regional is None else RegionalWindow(regional, optimizer, device, self._region_pass, balance, calibrate_every, trend)
        if initializer is not None and (graph is not None or isinstance(optimizer, FusedOptimizer)):
            raise ValueError("the gradient-aligned initialisation measures gradients before the first update: it needs the plain optimizer (not fused) and no graph replay")
        self._initializer, self.init_summary = initializer, {}
        self._warn, self._cache_monitor = warn, PrimitiveCacheMonitor()
        self._time_probe = probe
        self._task = task or (lambda title: contextlib.nullcontext())
        self._fused = isinstance(optimizer, FusedOptimizer)
        self._batches = batches
        self._fetch = FetchBatch(batches)
        if perceptual is not None and graph is not None:
            raise ValueError("the self-perceptual loss runs a second network pass: it needs no graph replay")
        if anchor is not None and (graph is not None or isinstance(optimizer, FusedOptimizer)):
            raise ValueError("the anchor loss runs a second network pass and backward after the main one: it needs the plain optimizer (not fused) and no graph replay")
        if cleaner is not None and (graph is not None or isinstance(optimizer, FusedOptimizer)):
            raise ValueError("the LoRA cleaner trains gates through the normal step and keeps weights fixed after each update: it needs the plain optimizer (not fused) and no graph replay")
        self._cleaner, self.clean_summary, self._say = cleaner, {}, say
        self.warmup = warmup
        self._restart, self.restart_summary = (warmup.scout if warmup is not None else None), {}
        self._check_restart(cleaner, steps)
        self._started = started
        self._opening = opening
        self._perceptual, self._anchor = perceptual, anchor
        compute: list[StepPhase] = [Forward(denoiser), Loss(weighting, balance), *([perceptual] if perceptual else []), Backward(accumulation), *([anchor] if anchor else [])]
        self.graphed = graph(compute) if graph is not None else None  # replaces the three phases above, which it falls back to
        phases = [PrepareInputs(gate, gate_window, strengths), EncodeConditioning(conditioner), *([self.graphed] if self.graphed else compute)]
        fetch = self._fetch
        if timed:
            phases = [Timed(p, synchronize or (lambda: None)) for p in phases]
            fetch = Timed(fetch, synchronize or (lambda: None))
        self._fetch_phase = fetch
        self.pipeline = Pipeline(phases)
        self._memory_probe = MemoryProbe(residency, optimizer, self.pipeline, batches, self._fetch, device, self._task, checkpointing, splits=plan_chunks, per_region=regional is not None)

    def run(self, start: int = 0) -> RunResult:
        if self._opening is not None:
            self._opening()
        if self.steps:
            self._memory_probe.run()
            if self._initializer is not None and start == 0:
                with self._task("Gradient-aligned initialisation"):
                    self.init_summary = self._initializer.run(self._next_batch, self._gradient_pass, self.optimizer.zero_grad)
                self._after_side_passes("initialisation")
        if self._cleaner is not None and self._cleaner.passed(start):
            self._cleaner.restore()
        if self._restart is not None:
            self._restart.arm(start, self.warmup.steps, self.steps)
        if self._started is not None:
            self._started()  # the model as the first step will find it
        attach = getattr(self._perf, "attach_graph", None)
        if attach is not None and self.graphed is not None:
            attach(self.graphed)
        last = None
        step = start
        for step in range(start, self.steps):
            if self.should_stop is not None and self.should_stop():
                if self._perf is not None:
                    self._perf.close()
                return RunResult(step - start, self.steps, last, stopped=True)
            self._restart_if_due(step)
            self._clean_if_due(step)
            with self._perf.step(step) if self._perf is not None else contextlib.nullcontext():
                last = self._step(step)
        self._clean_if_due(self.steps)  # a cleaning at the end of the run
        if self._perf is not None:
            self._perf.close()
        return RunResult(max(self.steps - start, 0), self.steps, last)

    def _after_side_passes(self, why: str) -> None:
        """Passes outside the steps leave their cache and their peak behind; the first step would be planned from them."""
        if self.residency is not None:
            self.residency.after_side_passes(why)

    def _check_restart(self, cleaner, steps: int) -> None:
        """A scout restart that would undo something, or never arrive, is refused or reported before the run starts."""
        if self._restart is None:
            return
        at = self.warmup.steps
        if cleaner is not None and any(event.at <= at for event in cleaner.events):
            raise ValueError(f"a cleaning at or before step {at} would be thrown away by the warmup restart; "
                             f"move the restart before the cleaning or drop one of them")
        if at >= steps and self._warn is not None:
            self._warn(f"the warmup restart is due at step {at}, but the run has {steps} steps: it will never happen")

    def _restart_if_due(self, step: int) -> None:
        if self._restart is None or not self._restart.due(step):
            return
        with self._task("Warmup restart"):
            self.restart_summary = self._restart.run()
        if self._say is not None:
            self._say(self._restart.describe())

    def _clean_if_due(self, step: int) -> None:
        event = self._cleaner.due(step) if self._cleaner is not None else None
        if event is None:
            return
        with self._task("Cleaning the adapter"):
            self.clean_summary = self._cleaner.run(event, self._next_batch, self._gradient_pass, self.optimizer.zero_grad)
        self._after_side_passes("cleaning")
        if step > 0:
            self.optimizer.reset_states()  # the cleared weights start from zero: no momentum of the weights that were there
        if self._say is not None:
            self._say(self._cleaner.describe())

    def _step(self, step: int) -> float:
        started = time.perf_counter()
        lr = self.schedule.value(step)
        if self.warmup is not None:
            lr = self.warmup.rate(step, lr)
        if self.residency is not None:
            self.residency.before_step(step)
        self.optimizer.set_lr(lr)
        fetched, timing = self._fetch_window(step)
        probe_metrics = self._reference_probe(fetched)
        losses, thirds, spent = self._update(step, fetched)
        if self._cleaner is not None:
            self._cleaner.after_update()
        for label, ms in spent.items():
            timing[label] = timing.get(label, 0.0) + ms
        loss = float(sum(losses) / len(losses))
        if self.residency is not None:
            self.residency.after_step(step)
        metrics = self._metrics(step, loss, lr, started, fetched, timing, thirds, probe_metrics)
        if self._perf is not None:
            self._perf.observe(metrics)
        if self.emit is not None:
            self.emit(StepFinished(step + 1, self.steps, metrics, getattr(self._batches, "position", 0)))
        return loss

    def _next_batch(self) -> dict:
        state = StepState(0, 0, self.device)
        self._fetch.run(state)
        return state.batch

    def _gradient_pass(self, batch: dict) -> float:
        """Forward and backward of one batch, its gradients added to what the adapter holds; no update. The batch's loss.
        A batch of timestep regions goes through one region at a time, as in a step: all of them at once would need several times the memory."""
        region = batch.get("region")
        sizes = [int(n) for n in torch.bincount(region).tolist() if n] if region is not None else [batch["x_t"].shape[0]]
        parts = split_batch(batch, sizes)
        return sum(float(self._region_pass(0, 0, part, 0, 1.0 / len(parts))[0]) for part in parts) / len(parts)

    def _fetch_window(self, step: int) -> tuple[list[dict], dict[str, float]]:
        """The ``accumulation`` batches of one optimizer step and what fetching them cost, by phase."""
        fetched: list[dict] = []
        timing: dict[str, float] = {}
        for micro in range(self.accumulation):
            state = StepState(step, micro, self.device)
            self._fetch_phase.run(state)
            fetched.append(state.batch)
            for label, ms in state.timing_ms.items():
                timing[label] = timing.get(label, 0.0) + ms
        return fetched, timing

    def _reference_probe(self, fetched: list[dict]) -> dict[str, float]:
        """Feed the time probe; its first record is taken before the first update, so it is the reference."""
        if self._time_probe is None:
            return {}
        first = not self._time_probe.ready
        for batch in fetched:
            self._time_probe.capture(batch)
        return self._time_probe.run() if first and self._time_probe.ready else {}

    def _update(self, step: int, fetched: list[dict]) -> tuple[list, list, dict]:
        """The window's forward, backward and update; a step that runs out of memory is run again in more chunks when
        no update has been applied yet (a retry in more chunks would change the numbers, so not when chunks are off)."""
        retries = self.OOM_RETRIES if self._plan_chunks else 0
        for attempt in range(retries + 1):
            self._committed = False
            try:
                return self._window(step, fetched, attempt)
            except Exception as error:  # noqa: BLE001 - narrowed just below
                if self._committed or attempt == retries or not is_out_of_memory(error):
                    explained = self._explained(step, error)
                    if explained is error:
                        raise
                    raise explained from error
                self._recover(step, error)
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _metrics(self, step: int, loss: float, lr: float, started: float, fetched: list[dict], timing: dict[str, float],
                 thirds: list, probe_metrics: dict[str, float]) -> dict[str, float]:
        height, width = fetched[-1]["x_t"].shape[-2:]
        metrics = {"loss": loss, "lr": lr, "step_ms": (time.perf_counter() - started) * 1000, "batch": len(fetched[-1]["samples"]),
                   "latent_h": height, "latent_w": width, "epoch": fetched[-1].get("epoch", 0),
                   "epoch_end": bool(fetched[-1].get("last_in_epoch", False)), **timing}
        if self.residency is not None and self.residency.last_used_mb is not None:
            stats = self.residency.last_stats
            metrics.update(device_mb=self.residency.last_used_mb, live_mb=stats.get("allocated", 0.0),
                           step_peak_mb=stats.get("peak_allocated", 0.0), reserved_mb=stats.get("reserved", 0.0))
        if self.graphed is not None:
            metrics.update(graph_replays=self.graphed.replays, graphs=self.graphed.captures)
        for name in {n for t in thirds for n in t}:
            values = [t[name] for t in thirds if name in t]
            metrics[name] = sum(values) / len(values)
        if self._time_probe is not None and not probe_metrics and self._time_probe.due(step):
            probe_metrics = self._time_probe.run()
        metrics.update(probe_metrics)
        if self._regional is not None:
            metrics.update(self._regional.metrics)
        if self._perceptual is not None:
            metrics.update(self._perceptual.report())
        if self._anchor is not None:
            metrics.update(self._anchor.report())
        if self._warn is not None:
            message = self._cache_monitor.observe((metrics["batch"], height, width), metrics["step_ms"] / 1000)
            if message:
                self._warn(message)
        if self._balance is not None:
            self._balance.observe(metrics)
            metrics.update({name.replace("loss_t_", "weight_t_"): w for name, w in self._balance.weights.items()})
            shares = self._balance.third_probabilities()
            if shares is not None:
                metrics.update(zip(("draw_t_low", "draw_t_mid", "draw_t_high"), shares))
        return metrics

    def _chunks(self, batch: dict, attempt: int) -> list[int]:
        x = batch["x_t"]
        count = x.shape[0]
        sizes = self.residency.plan(count, x.shape[-2] * x.shape[-1]) if self.residency is not None and self._plan_chunks else [count]
        if attempt and len(sizes) < count:
            sizes = chunk_sizes(count, min(count, len(sizes) * 2))
        return sizes

    def _note_update(self) -> None:
        """A fused optimizer updates during the backward: once one has landed, an error must not run the window again."""
        if self._fused and self.optimizer.applied:
            self._committed = True

    def _window(self, step: int, fetched: list[dict], attempt: int) -> tuple[list, list, dict]:
        """The window's micro-steps, each as one or more chunks, and the update. Past the point where an update may
        have been applied, ``_committed`` says a failure cannot be run again."""
        if self._regional is not None:
            if self._regional.takes(step):
                losses, thirds, timing, apply = self._regional.run(step, fetched, attempt)
                if apply:
                    self._committed = True
                    self.optimizer.step()
                return losses, thirds, timing
            self._regional.idle()
        plans = [(batch, self._chunks(batch, attempt)) for batch in fetched]
        passes = sum(len(sizes) for _, sizes in plans)
        if self._fused:
            self.optimizer.begin_step(passes)
        else:
            self.optimizer.zero_grad()
        losses, thirds, timing = [], [], {}
        done = 0
        for micro, (batch, sizes) in enumerate(plans):
            total, loss, per_sample, fractions = sum(sizes), 0.0, [], []
            for part, size in zip(split_batch(batch, sizes), sizes, strict=True):
                state = StepState(step, micro, self.device, batch=part, scale=size / total)
                try:
                    self.pipeline.run(state)
                except BaseException:
                    self._note_update()
                    raise
                self._note_update()
                loss = loss + (state.loss if state.reported is None else state.reported).detach() * state.scale
                per_sample.append(state.per_sample.detach())
                fractions.append(state.inputs.t_frac.detach().flatten().float().cpu())
                for label, ms in state.timing_ms.items():
                    timing[label] = timing.get(label, 0.0) + ms
                done += 1
                if self._fused and done < passes:
                    self.optimizer.next_pass()
            losses.append(loss)
            thirds.append(thirds_of_range(torch.cat([p.flatten() for p in per_sample]), torch.cat(fractions)))
        if not self._fused:
            if self._balance is not None and self._balance.wants_gradient_norm and len(thirds) == 1:
                self._balance.observe_gradient(thirds[0], self.optimizer.grad_norm())
            self._committed = True
            self.optimizer.step()
        return losses, thirds, timing

    def _region_pass(self, step: int, micro: int, part: dict, attempt: int, share: float = 1.0) -> tuple[float, list, list, dict]:
        """A batch's (or one region's) forward and backward, as chunks when it is too big; adds its gradient (times ``share``) to the parameters'."""
        sizes = self._chunks(part, attempt)
        total, loss, per_sample, fractions, timing = sum(sizes), 0.0, [], [], {}
        for piece, size in zip(split_batch(part, sizes), sizes, strict=True):
            state = StepState(step, micro, self.device, batch=piece, scale=share * size / total)
            self.pipeline.run(state)
            loss = loss + (state.loss if state.reported is None else state.reported).detach() * state.scale
            per_sample.append(state.per_sample.detach())
            fractions.append(state.inputs.t_frac.detach().flatten().float().cpu())
            for label, ms in state.timing_ms.items():
                timing[label] = timing.get(label, 0.0) + ms
        return loss, per_sample, fractions, timing

    def _recover(self, step: int, error: BaseException) -> None:
        error.__traceback__ = None  # its frames hold the failed step's tensors
        self.optimizer.discard_grads()
        if self.residency is not None:
            self.residency.recover(step, error)
        else:
            gc.collect()

    def _explained(self, step: int, error: Exception) -> Exception:
        """Out-of-memory errors say where the card's memory was; anything else passes through unchanged."""
        if self.residency is None or not is_out_of_memory(error):
            return error
        self.residency.note_failure(f"step {step + 1}", error)
        rows = ", ".join(f"{r['name']} {r['mb']:.0f}" for r in self.residency.ledger())
        return MemoryBudgetExceeded(f"step {step + 1} ran out of memory ({str(error).splitlines()[0] if str(error) else type(error).__name__}); "
                                    f"MB by claim: {rows}")
