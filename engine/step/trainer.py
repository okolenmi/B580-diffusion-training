"""The training loop: optimizer steps made of ``accumulation`` micro-steps."""

from __future__ import annotations

import contextlib
import gc
import time
from dataclasses import dataclass
from contextlib import AbstractContextManager
from collections.abc import Callable, Iterable

from graph.events import StepFinished
from ..optim.handle import FusedOptimizer, Optimizer
from hardware.errors import is_out_of_memory
from ..runtime.memory import MemoryBudgetExceeded
from ..runtime.planner import chunk_sizes
from ..runtime.thrash import PrimitiveCacheMonitor
from .loss_curve import LossCurve
from .memory_probe import MemoryProbe
from .loss import LossWeighting
from .graphed import GraphedCompute
from .part import RunContext, RunPart
from .aligned_init import AlignedInit
from .anchor import AnchorLoss
from .cleaner import LoraCleaner
from .perceptual import SelfPerceptualLoss
from .regional import RegionalUpdate
from .regional_window import RegionalWindow
from .phases import (Backward, EncodeConditioning, FetchBatch, Forward, Loss, Pipeline, PrepareInputs, StepPhase, Timed)
from .schedule import LRSchedule
from .trend import TrendTracker
from .warmup import Warmup
from .balance import TimeBalance
from .probe import TimeProbe
from .state import PassSum, StepState, add_timing, split_batch, split_regions


def _unheard(message: str) -> None:
    """Where messages go when nobody listens for them."""


def _untitled(title: str) -> AbstractContextManager:
    """The task of a run that shows no tasks."""
    del title
    return contextlib.nullcontext()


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
                 timed: bool = False, residency=None, checkpointing=None, balance: TimeBalance | None = None, probe: TimeProbe | None = None,
                 task: Callable[[str], AbstractContextManager] | None = None,
                 graph: Callable[[list[StepPhase]], GraphedCompute] | None = None,
                 warn: Callable[[str], None] | None = None, plan_chunks: bool = True, perf=None, regional: RegionalUpdate | None = None,
                 perceptual: SelfPerceptualLoss | None = None, calibrate_every: int = 0, initializer: AlignedInit | None = None,
                 trend: TrendTracker | None = None, anchor: AnchorLoss | None = None, cleaner: LoraCleaner | None = None,
                 warmup: Warmup | None = None, say: Callable[[str], None] | None = None,
                 started: Callable[[], None] | None = None, opening: Callable[[], None] | None = None,
                 arriving: Callable[[dict], None] | None = None):
        if accumulation < 1 or steps < 0:
            raise ValueError("steps must not be negative and accumulation must be at least 1")
        self.optimizer, self.schedule, self.steps, self.accumulation = optimizer, schedule, steps, accumulation
        self.device, self.emit, self.should_stop, self.residency = device, emit, should_stop, residency
        self._balance, self._plan_chunks = balance, plan_chunks
        self._perf = perf  # duck-typed: step(n) context manager, observe(metrics), close(); the engine does not know the profiler
        if strengths is not None and (gate is None or graph is not None):
            raise ValueError("per-image strengths change the adapter's scale with every batch: they need an adapter with a gate and no graph replay")
        if regional is None and (calibrate_every or trend is not None):
            raise ValueError("calibrating the regions' weights and trend weights belong to a gradient policy: none is given")
        self._regional = None if regional is None else RegionalWindow(regional, optimizer, device, self._region_pass, balance, calibrate_every, trend)
        self._warn, self._cache_monitor = warn, PrimitiveCacheMonitor()
        self._say = say or _unheard
        self._task = task or _untitled
        self._fused = isinstance(optimizer, FusedOptimizer)
        self._batches = batches
        self._fetch = FetchBatch(batches, arriving)
        self.warmup, self._cleaner = warmup, cleaner
        restart = warmup.scout if warmup is not None else None
        # The order matters where two parts act at the same point: the restart puts the adapter back before a cleaning looks at it.
        parts = [p for p in (initializer, restart, cleaner, self._regional, perceptual, anchor, probe, balance, LossCurve()) if p is not None]
        for part in parts:
            part.refuse_unless_possible(fused=self._fused, graph=graph is not None)
        self._check_restart(restart, cleaner, steps)
        self._started = started
        self._opening = opening
        compute: list[StepPhase] = [Forward(denoiser), Loss(weighting), *([perceptual] if perceptual else []), Backward(accumulation), *([anchor] if anchor else [])]
        self.graphed = graph(compute) if graph is not None else None  # replaces the phases above, which it runs and falls back to
        self.parts: list[RunPart] = parts + ([self.graphed] if self.graphed is not None else [])
        phases = [PrepareInputs(gate, gate_window, strengths, balance), EncodeConditioning(conditioner), *([self.graphed] if self.graphed else compute)]
        fetch: StepPhase = self._fetch
        if timed:
            phases = [Timed(p, synchronize or (lambda: None)) for p in phases]
            fetch = Timed(fetch, synchronize or (lambda: None))
        self._fetch_phase = fetch
        self.pipeline = Pipeline(phases)
        self._memory_probe = MemoryProbe(residency, optimizer, self.pipeline, batches, self._fetch, device, self._task, checkpointing, splits=plan_chunks, per_region=regional is not None)

    def summaries(self) -> dict[str, dict]:
        """What the parts did over the run, by the name it is recorded under."""
        return {part.SUMMARY_KEY: dict(part.summary) for part in self.parts if part.SUMMARY_KEY and part.summary}

    def run(self, start: int = 0) -> RunResult:
        if self._opening is not None:
            self._opening()
        if self.steps:
            self._memory_probe.run()
        context = RunContext(start, self.steps, self.warmup.steps if self.warmup is not None else 0, self.optimizer,
                             self._next_batch, self._gradient_pass, self._task, self._after_side_passes, self._say)
        for part in self.parts:
            part.begin(context)
        if self._started is not None:
            self._started()  # the model as the first step will find it
        attach = getattr(self._perf, "attach_graph", None)
        if attach is not None and self.graphed is not None:
            attach(self.graphed)
        last = None
        for step in range(start, self.steps):
            if self.should_stop is not None and self.should_stop():
                if self._perf is not None:
                    self._perf.close()
                return RunResult(step - start, self.steps, last, stopped=True)
            for part in self.parts:
                part.before_step(step, context)
            with self._perf.step(step) if self._perf is not None else contextlib.nullcontext():
                last = self._step(step)
        for part in self.parts:
            part.end(context)
        if self._perf is not None:
            self._perf.close()
        return RunResult(max(self.steps - start, 0), self.steps, last)

    def _after_side_passes(self, why: str) -> None:
        """Passes outside the steps leave their cache and their peak behind; the first step would be planned from them."""
        if self.residency is not None:
            self.residency.after_side_passes(why)

    def _check_restart(self, restart, cleaner, steps: int) -> None:
        """A scout restart that would undo something, or never arrive, is refused or reported before the run starts."""
        if restart is None:
            return
        at = self.warmup.steps
        if cleaner is not None and any(event.at <= at for event in cleaner.events):
            raise ValueError(f"a cleaning at or before step {at} would be thrown away by the warmup restart; "
                             f"move the restart before the cleaning or drop one of them")
        if at >= steps and self._warn is not None:
            self._warn(f"the warmup restart is due at step {at}, but the run has {steps} steps: it will never happen")

    def _step(self, step: int) -> float:
        started = time.perf_counter()
        lr = self.schedule.value(step)
        if self.warmup is not None:
            lr = self.warmup.rate(step, lr)
        if self.residency is not None:
            self.residency.before_step(step)
        self.optimizer.set_lr(lr)
        fetched, timing = self._fetch_window(step)
        for part in self.parts:
            part.fetched(fetched)
        sums = self._update(step, fetched)
        for part in self.parts:
            part.after_update()
        for batch, batch_sum in zip(fetched, sums, strict=True):
            losses, places = batch_sum.losses(), batch_sum.places()
            for part in self.parts:
                part.measured(batch["samples"], losses, places)
        for batch_sum in sums:
            add_timing(timing, batch_sum.timing_ms)
        loss = float(sum(batch_sum.loss for batch_sum in sums) / len(sums))
        if self.residency is not None:
            self.residency.after_step(step)
        metrics = self._metrics(step, loss, lr, started, fetched, timing, sums)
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
        parts, whole = split_regions(batch), PassSum()
        for part in parts:
            whole.merge(self._region_pass(0, 0, part, 0, 1.0 / len(parts)))  # each pass's loss already carries its share
        return float(whole.loss)

    def _fetch_window(self, step: int) -> tuple[list[dict], dict[str, float]]:
        """The ``accumulation`` batches of one optimizer step and what fetching them cost, by phase."""
        fetched: list[dict] = []
        timing: dict[str, float] = {}
        for micro in range(self.accumulation):
            state = StepState(step, micro, self.device)
            self._fetch_phase.run(state)
            fetched.append(state.batch)
            add_timing(timing, state.timing_ms)
        return fetched, timing

    def _update(self, step: int, fetched: list[dict]) -> list[PassSum]:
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
                 sums: list[PassSum]) -> dict[str, float]:
        height, width = fetched[-1]["x_t"].shape[-2:]
        metrics = {"loss": loss, "lr": lr, "step_ms": (time.perf_counter() - started) * 1000, "batch": len(fetched[-1]["samples"]),
                   "latent_h": height, "latent_w": width, "tokens": sums[-1].tokens, "epoch": fetched[-1].get("epoch", 0),
                   "epoch_end": bool(fetched[-1].get("last_in_epoch", False)), **timing}
        if self.residency is not None and self.residency.last_used_mb is not None:
            stats = self.residency.last_stats
            metrics.update(device_mb=self.residency.last_used_mb, live_mb=stats.get("allocated", 0.0),
                           step_peak_mb=stats.get("peak_allocated", 0.0), reserved_mb=stats.get("reserved", 0.0))
        thirds = [batch_sum.thirds() for batch_sum in sums]
        for name in {n for t in thirds for n in t}:
            values = [t[name] for t in thirds if name in t]
            metrics[name] = sum(values) / len(values)
        if self._warn is not None:
            message = self._cache_monitor.observe((metrics["batch"], height, width, metrics["tokens"]), metrics["step_ms"] / 1000)
            if message:
                self._warn(message)
        for part in self.parts:
            metrics.update(part.report(step, metrics))
        return metrics

    def _chunks(self, batch: dict, attempt: int) -> list[int]:
        x = batch["x_t"]
        count = x.shape[0]
        sizes = self.residency.plan(count, x.shape[-2] * x.shape[-1]) if self.residency is not None and self._plan_chunks else [count]
        if attempt and len(sizes) < count:
            sizes = chunk_sizes(count, min(count, len(sizes) * 2))
        return sizes

    def _commit(self) -> None:
        """An update is about to land: a failure from here on must not run the window again."""
        self._committed = True

    def _note_update(self) -> None:
        """A fused optimizer updates during the backward: once one has landed, an error must not run the window again."""
        if self._fused and self.optimizer.applied:
            self._committed = True

    def _window(self, step: int, fetched: list[dict], attempt: int) -> list[PassSum]:
        """The window's micro-steps, each as one or more chunks, and the update. Past the point where an update may
        have been applied, ``_committed`` says a failure cannot be run again."""
        if self._regional is not None:
            if self._regional.takes(step):
                sums, apply = self._regional.run(step, fetched, attempt, self._commit)
                if apply:
                    self._committed = True
                    self.optimizer.step()
                return sums
            self._regional.idle()
        plans = [(batch, self._chunks(batch, attempt)) for batch in fetched]
        left = sum(len(sizes) for _, sizes in plans)
        if self._fused:
            self.optimizer.begin_step(left)
        else:
            self.optimizer.zero_grad()

        def chunk_done() -> None:
            nonlocal left
            left -= 1
            if self._fused and left:
                self.optimizer.next_pass()

        sums = [self._pass(step, micro, batch, sizes, chunk_done=chunk_done) for micro, (batch, sizes) in enumerate(plans)]
        if not self._fused:
            if self._balance is not None and self._balance.wants_gradient_norm and len(sums) == 1:
                self._balance.observe_gradient(sums[0].thirds(), self.optimizer.grad_norm())
            self._committed = True
            self.optimizer.step()
        return sums

    def _region_pass(self, step: int, micro: int, part: dict, attempt: int, share: float = 1.0) -> PassSum:
        """A batch's (or one region's) forward and backward, as chunks when it is too big; adds its gradient (times ``share``) to the parameters'."""
        return self._pass(step, micro, part, self._chunks(part, attempt), share)

    def _pass(self, step: int, micro: int, batch: dict, sizes: list[int], share: float = 1.0, chunk_done: Callable[[], None] | None = None) -> PassSum:
        """One batch through the pipeline in chunks of ``sizes``; each chunk's gradient counts by its size, times ``share``."""
        total, done = sum(sizes), PassSum()
        for piece, size in zip(split_batch(batch, sizes), sizes, strict=True):
            state = StepState(step, micro, self.device, batch=piece, scale=share * size / total)
            try:
                self.pipeline.run(state)
            finally:
                self._note_update()
            done.add(state)
            if chunk_done is not None:
                chunk_done()
        return done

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
