"""One implementation of each phase of the training step. Differences between runs (which optimizer, which
loss weighting, which family) are collaborators handed to the phase, never copies of it."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, override
from collections.abc import Callable, Iterable, Iterator

from torch import Tensor

from .loss import LossWeighting, extra_weights, per_sample_mse
from .part import RunPart
from .state import Inputs, StepState


class StepPhase(ABC):
    @abstractmethod
    def run(self, state: StepState) -> None: ...

    @property
    def label(self) -> str:
        name = type(self).__name__
        return "".join(("_" if c.isupper() and i else "") + c.lower() for i, c in enumerate(name))


class ExtraTerm(StepPhase, RunPart):
    """A loss term besides the denoising loss, reported as the mean of its unweighted distance since the last report."""

    NEEDS_EAGER_STEP = True  # it runs the network a second time
    METRIC = ""

    def __init__(self, weight: float):
        self.weight = weight
        self._seen: list[float] = []

    def record(self, distance: Tensor) -> None:
        self._seen.append(float(distance.detach()))

    @override
    def report(self, step: int, metrics) -> dict[str, float]:
        if not self._seen:
            return {}
        mean, self._seen = sum(self._seen) / len(self._seen), []
        return {self.METRIC: mean}


class FetchBatch(StepPhase):
    """Next batch; when an epoch ends the batcher announces it and a fresh pass starts here. ``arriving`` sees every batch as it is read."""

    def __init__(self, batches: Iterable[dict], arriving: Callable[[dict], None] | None = None):
        self._batches, self._arriving = batches, arriving
        self._iterator: Iterator[dict] = iter(batches)
        self._peeked: list[dict] = []

    def peek(self) -> dict:
        """The batch the next ``run`` will deliver, without consuming it."""
        if not self._peeked:
            self._peeked.append(self._next())
        return self._peeked[0]

    def _next(self) -> dict:
        try:
            batch = next(self._iterator)
        except StopIteration:
            self._iterator = iter(self._batches)
            batch = next(self._iterator)
        if self._arriving is not None:
            self._arriving(batch)
        return batch

    def run(self, state: StepState) -> None:
        state.batch = self._peeked.pop() if self._peeked else self._next()


class PrepareInputs(StepPhase):
    """Batch tensors to the device, the per-sample loss multipliers, and the adapter gate for this batch: the timestep window's value times the strength each image asks for."""

    def __init__(self, gate: Any = None, window: Any = None, strengths: Any = None, balance: Any = None):
        """``gate`` has ``set(tensor | None)``; ``window`` has ``gate(t) -> tensor`` (see the adapters' ``GateWindow``); ``strengths`` has
        ``for_samples(sample ids) -> tensor`` (see ``data.scores.Strengths``)."""
        self._gate, self._window, self._strengths, self._balance = gate, window, strengths, balance

    def run(self, state: StepState) -> None:
        batch, device = state.batch, state.device
        state.inputs = Inputs(
            x_t=batch["x_t"].to(device), t=batch["t"].to(device), sigma=batch["sigma"].to(device),
            target=batch["target"].to(device), t_frac=batch["t_frac"],
            mask=batch["valid_mask"].to(device) if batch.get("valid_mask") is not None else None,
            weight=batch["weight"].to(device) if batch.get("weight") is not None else None)
        if self._gate is not None:
            value = self._window.gate(state.inputs.t) if self._window is not None else None
            if self._strengths is not None:
                strength = self._strengths.for_samples(batch["samples"]).to(device)
                value = strength if value is None else value * strength
                balance = self._strengths.loss_weights(batch["samples"])
                if balance is not None:
                    balance = balance.to(device)
                    state.inputs.weight = balance if state.inputs.weight is None else state.inputs.weight * balance
            self._gate.set(value)
        state.inputs.extra = extra_weights(state.inputs, self._balance)


class EncodeConditioning(StepPhase):
    def __init__(self, conditioner):
        self._conditioner = conditioner

    def run(self, state: StepState) -> None:
        batch = state.batch
        prompts = self._conditioner.texts(batch["samples"], batch["epoch"])
        state.conditioning = self._conditioner.encode(prompts, batch.get("cond_sizes") or batch.get("sizes_px"))


class Forward(StepPhase):
    def __init__(self, denoiser):
        self._denoiser = denoiser

    def run(self, state: StepState) -> None:
        i = state.inputs
        state.prediction = self._denoiser.predict(i.x_t, i.t, state.conditioning)


class Loss(StepPhase):
    def __init__(self, weighting: LossWeighting):
        self._weighting = weighting

    def run(self, state: StepState) -> None:
        i = state.inputs
        state.per_sample = per_sample_mse(state.prediction, i.target, i.mask)
        state.loss = self._weighting.apply(state.per_sample, i.sigma, i.extra)
        state.reported = state.loss.detach() if i.extra is None else self._weighting.apply(state.per_sample, i.sigma).detach()


class Backward(StepPhase):
    """Backward of the loss scaled by ``1 / accumulation`` so the window's gradients average."""

    def __init__(self, accumulation: int = 1):
        self._scale = 1.0 / accumulation

    def run(self, state: StepState) -> None:
        total = state.loss if state.penalty is None else state.loss + state.penalty
        (total * (self._scale * state.scale)).backward()


class Timed(StepPhase):
    """Records how long ``inner`` took, with the device idle at both ends."""

    def __init__(self, inner: StepPhase, synchronize=lambda: None):
        self.inner, self._sync = inner, synchronize

    @property
    def label(self) -> str:
        return self.inner.label

    def run(self, state: StepState) -> None:
        self._sync()
        started = time.perf_counter()
        self.inner.run(state)
        self._sync()
        state.timing_ms[self.label] = state.timing_ms.get(self.label, 0.0) + (time.perf_counter() - started) * 1000


class Pipeline:
    def __init__(self, phases: list[StepPhase]):
        self.phases = phases

    def run(self, state: StepState) -> StepState:
        for phase in self.phases:
            state.phase = phase.label
            phase.run(state)
        return state
