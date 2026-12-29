"""A step whose batches are split into timestep regions that each run on their own, and the update or updates they give."""

from __future__ import annotations

from typing import override
import gc
from collections.abc import Callable

import torch
from torch import Tensor

from hardware.errors import is_out_of_memory
from .loss import T_THIRDS
from .part import RunPart
from .regional import RegionalUpdate, RegionGradients, RegionStream
from .state import PassSum, split_regions


class RegionalWindow(RunPart):
    """Each region of a batch (its samples at one part of the timestep range) runs on its own from zero gradients; each region's
    gradients are averaged over the window's batches, the policy combines them, and the result is written back for the optimizer.
    A plain average of normalised regions over one batch is summed on the device as the passes finish (``RegionStream``); any
    other policy needs every region's vector, which waits in host memory until the passes are done.

    With ``calibrate_every`` only every Nth step runs the regions alone (``takes``); the others run as one batch with each region's
    loss weighted by the inverse of the gradient norm the calibrating steps measured. ``region_pass`` is the trainer's forward and
    backward of one region: ``(step, micro, part, attempt) -> PassSum``."""

    NEEDS_PLAIN_OPTIMIZER = NEEDS_EAGER_STEP = True
    REASON = "a gradient policy reads each region's gradient before the update"

    def __init__(self, update: RegionalUpdate, optimizer, device, region_pass: Callable, balance=None, calibrate_every: int = 0, trend=None):
        if calibrate_every and (balance is None or not balance.wants_gradient_norm):
            raise ValueError("calibrating the regions' weights needs the gradnorm time balance")
        if trend is not None and not update.streams(1):
            raise ValueError("trend weights are applied to the normalised regions of the plain average: they need the `equal` gradient policy")
        self._trend = trend
        self.update, self.optimizer, self.device, self._region_pass = update, optimizer, device, region_pass
        self._balance, self._calibrate_every = balance, calibrate_every
        self._stream: RegionStream | None = None
        self.metrics: dict[str, float] = {}

    @override
    def report(self, step: int, metrics) -> dict[str, float]:
        return self.metrics

    def takes(self, step: int) -> bool:
        if not self._calibrate_every:
            return True
        return step % self._calibrate_every == 0 or len(self._balance.weights) < len(T_THIRDS)

    def idle(self) -> None:
        """A step that ran as one batch: no per-region numbers to report."""
        self.metrics = {}

    def run(self, step: int, fetched: list[dict], attempt: int, commit: Callable[[], None]) -> tuple[list[PassSum], bool]:
        """What each batch's regions add up to, and whether the gradient left on the parameters is to be applied (the policy
        may skip a step on which the regions cancel). ``commit`` is called before an update this method applies itself."""
        if self.update.separate:
            return self._in_turn(step, fetched, attempt, commit), True
        grads, pending = RegionGradients(self.optimizer), None
        stream, weights = None, {}
        if self._trend is not None:
            self._trend.begin()
        if self.update.streams(len(fetched)):
            stream = self._stream = self._stream or RegionStream(self.optimizer)
            stream.begin()
        sums, per_region = [], {}
        for micro, batch in enumerate(fetched):
            parts = split_regions(batch)
            matrix, whole = [], PassSum()
            for index, part in enumerate(parts):
                self.optimizer.zero_grad()
                done = self._region_pass(step, micro, part, attempt)
                weight = 1.0 if self._trend is None else self._trend.weight(index, done.losses(), done.places())
                weights.setdefault(index, []).append(weight)
                if stream is not None:
                    stream.add(weight)
                else:
                    matrix.append(grads.read())
                per_region.setdefault(index, []).append(float(done.loss))
                whole.merge(done, 1.0 / len(parts))
            if stream is None:
                matrix = torch.stack(matrix)
                if pending is not None and pending.shape != matrix.shape:
                    raise ValueError("the batches of one window hold different numbers of regions")
                pending = matrix if pending is None else pending + matrix  # the policy sees each region's gradient over the whole window
            sums.append(whole)
        if stream is not None:
            norms, extra = stream.finish()
            total = True
        else:
            mean = None if self._trend is None else torch.tensor([sum(weights[i]) / len(weights[i]) for i in sorted(weights)])
            norms, total = self._combine(pending, len(fetched), mean)
            extra = self.update.policy.last
        self.metrics = {f"loss_region_{i}": sum(v) / len(v) for i, v in per_region.items()}
        self.metrics.update({f"grad_norm_region_{i}": float(n) for i, n in enumerate(norms)})
        self.metrics.update(extra)
        if self._trend is not None:
            self.metrics.update(self._trend.report())
            self._trend.commit()
        self.metrics["update_skipped"] = float(total is None)
        if stream is None:
            self.optimizer.zero_grad()
            if total is not None:
                grads.write(total)
        if self._calibrate_every:
            self._learn_norms()
        return sums, total is not None

    def _in_turn(self, step: int, fetched: list[dict], attempt: int, commit: Callable[[], None]) -> list[PassSum]:
        """Each region is an update of its own: its gradient, averaged over the window's batches, is applied before the next
        region runs. The last one is left for the caller to apply."""
        parts = [split_regions(batch) for batch in fetched]
        if len({len(split) for split in parts}) > 1:
            raise ValueError("the batches of one window hold different numbers of regions")
        count = len(parts[0])
        sums, losses = [PassSum() for _ in fetched], {}
        for index in range(count):
            self.optimizer.zero_grad()
            for micro, split in enumerate(parts):
                done = self._region_pass(step, micro, split[index], attempt)
                losses.setdefault(index, []).append(float(done.loss))
                sums[micro].merge(done, 1.0 / count)
            if index < count - 1:
                commit()
                self.optimizer.step()
        self.metrics = {f"loss_region_{i}": sum(v) / len(v) for i, v in losses.items()}
        self.metrics["updates"] = float(count)
        return sums

    def _learn_norms(self) -> None:
        for i, name in enumerate(T_THIRDS):
            norm = self.metrics.get(f"grad_norm_region_{i}")
            if norm is not None:
                self._balance.observe_gradient({name: 0.0}, norm)

    def _combine(self, pending: Tensor, count: int, weights: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """The regions' norms and the update direction from their gradients summed over ``count`` batches. The vectors wait in
        host memory while the passes run; here, with the activations gone, they go to the device for the arithmetic (the host
        does the same work many times slower) unless the card cannot hold them."""
        try:
            return self._combine_on(pending.to(self.device), count, weights)
        except BaseException as error:
            if not is_out_of_memory(error):
                raise
            error.__traceback__ = None
            gc.collect()
            return self._combine_on(pending, count, weights)

    def _combine_on(self, matrix: Tensor, count: int, weights: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        window = matrix / count if count > 1 else matrix
        return window.norm(dim=1).cpu(), self.update.direction(window, weights)
