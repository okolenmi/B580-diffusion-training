"""What loss is usual at each timestep, and how each sample's loss stands against it.

A loss is mostly a matter of the timestep it was measured at, so a hard image shows only against the usual loss there. The usual
loss at a place in the range is the median of the losses measured nearest to it among the latest samples.
"""

from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from statistics import median
from typing import Any, override

from torch import Tensor

from .part import RunContext, RunPart

PLACES = tuple((i + 0.5) / 10 for i in range(10))  # where the curve is read out, as fractions of the timestep range


class LossCurve(RunPart):
    """Measures only: nothing in the run depends on it. It speaks after ``after`` steps (the warmup, if longer)."""

    SUMMARY_KEY = "loss_by_timestep"

    def __init__(self, after: int = 50, window: int = 1000, nearest: int = 10):
        self.after, self.nearest = after, nearest
        self._latest: deque[tuple[float, float]] = deque(maxlen=window)  # (place, loss), oldest first
        self._sorted: list[tuple[float, float]] = []
        self._images: dict[str, list[float]] = {}  # sample -> [sum of its ratios, how many]
        self._steps = 0
        self._step: dict[str, float] = {}
        self._say: Callable[[str], None] | None = None

    @override
    def begin(self, context: RunContext) -> None:
        self.after, self._say = max(self.after, context.warmup_steps), context.say

    def usual(self, place: float) -> float:
        """The median of the losses measured nearest to ``place``: a tenth of those held, at least ``nearest``."""
        points = self._sorted
        count = min(max(self.nearest, len(points) // 10), len(points))
        low = high = bisect.bisect_left(points, (place,))
        while high - low < count:
            if low and (high == len(points) or place - points[low - 1][0] <= points[high][0] - place):
                low -= 1
            else:
                high += 1
        return median(loss for _, loss in points[low:high])

    @override
    def measured(self, samples: Sequence[str], losses: Tensor, places: Tensor) -> None:
        losses_, places_ = losses.detach().float().cpu().tolist(), places.tolist()
        speaking = self._steps >= self.after and bool(self._sorted)
        self._step["t_frac"] = sum(places_) / len(places_)
        if speaking:
            usual = [self.usual(p) for p in places_]
            ratios = [loss / max(typical, 1e-12) for loss, typical in zip(losses_, usual, strict=True)]
            for sample, ratio in zip(samples, ratios, strict=True):
                held = self._images.setdefault(sample, [0.0, 0])
                held[0] += ratio
                held[1] += 1
            self._step["loss_usual"] = sum(usual) / len(usual)
            self._step["loss_ratio"] = sum(ratios) / len(ratios)
        for point in zip(places_, losses_, strict=True):
            if len(self._latest) == self._latest.maxlen:
                del self._sorted[bisect.bisect_left(self._sorted, self._latest[0])]
            self._latest.append(point)
            bisect.insort(self._sorted, point)

    @override
    def report(self, step: int, metrics: Mapping[str, Any]) -> Mapping[str, float]:
        out, self._step = self._step, {}
        self._steps += 1
        if self._say is not None and self._steps == self.after and self._sorted:
            self._say(f"usual loss by timestep after {self.after} steps: {self.line()}")
        return out

    @override
    def end(self, context: RunContext) -> None:
        if self._steps >= self.after and self._sorted:
            context.say(f"usual loss by timestep at the end: {self.line()}")

    def line(self) -> str:
        return ", ".join(f"t {p:.2f}: {self.usual(p):.4f}" for p in PLACES)

    @property
    def summary(self) -> Mapping[str, Any]:
        """The curve, and each sample's mean loss against it (above 1: harder than usual) with how often it was measured."""
        if not self._images:
            return {}
        return {"places": list(PLACES), "usual": [round(self.usual(p), 6) for p in PLACES],
                "images": {sample: [round(total / count, 4), int(count)] for sample, (total, count) in sorted(self._images.items())}}
