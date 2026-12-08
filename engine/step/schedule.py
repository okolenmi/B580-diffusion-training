"""Learning-rate schedules: a value per optimizer step."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod


class LRSchedule(ABC):
    @abstractmethod
    def value(self, step: int) -> float: ...

    def fitted(self, _total_steps: int) -> LRSchedule:
        """The schedule with the run's length, when it was not set explicitly (a schedule that decays over the run uses it).
        A new value, never a change in place: one schedule node may feed several trainers of different lengths."""
        return self

    def notes(self, _steps: int) -> list[str]:
        """What about this schedule would surprise the person who set it (the trainer reports these before the first step)."""
        return []

    def summary(self, steps: int) -> dict:
        """Peak and mean over ``steps`` (sampled at up to 1001 points), to show what the run will really apply."""
        n = min(max(steps, 1), 1001)
        values = [self.value(round(i * (steps - 1) / max(n - 1, 1))) for i in range(n)]
        return {"kind": type(self).__name__, "peak": max(values), "mean": sum(values) / len(values), "steps": steps}


class Constant(LRSchedule):
    def __init__(self, lr: float):
        self.lr = lr

    def value(self, step: int) -> float:
        return self.lr


class Cosine(LRSchedule):
    def __init__(self, lr: float, total_steps: int | None, min_fraction: float = 0.05):
        self.lr, self.total, self.follows_run = lr, max(total_steps or 1, 1), total_steps is None
        self.min_fraction = min_fraction
        self.floor = lr * min_fraction

    def fitted(self, total_steps: int) -> LRSchedule:
        if not self.follows_run:
            return self
        return Cosine(self.lr, total_steps, self.min_fraction)

    def value(self, step: int) -> float:
        progress = min(step, self.total - 1) / max(self.total - 1, 1)
        return self.floor + 0.5 * (self.lr - self.floor) * (1 + math.cos(math.pi * progress))


class Warmup(LRSchedule):
    """Ramp linearly from ``start`` to the wrapped schedule's own value over ``steps``, tracking its decay meanwhile."""

    def __init__(self, inner: LRSchedule, steps: int, start: float = 0.0):
        if steps < 0:
            raise ValueError(f"warmup steps must not be negative, got {steps}")
        self.inner, self.steps, self.start = inner, steps, start

    def fitted(self, total_steps: int) -> LRSchedule:
        inner = self.inner.fitted(total_steps)
        return self if inner is self.inner else Warmup(inner, self.steps, self.start)

    def value(self, step: int) -> float:
        target = self.inner.value(step)
        if self.steps <= 0 or step >= self.steps:
            return target
        return self.start + (target - self.start) * (step + 1) / self.steps

    def notes(self, steps: int) -> list[str]:
        if self.steps <= 0:
            return self.inner.notes(steps)
        target = self.inner.value(self.steps)
        if self.start <= target:
            return self.inner.notes(steps)
        return [*self.inner.notes(steps),
                f"warmup starts at {self.start:.3g}, above the rate it ramps to ({target:.3g}): the rate falls over the warmup "
                f"(a warm-down, not a warmup). If this is a scout phase that is discarded afterwards, pair it with the Warmup restart addon."]


class Staged(LRSchedule):
    """The wrapped schedule times a factor per stage (stages end at ``boundaries``); each stage after the first ramps up over ``warmup`` steps."""

    def __init__(self, inner: LRSchedule, boundaries: tuple[int, ...], ratios: tuple[float, ...], warmup: int = 0):
        if len(ratios) != len(boundaries) + 1 or any(r <= 0 for r in ratios) or list(boundaries) != sorted(set(boundaries)) or warmup < 0:
            raise ValueError("staged rates need one ratio above 0 per stage and increasing boundaries between them")
        self.inner, self.boundaries, self.ratios, self.warmup = inner, tuple(boundaries), tuple(ratios), warmup

    def fitted(self, total_steps: int) -> LRSchedule:
        inner = self.inner.fitted(total_steps)
        return self if inner is self.inner else Staged(inner, self.boundaries, self.ratios, self.warmup)

    def notes(self, steps: int) -> list[str]:
        return self.inner.notes(steps)

    def value(self, step: int) -> float:
        stage = sum(1 for b in self.boundaries if b <= step)
        value = self.inner.value(step) * self.ratios[stage]
        since = step - self.boundaries[stage - 1] if stage else step
        return value * (since + 1) / self.warmup if stage and since < self.warmup else value


class LRModifier:
    """What a schedule node's ``lr_modifier`` slot holds: something that wraps a schedule into another. ``rank`` fixes
    the composition (a low rank wraps first, so it sits innermost) instead of leaving the meaning to the saved order."""

    rank = 0

    def wrap(self, schedule: LRSchedule) -> LRSchedule:
        raise NotImplementedError


class WarmupModifier(LRModifier):
    rank = 0

    def __init__(self, steps: int, start: float = 0.0):
        self.steps, self.start = steps, start

    def wrap(self, schedule: LRSchedule) -> LRSchedule:
        return Warmup(schedule, self.steps, self.start)


class StagedModifier(LRModifier):
    rank = 1

    def __init__(self, boundaries: tuple[int, ...], ratios: tuple[float, ...], warmup: int = 0):
        self.boundaries, self.ratios, self.warmup = boundaries, ratios, warmup

    def wrap(self, schedule: LRSchedule) -> LRSchedule:
        return Staged(schedule, self.boundaries, self.ratios, self.warmup)
