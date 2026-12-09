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

    def summary(self, steps: int, warmup=None) -> dict:
        """Peak and mean over ``steps`` (sampled at up to 1001 points, through the trainer's ``warmup`` when there is one), to show what the run will really apply."""
        n = min(max(steps, 1), 1001)
        at = [round(i * (steps - 1) / max(n - 1, 1)) for i in range(n)]
        values = [warmup.rate(step, self.value(step)) if warmup is not None else self.value(step) for step in at]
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
    """What a schedule node's ``lr_modifier`` slot holds: something that wraps a schedule into another."""

    def wrap(self, schedule: LRSchedule) -> LRSchedule:
        raise NotImplementedError


class StagedModifier(LRModifier):
    def __init__(self, boundaries: tuple[int, ...], ratios: tuple[float, ...], warmup: int = 0):
        self.boundaries, self.ratios, self.warmup = boundaries, ratios, warmup

    def wrap(self, schedule: LRSchedule) -> LRSchedule:
        return Staged(schedule, self.boundaries, self.ratios, self.warmup)
