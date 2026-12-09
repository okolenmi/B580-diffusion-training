"""The ramp at the start of a run, owned by the trainer: it knows where the ramp ends, so what depends on that end (a scout's restart) needs no step typed twice."""

from __future__ import annotations

from .restart import WarmupRestart


class Warmup:
    """The first ``steps`` optimizer steps ramp the rate linearly from ``start`` (an absolute rate; 0 is a cold start, the first step applying
    target / steps) to what the schedule asks for. With a ``scout`` the ramp is a direction-finding phase: where it ends the adapter goes back to
    how it entered the run and the optimizer's moments stay, so the main rate starts from the original factors with the directions found."""

    def __init__(self, steps: int, start: float = 0.0, scout: WarmupRestart | None = None):
        if steps < 0:
            raise ValueError(f"warmup steps must not be negative, got {steps}")
        if scout is not None and steps == 0:
            raise ValueError("a scout needs warmup steps to look for directions in: set the warmup's steps")
        self.steps, self.start, self.scout = steps, start, scout

    def rate(self, step: int, target: float) -> float:
        """The rate of ``step`` when the schedule's own value is ``target``."""
        if self.steps <= 0 or step >= self.steps:
            return target
        return self.start + (target - self.start) * (step + 1) / self.steps

    def notes(self, target: float) -> list[str]:
        """What would surprise the person who set the ramp, given the schedule's rate where it ends."""
        if self.steps <= 0 or self.start <= target:
            return []
        return [f"warmup starts at {self.start:.3g}, above the rate it ramps to ({target:.3g}): the rate falls over the warmup "
                f"(a warm-down, not a warmup)." + ("" if self.scout is not None else " If this is meant to look for directions that are discarded afterwards, turn on `scout`.")]
