"""Which blocks recompute their activations in backward, chosen by measuring candidates on the probe batch.

Recomputing a block costs about a third of its forward time again and storing its activations costs memory, so both ways of
choosing keep as much as the largest batch of the run still fits with.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, override

from .planner import StepPlanner
from .profiler import BlockCost, BlockProfiler

if TYPE_CHECKING:
    from ..handles import TrainableDenoiser

#: ``measure(apply, tolerate)``: ``apply`` sets the model to a candidate, the probe runs, and the megabytes per latent pixel come
#: back. With ``tolerate`` a candidate that runs out of memory costs infinitely much; without it the error is the run's.
Measure = Callable[[Callable[[], None], bool], float]


class CheckpointChoice(ABC):
    """One way of choosing, bound to the model it sets."""

    EVENT: str  # the name of the memory note that reports the choice

    def __init__(self, planner: StepPlanner, model: TrainableDenoiser):
        self.planner, self.model = planner, model

    @abstractmethod
    def choose(self, measure: Measure, floor_mb: float, units: int, probe_units: int, budget_mb: float) -> Any:
        """Leave the model set to the choice and return it. ``units`` is the pixel count of the largest batch of the run,
        ``probe_units`` that of the probe, ``floor_mb`` what is live before it."""

    @abstractmethod
    def described(self, choice: Any) -> dict:
        """The fields of the memory note about ``choice``."""

    def _fits(self, cost: float, floor_mb: float, units: int, budget_mb: float) -> bool:
        return floor_mb + units * cost * self.planner.MARGIN <= budget_mb - self.planner.RESERVE_MB


class CheckpointShare(CheckpointChoice):
    """The share of checkpointed transformer blocks (1 all, 0 none), lowered in quarters. The cost per latent pixel is measured at
    the starting share and at half of it, extended linearly, and each share that is picked is measured again before it is kept."""

    EVENT = "checkpoint_share"
    LEVELS = (1.0, 0.75, 0.5, 0.25, 0.0)

    @override
    def choose(self, measure: Measure, floor_mb: float, units: int, probe_units: int, budget_mb: float) -> float:
        start = self.model.checkpoint_share

        def at(share: float) -> float:
            return measure(lambda: self.model.set_checkpoint_share(share), share != start)

        def fits(cost: float) -> bool:
            return self._fits(cost, floor_mb, units, budget_mb)

        last = start
        cost_start = at(start)
        lower = [level for level in self.LEVELS if level < start]
        if not lower or not fits(cost_start):
            return start
        probe = min(lower, key=lambda level: abs(level - start / 2))
        slope = (at(probe) - cost_start) / (start - probe)  # megabytes per pixel for one unit of share given up
        last = probe
        chosen = start
        if slope > 0:
            for level in lower:
                if fits(cost_start + slope * (start - level)):
                    chosen = level
                else:
                    break
        while chosen < start:
            cost = at(chosen)
            last = chosen
            if fits(cost):
                break
            chosen = min(level for level in self.LEVELS if level > chosen)
        if last != chosen:
            at(chosen)
        return chosen

    def described(self, choice: float) -> dict:
        return {"share": choice, "of_blocks": "transformer"}


class BlockPlacement(CheckpointChoice):
    """Block by block, from what each one costs: the blocks that save the most time per megabyte of activations are kept (not
    recomputed) for as long as they fit. Blocks the profile has no memory figure for stay checkpointed."""

    EVENT = "checkpoint_plan"
    SHRINK = 0.25  # share of the kept blocks given back to checkpointing when a placement does not fit once measured

    def __init__(self, planner: StepPlanner, model: TrainableDenoiser, profiler: BlockProfiler):
        super().__init__(planner, model)
        self.profiler = profiler

    def choose(self, measure: Measure, floor_mb: float, units: int, probe_units: int, budget_mb: float) -> list[bool]:
        """The flags of the blocks in forward order, True = checkpoint."""
        names = self.profiler.order
        everything = [True] * len(names)

        def at(flags: list[bool]) -> float:
            return measure(lambda: self.model.set_checkpoint_flags(flags), not all(flags))

        self.profiler.reset()
        with self.profiler:
            base = at(everything)  # the recomputes of this run are what the profiler times
        costs = self.profiler.costs()
        scale = units / max(probe_units, 1) * self.planner.MARGIN
        slack = budget_mb - self.planner.RESERVE_MB - floor_mb - units * base * self.planner.MARGIN
        candidates = [n for n in names if n in costs and costs[n].activation_mb > 0]
        if slack <= 0 or not candidates:
            return everything
        keep = self._fill(candidates, costs, slack / scale)
        while keep:
            flags = [n not in keep for n in names]
            if self._fits(at(flags), floor_mb, units, budget_mb):
                return flags
            drop = sorted(keep, key=lambda n: costs[n].recompute_ms / costs[n].activation_mb)[:max(1, int(len(keep) * self.SHRINK))]
            keep -= set(drop)
        at(everything)  # leaves the model set to it
        return everything

    def described(self, choice: Sequence[bool]) -> dict:
        costs = self.profiler.costs()
        kept = [{"block": n, "mb": round(costs[n].activation_mb), "ms": round(costs[n].recompute_ms, 2)}
                for n, on in zip(self.profiler.order, choice, strict=True) if not on and n in costs]
        return {"checkpointed": sum(choice), "of": len(choice), "kept": kept}

    @staticmethod
    def _fill(candidates: list[str], costs: dict[str, BlockCost], room_mb: float) -> set[str]:
        """Time saved per megabyte, best first, while the megabytes fit."""
        keep, used = set(), 0.0
        for name in sorted(candidates, key=lambda n: -costs[n].recompute_ms / costs[n].activation_mb):
            if used + costs[name].activation_mb <= room_mb:
                keep.add(name)
                used += costs[name].activation_mb
        return keep
