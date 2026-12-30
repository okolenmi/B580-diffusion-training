"""Rules that give some batches of a run more timesteps per image than the noiser's own count."""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from typing import override


class RegionRule(ABC):
    @abstractmethod
    def at(self, batch: int, final: int, seed: int = 0) -> int:
        """Timesteps per image of the ``batch``-th batch of the run when it would otherwise have ``final``; ``seed`` is the
        data stream's, for a rule that draws and was given none of its own."""

    @abstractmethod
    def peak(self, final: int) -> int:
        """The most timesteps per image any batch of the run has."""


class RandomExtra(RegionRule):
    """One batch in ``one_in``, picked at random, gets ``regions`` timesteps per image. The pick depends on the seed and the
    batch's number in the run only, so a continued run and whoever looks ahead see the same one."""

    def __init__(self, one_in: int, regions: int = 3, seed: int | None = None) -> None:
        if one_in < 1 or regions < 2:
            raise ValueError("extra timesteps need one batch in 1 or more, and at least 2 timesteps per image")
        self.one_in, self.regions, self.seed = one_in, regions, seed

    @override
    def at(self, batch: int, final: int, seed: int = 0) -> int:
        own = seed if self.seed is None else self.seed
        picked = random.Random(f"{own}:extra:{batch}").random() * self.one_in < 1
        return max(final, self.regions) if picked else final

    def peak(self, final: int) -> int:
        return max(final, self.regions)


class RegionLadder(RegionRule):
    """The first batches of a run use more timesteps per image than the rest. The count starts at ``start`` and falls in equal
    parts to the noiser's own count over ``span`` batches. ``skip`` is how far into the ladder the run already is: batches
    already trained when training is continued, so a continued run does not climb the ladder again."""

    def __init__(self, start: int, span: int = 120, skip: int = 0) -> None:
        if start < 1 or span < 1 or skip < 0:
            raise ValueError("a ladder needs a start of at least 1, a span of at least 1 batch and a skip of 0 or more")
        self.start, self.span, self.skip = start, span, skip

    @override
    def at(self, batch: int, final: int, seed: int = 0) -> int:
        """Timesteps per image of the ``batch``-th batch of the run when the run ends at ``final``."""
        left = self.span - (batch + self.skip)
        if self.start <= final or left <= 0:
            return final
        return final + math.ceil((self.start - final) * left / self.span)

    def peak(self, final: int) -> int:
        """The most timesteps per image any batch of the run has."""
        return max(final, self.start) if self.skip < self.span else final
