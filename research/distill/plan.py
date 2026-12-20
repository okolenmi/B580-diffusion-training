"""Which prompt and seed each trajectory of a harvest has, fixed by the settings alone so that a restarted run draws the same ones."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class TrajectoryPlan:
    """Trajectory ``k`` is drawn with prompt ``k`` of a fixed shuffle of ``prompts`` (round after round, so any prefix of the shards covers the prompts evenly)
    and seed ``seed + k``. ``shard`` trajectories make one shard file."""

    prompts: tuple[str, ...]
    count: int
    seed: int = 0
    shard: int = 32

    def __post_init__(self) -> None:
        if not self.prompts or self.count < 1 or self.shard < 1:
            raise ValueError("a plan needs prompts, a count of at least 1 and a shard size of at least 1")

    @property
    def order(self) -> tuple[int, ...]:
        """The shuffle of the prompts' numbers, the same for the same seed and prompts."""
        order = list(range(len(self.prompts)))
        random.Random(self.seed).shuffle(order)
        return tuple(order)

    @property
    def shards(self) -> int:
        return -(-self.count // self.shard)

    def trajectory(self, k: int) -> tuple[str, int]:
        """``(prompt, seed)`` of trajectory ``k``."""
        if not 0 <= k < self.count:
            raise IndexError(k)
        return self.prompts[self.order[k % len(self.prompts)]], self.seed + k

    def of_shard(self, index: int) -> range:
        return range(index * self.shard, min((index + 1) * self.shard, self.count))
