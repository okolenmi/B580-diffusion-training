"""Which weights of a grown network are original and which were added, and in which growth, so that how firmly each group is held can be chosen at any later run."""

from __future__ import annotations

from typing import Any, override

import torch
from torch import Tensor

from engine.savable import Savable

from .scales import UpdateScales


class WeightOrigin(Savable):
    """``generations[name]`` has the shape of the parameter ``name`` and holds, per weight, the growth that added it: 0 = the network as first built, 1 = added by the first
    expansion, 2 = by the second, and so on. It is saved beside the model, because a grown and trained model no longer says which of its weights are old."""

    KIND = "weight_origin"

    def __init__(self, generations: dict[str, Tensor]):
        self.generations = generations

    @property
    def count(self) -> int:
        """Number of generations (the growths made, plus the original)."""
        return 1 + max((int(g.max()) for g in self.generations.values()), default=0)

    def parts(self) -> tuple[dict[str, Tensor], dict[str, Any]]:
        return self.generations, {"count": self.count}

    @override
    @classmethod
    def from_parts(cls, tensors: dict[str, Tensor], settings: dict[str, Any]) -> WeightOrigin:
        return cls(tensors)

    def label(self) -> str:
        return f"gen{self.count - 1}"

    def scales(self, freeze: list[float]) -> UpdateScales:
        """The rules for a run: generation ``g`` is held at ``freeze[g]`` (1 = frozen, 0 = trained fully); a generation beyond the list is trained fully."""
        held = [min(1.0, max(0.0, float(f))) for f in freeze] + [0.0] * max(0, self.count - len(freeze))
        masks = {}
        for name, generation in self.generations.items():
            table = torch.tensor([1.0 - f for f in held[: int(generation.max()) + 1]])
            mask = table[generation.long()]
            if float(mask.min()) < 1.0:
                masks[name] = mask
        return UpdateScales(masks)
