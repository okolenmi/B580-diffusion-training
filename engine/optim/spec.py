"""An optimizer as a value: the update rule and how it executes. It builds a live optimizer over the parameter groups of a model it is handed."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

from .algorithms import Algorithm
from .handle import FusedOptimizer, Optimizer, ParamGroup
from .state import make_store


@dataclass(frozen=True)
class OptimizerSpec:
    algorithm: Algorithm
    fused: bool = False
    group_size: int = 0
    foreach: bool = True
    state_precision: str = "float32"
    grad_clip: float = 0.0

    def build(self, groups: Sequence[ParamGroup]) -> Optimizer:
        cls = FusedOptimizer if self.fused else Optimizer
        # the rule counts its steps, so every optimizer gets its own copy; the learning-rate schedule sets the rate before every step
        return cls(deepcopy(self.algorithm), groups, 0.0, group_size=self.group_size, store=make_store(self.state_precision),
                   foreach=False if self.fused else self.foreach, grad_clip=self.grad_clip or None)
