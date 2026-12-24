"""What training a network on a grid is, whatever it learns: a warmed-up optimizer, clipped gradients, an averaged copy that is what gets saved."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import ClassVar

import torch
from torch import nn

from hardware.accelerator import autocast

from .grid import Grid
from .saved import GridModel


@dataclass(frozen=True)
class GridConfig:
    steps: int = 2000
    batch: int = 4
    lr: float = 1e-4
    warmup: int = 100
    ema: float = 0.999
    seed: int = 0


class GridTrainer(ABC):
    """A subclass gives the optimizer and the step, and names the file kind its weights are saved as (``MODEL``). ``resumed`` counts the steps the weights
    already have behind them: they are in the exported model's step, not in the warm-up (the optimizer starts again)."""

    MODEL: ClassVar[type[GridModel]]

    def __init__(self, model: nn.Module, grid: Grid, config: GridConfig, device: torch.device, precision: torch.dtype | None = None, resumed: int = 0):
        self.grid, self.config, self.device, self.precision, self.resumed = grid, config, device, precision, resumed
        self.model = model.to(device)
        self.average = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer = self._optimizer()
        self.step_count = 0

    @abstractmethod
    def _optimizer(self) -> torch.optim.Optimizer: ...

    def _autocast(self):
        return autocast(self.device, self.precision)

    def _lr(self) -> float:
        return self.config.lr * min(1.0, (self.step_count + 1) / max(self.config.warmup, 1))

    def _set_lr(self) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = self._lr()

    def _update(self) -> None:
        """The step that follows ``backward``."""
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self._optimizer_step()
        decay = min(self.config.ema, (1 + self.step_count) / (10 + self.step_count))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.average.parameters()), list(self.model.parameters()), 1.0 - decay)
        self.step_count += 1

    def _optimizer_step(self) -> None:
        self.optimizer.step()

    def export(self, extra: dict) -> GridModel:
        """The averaged weights, on the host, with ``extra``: what builds the network again."""
        state = {k: v.detach().cpu() for k, v in self.average.state_dict().items()}
        return self.MODEL(state, self.resumed + self.step_count, asdict(self.config), extra)
