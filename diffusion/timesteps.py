"""Drawing integer timesteps for discrete schedules."""

from __future__ import annotations

import torch
from torch import Tensor

MODES = ("uniform", "low", "mid", "high", "logit")
_ORDER = {"low": 0, "mid": 1, "high": 2}  # the k-th smallest of three uniform draws is Beta(k+1, 3-k), drawn from the caller's generator


def sample_timesteps(n: int, mode: str, low: int, high: int, generator: torch.Generator | None = None) -> Tensor:
    """``n`` timesteps in [low, high]. low/mid/high are Beta(1,3)/(2,2)/(3,1); logit is logit-normal."""
    if mode not in MODES:
        raise ValueError(f"unknown timestep mode {mode!r}; choose from {MODES}")
    if mode == "uniform":
        return torch.randint(low, high + 1, (n,), generator=generator)
    if mode == "logit":
        p = torch.sigmoid(torch.randn(n, generator=generator))
    else:
        p = torch.rand(3, n, generator=generator).sort(dim=0).values[_ORDER[mode]]
    return (low + p * (high - low)).round().long().clamp(low, high)
