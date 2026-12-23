"""The noise a seed stands for."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def seeded_noise(seed: int, shape: Sequence[int]) -> Tensor:
    """Standard normal float32 on the host, the same for the same seed and shape whatever device it is used on."""
    return torch.randn(tuple(shape), generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
