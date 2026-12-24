"""The parts both grid networks (the denoiser and the VAE) are built from."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .grid import Grid


def recomputed(fn: Callable[..., Tensor], *args: Tensor, enabled: bool) -> Tensor:
    """``fn(*args)``; with ``enabled`` and gradients on, its activations are recomputed in the backward pass instead of kept."""
    if enabled and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


class ResidualBlock(nn.Module):
    """Two normalized convolutions added to the input. ``groups(channels)`` is the number of normalization groups for that many channels; with ``embed``
    the block also takes an embedding of that width, added between the two."""

    def __init__(self, grid: Grid, cin: int, cout: int, level: int, groups: Callable[[int], int], embed: int | None = None):
        super().__init__()
        self.norm1, self.conv1 = grid.norm(cin, level, groups(cin)), grid.conv(cin, cout, level)
        self.norm2, self.conv2 = grid.norm(cout, level, groups(cout)), grid.conv(cout, cout, level)
        self.embed = None if embed is None else nn.Linear(embed, cout)
        self.skip = grid.pointwise(cin, cout) if cin != cout else nn.Identity()

    def forward(self, x: Tensor, emb: Tensor | None = None) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if self.embed is not None:
            h = h + self.embed(F.silu(emb)).reshape(*emb.shape[:1], -1, *([1] * (x.dim() - 2)))
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))
