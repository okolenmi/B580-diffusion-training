"""A toy denoiser on data with a known structure, so what 'structured input' means is not a guess."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .check import CycleCheck


class Source:
    """Points on a ``k``-dimensional subspace of R^``dim`` (a mixture of a few clusters); noise is isotropic."""

    def __init__(self, dim: int = 64, k: int = 6, clusters: int = 4, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.dim, self.k = dim, k
        self.basis = torch.linalg.qr(torch.randn(dim, k, generator=g))[0] * 3.0
        self.centres = torch.randn(clusters, k, generator=g) * 1.5

    def clean(self, n: int, g: torch.Generator) -> Tensor:
        z = self.centres[torch.randint(0, len(self.centres), (n,), generator=g)] + torch.randn(n, self.k, generator=g) * 0.5
        return z @ self.basis.T

    def noisy(self, x: Tensor, sigma: float, g: torch.Generator) -> Tensor:
        return x + sigma * torch.randn(x.shape, generator=g)


class Denoiser(nn.Module):
    """An MLP; ``checks`` gives a ``CycleCheck`` per layer for the input that layer saw."""

    def __init__(self, dim: int = 64, width: int = 128):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, width), nn.Linear(width, width), nn.Linear(width, dim)])
        self.acts = [torch.relu, torch.relu, lambda x: x]

    def forward(self, y: Tensor, keep: list | None = None) -> Tensor:
        h = y
        for layer, act in zip(self.layers, self.acts):
            if keep is not None:
                keep.append(h)
            h = act(layer(h))
        return h

    def checks(self) -> list[CycleCheck]:
        return [CycleCheck(l.weight, l.bias, a) for l, a in zip(self.layers, self.acts)]
