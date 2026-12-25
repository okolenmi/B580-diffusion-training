"""A toy denoiser on data with a known structure, so what 'structured input' means is not a guess."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn

from .check import CycleCheck

SIGMA = 0.8  # the noise the denoiser is trained at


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
        for layer, act in zip(self.layers, self.acts, strict=True):
            if keep is not None:
                keep.append(h)
            h = act(layer(h))
        return h

    def checks(self) -> list[CycleCheck]:
        return [CycleCheck(layer.weight, layer.bias, act) for layer, act in zip(self.layers, self.acts, strict=True)]


def mse(net: Denoiser, y: Tensor, x: Tensor) -> float:
    with torch.no_grad():
        return float((net(y) - x).pow(2).mean())


def unit_costs(net: Denoiser, layer: nn.Linear, y: Tensor, x: Tensor) -> Tensor:
    """For every unit of ``layer``, how much the error grows when the unit is taken away."""
    base = mse(net, y, x)
    costs = torch.zeros(layer.out_features)
    for i in range(layer.out_features):
        weight, bias = layer.weight[i].detach().clone(), layer.bias[i].detach().clone()
        with torch.no_grad():
            layer.weight[i], layer.bias[i] = 0, 0
        costs[i] = mse(net, y, x) - base
        with torch.no_grad():
            layer.weight[i], layer.bias[i] = weight, bias
    return costs


class ToyRun:
    """One seeded training of the toy denoiser; a subclass says how it trains. ``decay`` shrinks the incoming weights of units by their share of an
    error each step, ``uniform`` shrinks all units alike (the control for it)."""

    def __init__(self, seed: int, steps: int, batch: int, beta: float = 0.0, decay: float = 0.0, uniform: bool = False, source_seed: int = 0):
        self.source, self.steps, self.batch = Source(seed=source_seed), steps, batch
        self.beta, self.decay, self.uniform = beta, decay, uniform
        torch.manual_seed(seed)
        self.net = Denoiser()
        self.g = torch.Generator().manual_seed(seed + 100)

    def draw(self) -> Tensor:
        """The clean points of one step."""
        return self.source.clean(self.batch, self.g)

    def shrink(self, layer: nn.Linear, unit_error: Callable[[], Tensor]) -> None:
        with torch.no_grad():
            error = torch.ones(layer.out_features) if self.uniform else unit_error()
            layer.weight.mul_(1 - self.decay * (error / (error.mean() + 1e-8))[:, None])

    def error(self, sigma: float = SIGMA, n: int = 4096) -> float:
        """On points never trained on, the same for every run."""
        g = torch.Generator().manual_seed(7)
        x = self.source.clean(n, g)
        return mse(self.net, self.source.noisy(x, sigma, g), x)
