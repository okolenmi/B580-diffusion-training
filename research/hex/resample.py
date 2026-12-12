"""Moving a field between two sets of points: each target point is a weighted sum of the source points near it."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor


def jinc(u: Tensor) -> Tensor:
    """2 J1(pi u) / (pi u): the profile of an ideal low-pass over a disc, which is what a hexagonal lattice's band is closest to (a sinc is only right along one axis)."""
    v = math.pi * u
    return torch.where(v.abs() < 1e-6, torch.ones_like(v), 2 * torch.special.bessel_j1(v) / v.clamp(min=1e-6))


def lanczos_jinc(r: Tensor, cutoff: float, lobes: float = 3.0) -> Tensor:
    """The radial kernel of an ideal low-pass at ``cutoff`` cycles per pixel, windowed to ``lobes`` zero crossings' worth of distance."""
    u = 2.0 * cutoff * r
    return torch.where(u < lobes, jinc(u) * jinc(u / lobes), torch.zeros_like(u))


def tent(r: Tensor) -> Tensor:
    """Linear fall-off to zero at one scale: the interpolation a bilinear resize amounts to."""
    return (1.0 - r).clamp(min=0.0)


def lanczos_square(delta: Tensor, cutoff: float, lobes: float = 3.0) -> Tensor:
    """The product of two 1-D windowed sincs: the ideal low-pass over the square band |fx|, |fy| <= cutoff, which is the band of square pixels."""
    u = 2.0 * cutoff * delta.abs()
    axis = torch.where(u < lobes, torch.sinc(u) * torch.sinc(u / lobes), torch.zeros_like(u))
    return axis[..., 0] * axis[..., 1]


class Resampler:
    """``out[..., n] = sum_k weight[n, k] * x[..., index[n, k]]`` over the flattened points. The tables are built once from the two point sets."""

    def __init__(self, index: Tensor, weight: Tensor):
        self.index, self.weight = index, weight
        self._moved: dict[str, tuple[Tensor, Tensor]] = {}

    @classmethod
    def build(cls, targets: Tensor, sources: Tensor, kernel: Callable[[Tensor], Tensor], radius: float, density: float, chunk: int = 2048) -> Resampler:
        """``targets`` (N, 2) and ``sources`` (M, 2) are positions in one length unit; the kernel is given the offsets (N, K, 2) and cut at distance ``radius``;
        ``density`` is the sources per unit area, which sizes how many are looked at. Weights of a target sum to one, so a border target
        with fewer sources around it is still a weighted mean of them, and a target with none takes the nearest."""
        k = min(len(sources), int(math.pi * radius ** 2 * density * 1.3) + 4)
        indices, weights = [], []
        for start in range(0, len(targets), chunk):
            part = targets[start:start + chunk]
            distance, near = torch.cdist(part.double(), sources.double()).topk(k, dim=1, largest=False)
            inside = distance <= radius
            inside[:, 0] = True  # the nearest source always counts, so no target is left without one
            w = kernel((sources[near] - part[:, None, :]).float()) * inside
            total = w.sum(1, keepdim=True)
            w = torch.where(total.abs() > 1e-6, w / total.where(total.abs() > 1e-6, torch.ones_like(total)), (torch.arange(k) == 0).float().expand_as(w))
            indices.append(near)
            weights.append(w)
        return cls(torch.cat(indices), torch.cat(weights))

    def to(self, device) -> tuple[Tensor, Tensor]:
        key = str(device)
        if key not in self._moved:
            self._moved[key] = (self.index.to(device), self.weight.to(device))
        return self._moved[key]

    def __call__(self, x: Tensor) -> Tensor:
        """(..., M) -> (..., N)."""
        index, weight = self.to(x.device)
        out = None
        for k in range(index.shape[1]):
            term = x.index_select(-1, index[:, k]) * weight[:, k].to(x.dtype)
            out = term if out is None else out + term
        return out
