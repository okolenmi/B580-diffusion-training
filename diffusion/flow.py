"""Rectified flow (Cosmos / Anima style): a straight line between data and noise.

``x_s = (1 - s) * x0 + s * noise`` for ``s`` in [0, 1]; the network predicts the velocity
``noise - x0``. Defaults for shift and sampling are the commonly published ones and are
unverified for Anima until measured (docs/internals/anima-model-facts.md).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

SAMPLERS = ("uniform", "sigmoid", "logit_normal", "cosmap")


def shift_sigma(s: Tensor, shift: float) -> Tensor:
    """Push mass toward noise for large images: s' = shift*s / (1 + (shift-1)*s)."""
    if shift == 1.0:
        return s
    return shift * s / (1.0 + (shift - 1.0) * s)


def unshift_sigma(s: Tensor, shift: float) -> Tensor:
    """Inverse of ``shift_sigma``."""
    if shift == 1.0:
        return s
    return s / (shift - (shift - 1.0) * s)


def _cdf(mode: str, p: Tensor, scale: float) -> Tensor:
    """Probability that the sampler's draw (before the shift) is at most ``p``."""
    if mode == "uniform":
        return p
    if mode in ("sigmoid", "logit_normal"):
        return torch.special.ndtr(torch.logit(p.clamp(0.0, 1.0), eps=None) / scale)
    return (2.0 / math.pi) * torch.atan(1.0 / (1.0 - p) - 1.0)


def _quantile(mode: str, u: Tensor, scale: float) -> Tensor:
    if mode == "uniform":
        return u
    if mode in ("sigmoid", "logit_normal"):
        return torch.sigmoid(torch.special.ndtri(u) * scale)
    return 1.0 - 1.0 / (torch.tan(math.pi * u / 2.0) + 1.0)


def sample_sigma(n: int, mode: str = "sigmoid", *, shift: float = 1.0, scale: float = 1.0,
                 generator: torch.Generator | None = None, device="cpu", low: float = 0.0, high: float = 1.0) -> Tensor:
    """Draw ``n`` flow positions in (0, 1), from the sampler's distribution cut to ``[low, high]`` (after the shift).

    The cut is made on the cumulative probability, so the shape of the distribution inside the range is kept."""
    if mode not in SAMPLERS:
        raise ValueError(f"unknown flow sampler {mode!r}; choose from {SAMPLERS}")
    edges = unshift_sigma(torch.tensor([low, high], dtype=torch.float64).clamp(0.0, 1.0), shift)
    u_low, u_high = (_cdf(mode, p, scale).item() for p in edges)
    tiny = 1e-7
    u = u_low + torch.rand(n, generator=generator, device=device) * (u_high - u_low)
    s = shift_sigma(_quantile(mode, u.clamp(tiny, 1.0 - tiny), scale), shift)
    return s.clamp(max(low, 1e-5), min(high, 1.0 - 1e-5))


class FlowObjective:
    """The training objective of a rectified-flow model: the target is ``noise - x0``.

    ``shift`` pushes the drawn positions toward noise, ``scale`` is the spread of the sigmoid / logit-normal samplers. The
    ``sigma`` a sample reports is the noise-to-signal ratio ``s / (1 - s)``, the scale loss weightings are written for.
    """

    OPTIONS = ("shift", "scale")
    SHIFT = 1.0  # used when none is given; a family states the one its model is sampled with
    prediction = "velocity"
    timestep_modes = SAMPLERS
    steps = 1000

    def __init__(self, shift: float | None = None, scale: float | None = None):
        self.shift = self.SHIFT if shift is None else float(shift)
        self.scale = 1.0 if scale is None else float(scale)
        if self.shift <= 0 or self.scale <= 0:
            raise ValueError("shift and scale must be positive")

    @property
    def t_range(self) -> tuple[float, float]:
        return 0.0, 1.0

    def sample_t(self, n: int, mode: str, low: float, high: float, generator: torch.Generator | None = None) -> Tensor:
        """Flow positions after the shift, cut to ``[low, high]``."""
        return sample_sigma(n, mode, shift=self.shift, scale=self.scale, generator=generator, low=low, high=high)

    def noisy(self, x0: Tensor, noise: Tensor, t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(network input, velocity target, noise-to-signal ratio) for flow positions ``t``."""
        s = t.float().clamp(0.0, 1.0 - 1e-5)
        at = s.to(x0.dtype).view(-1, *([1] * (x0.ndim - 1)))
        return (1.0 - at) * x0 + at * noise, noise - x0, s / (1.0 - s)

    def to_x0(self, prediction: Tensor, x_in: Tensor, sigma: Tensor) -> Tensor:
        """The clean latent that ``prediction`` means for the network input ``x_in``; ``sigma`` as ``noisy`` returned it."""
        s = (sigma / (1.0 + sigma)).to(x_in.dtype).view(-1, *([1] * (x_in.ndim - 1)))
        return x_in - s * prediction
