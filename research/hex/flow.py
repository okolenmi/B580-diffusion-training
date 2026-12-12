"""Rectified flow: the objective and the sampler, written for fields on any grid (noise and loss live where the cells are)."""

from __future__ import annotations

import torch
from torch import Tensor


class RectifiedFlow:
    """``x_t = (1 - t) x0 + t noise``; the network predicts the velocity ``noise - x0``. ``t`` is logit-normal, optionally shifted toward the noisy end."""

    def __init__(self, shift: float = 1.0, mean: float = 0.0, std: float = 1.0):
        self.shift, self.mean, self.std = shift, mean, std

    def warp(self, t: Tensor) -> Tensor:
        return self.shift * t / (1.0 + (self.shift - 1.0) * t)

    def draw(self, count: int, generator: torch.Generator) -> Tensor:
        return self.warp(torch.sigmoid(self.mean + self.std * torch.randn(count, generator=generator)))

    @staticmethod
    def mix(x0: Tensor, noise: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        t = t.reshape(-1, *([1] * (x0.dim() - 1))).to(x0.dtype)
        return (1.0 - t) * x0 + t * noise, noise - x0

    @staticmethod
    def loss(prediction: Tensor, target: Tensor, mask: Tensor | None) -> Tensor:
        error = (prediction.float() - target.float()).pow(2)
        if mask is None:
            return error.mean()
        mask = mask.to(error)
        return (error * mask).sum() / (mask.sum() * error.shape[0] * error.shape[1])

    @torch.no_grad()
    def sample(self, model, noise: Tensor, context: tuple[Tensor, Tensor], null: tuple[Tensor, Tensor], steps: int, guidance: float) -> Tensor:
        """Euler steps from pure noise to a clean field; ``guidance`` > 1 mixes in the prediction without the text."""
        times = self.warp(torch.linspace(1.0, 0.0, steps + 1, device=noise.device))
        x = noise
        for t, t_next in zip(times[:-1], times[1:]):
            tt = t.expand(x.shape[0])
            v = model(x, tt, *context)
            if guidance != 1.0:
                v0 = model(x, tt, *null)
                v = v0 + guidance * (v - v0)
            x = x + (t_next - t) * v.to(x.dtype)
        return x
