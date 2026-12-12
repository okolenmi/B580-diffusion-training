"""The cycle check of one layer: send its output back through the transposed weights, run the layer again, compare."""

from __future__ import annotations

import torch
from torch import Tensor


class CycleCheck:
    """``h_out = act(h_in W^T + b)``; ``back = scale * h_out W``; ``again = act(back W^T + b)``. The scale makes ``W (scale W^T)`` the identity on average, so a
    layer whose rows are orthonormal has no error and the error is not a matter of weight size."""

    def __init__(self, weight: Tensor, bias: Tensor | None, act=lambda x: x):
        self.weight, self.bias, self.act = weight, bias, act
        self.scale = (weight.shape[0] / weight.detach().pow(2).sum()).item()

    def forward(self, h_in: Tensor) -> Tensor:
        return self.act(torch.nn.functional.linear(h_in, self.weight, self.bias))

    def again(self, h_out: Tensor) -> Tensor:
        return self.forward(self.scale * h_out @ self.weight)

    def unit_error(self, h_in: Tensor, per_sample: bool = False) -> Tensor:
        """(samples, units): the output's change after the round trip, relative to the output's size (of the batch, or of each sample)."""
        out = self.forward(h_in)
        size = out.pow(2).mean(1, keepdim=True).sqrt() if per_sample else out.pow(2).mean().sqrt()
        return (self.again(out) - out) / (size + 1e-8)

    def loss(self, h_in: Tensor) -> Tensor:
        """The round trip as a loss on the weights (the target is held fixed)."""
        out = self.forward(h_in)
        return ((self.again(out.detach()) - out.detach()).pow(2).mean()) / (out.detach().pow(2).mean() + 1e-8)
