"""The cycle check of research/cycle: zero error for an orthonormal layer, nonzero for a lossy one, a loss that reaches the weights."""

from __future__ import annotations

import torch

from research.cycle.check import CycleCheck
from tests.support import check, run


def layer() -> None:
    q = torch.linalg.qr(torch.randn(16, 8))[0].T  # 8 orthonormal rows over 16 inputs
    h = torch.randn(32, 16) @ q.T @ q  # inside the row space
    ok = CycleCheck(q, None)
    check(ok.unit_error(h).abs().max() < 1e-4, "a layer with orthonormal rows returns what it was given")
    lossy = CycleCheck(torch.randn(4, 16), None, torch.relu)
    check(lossy.unit_error(torch.randn(32, 16)).abs().mean() > 0.1, "a layer that throws information away does not")
    weight = torch.randn(8, 16, requires_grad=True)
    CycleCheck(weight, None, torch.relu).loss(torch.randn(32, 16)).backward()
    check(weight.grad is not None and weight.grad.abs().sum() > 0, "the round trip is a loss on the weights")


if __name__ == "__main__":
    run(layer)
