"""Frozen weights stored as 6-bit: the format (the arithmetic is in ``sixbit_backends``). Inference only (no adapters, no merge)."""

from __future__ import annotations

from typing import override
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .frozen import FrozenQuantizer, QuantizeReport
from .sixbit_backends import GROUPS, SixbitBackend, make_sixbit_backend, shape_problem
from .weight import FrozenWeight


class SixbitFormat(FrozenWeight):
    label = "6-bit"
    NAMES = ("weight_lo", "weight_hi", "weight_scale")
    for_adapters = False  # the product is not differentiable without keeping the rebuilt weight

    def __init__(self, backend: SixbitBackend, group: int = 32):
        if group not in GROUPS:
            raise ValueError(f"6-bit group {group} is not one of {GROUPS}")
        super().__init__(backend)
        self.group = group

    def shape_problem(self, shape: Sequence[int]) -> str | None:
        return shape_problem(shape, self.group)

    def quantize(self, weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.backend.quantize(weight, self.group)

    @override
    def dense(self, tensors, shape, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        return self.backend.dequant(*tensors, self.group, dtype)

    @override
    def linear(self, x: Tensor, tensors, bias: Tensor | None, shape) -> Tensor:
        return self.backend.linear(x, *tensors, bias, self.group)

    def read_bytes(self, element_bytes: int) -> float:
        return 0.75 + 2 / self.group + 2 * element_bytes


def quantize_frozen(module: nn.Module, *, backend: str = "auto", device="cpu", min_params: int = 1 << 20, group: int = 32, move_to=None,
                    release=None) -> QuantizeReport:
    """Convert the eligible linear layers of ``module`` to 6-bit frozen weights. ``device`` is where it computes (decides ``auto``)."""
    return FrozenQuantizer(SixbitFormat(make_sixbit_backend(backend, device), group), min_params).run(module, move_to, release)
