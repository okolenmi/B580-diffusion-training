"""Frozen weights stored as 6-bit: the module for plain linears and the pass that converts a network. Inference only (no adapters, no merge)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..adapters.layers import AdaptedLinear
from .frozen import FrozenQuantizer
from .sixbit_backends import GROUPS, SixbitBackend, make_sixbit_backend, shape_problem


class SixbitLinear(nn.Module):
    """A frozen ``nn.Linear`` that keeps its weight as 6-bit codes."""

    def __init__(self, original: nn.Linear, backend: SixbitBackend, group: int = 32):
        super().__init__()
        self.in_features, self.out_features, self.group, self.backend = original.in_features, original.out_features, group, backend
        q_lo, q_hi, scale = backend.quantize(original.weight, group)
        self.register_buffer("weight_lo", q_lo)
        self.register_buffer("weight_hi", q_hi)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("bias", original.bias.detach() if original.bias is not None else None)

    @property
    def stored_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.weight_lo, self.weight_hi, self.weight_scale))

    def forward(self, x: Tensor) -> Tensor:
        return self.backend.linear(x, self.weight_lo, self.weight_hi, self.weight_scale, self.bias, self.group)


class SixbitQuantizer(FrozenQuantizer):
    label = "sixbit"

    def __init__(self, backend: SixbitBackend, min_params: int = 1 << 20, group: int = 32):
        if group not in GROUPS:
            raise ValueError(f"6-bit group {group} is not one of {GROUPS}")
        super().__init__(backend, min_params)
        self.group = group

    def shape_problem(self, weight_shape) -> str | None:
        return shape_problem(weight_shape, self.group)

    def _why_not(self, layer: nn.Module) -> str | None:
        if isinstance(layer, AdaptedLinear):
            return "an adapted layer keeps its own base weight"
        return super()._why_not(layer)

    def weight_error(self, weight) -> float:
        tensors = self.backend.quantize(weight, self.group)
        dense = self.backend.dequant(*tensors, self.group, torch.float32)
        return ((dense - weight.float()).norm() / weight.float().norm()).item()

    def convert_adapted(self, layer: AdaptedLinear) -> int:
        raise NotImplementedError("a 6-bit base for adapted layers is not built")

    def replacement(self, layer: nn.Linear) -> tuple[nn.Module, int]:
        module = SixbitLinear(layer, self.backend, self.group)
        return module, module.stored_bytes


def quantize_frozen(module: nn.Module, *, backend: str = "auto", device="cpu", min_params: int = 1 << 20, group: int = 32, move_to=None, release=None):
    """Convert the eligible linear layers of ``module`` to 6-bit frozen weights. ``device`` is where it computes (decides ``auto``)."""
    return SixbitQuantizer(make_sixbit_backend(backend, device), min_params, group).run(module, move_to, release)
