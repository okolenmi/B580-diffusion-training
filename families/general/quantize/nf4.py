"""Frozen weights stored as NF4: the autograd op and the format (the arithmetic is in ``nf4_backends``)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .frozen import FrozenQuantizer, QuantizeReport
from .nf4_backends import Nf4Backend, make_nf4_backend, shape_problem
from .weight import FrozenWeight


class Nf4LinearFn(torch.autograd.Function):
    """``x @ W.T + bias`` against an NF4 weight, rebuilt (dequantized) for the call and dropped again; backward rebuilds it once more.

    Only the quantized tensors are kept for backward, so the memory the format saves stays saved. The weight is frozen: only ``dL/dx`` returns.
    """

    @staticmethod
    def forward(ctx, x: Tensor, packed: Tensor, absmax: Tensor, scale: Tensor | None, offset: Tensor | None, bias: Tensor | None,
                backend: Nf4Backend, shape: tuple[int, ...]) -> Tensor:
        ctx.backend, ctx.shape, ctx.dtype = backend, shape, x.dtype
        ctx.save_for_backward(packed, absmax, scale, offset)
        weight = backend.dequant(packed, absmax, scale, offset, shape, x.dtype)
        return F.linear(x, weight, None if bias is None else bias.to(x.dtype))

    @staticmethod
    def backward(ctx, grad: Tensor):
        packed, absmax, scale, offset = ctx.saved_tensors
        weight = ctx.backend.dequant(packed, absmax, scale, offset, ctx.shape, grad.dtype)
        return (grad @ weight).to(ctx.dtype), None, None, None, None, None, None, None


class Nf4Format(FrozenWeight):
    label = "nf4"
    NAMES = ("weight_nf4", "weight_absmax", "weight_scale", "weight_offset")

    def __init__(self, backend: Nf4Backend, double_quant: bool = False):
        super().__init__(backend)
        self.double_quant = double_quant

    def shape_problem(self, shape: Sequence[int]) -> str | None:
        return shape_problem(shape)

    def quantize(self, weight: Tensor) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        return self.backend.quantize(weight, self.double_quant)

    def dense(self, tensors, shape, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        return self.backend.dequant(*tensors, tuple(shape), dtype)

    def linear(self, x: Tensor, tensors, bias: Tensor | None, shape) -> Tensor:
        return Nf4LinearFn.apply(x, *tensors, bias, self.backend, tuple(shape))

    def read_bytes(self, element_bytes: int) -> float:
        return 0.5625 + 2 * element_bytes  # the packed weight read, then the rebuilt one written and read


def quantize_frozen(module: nn.Module, *, backend: str = "auto", device="cpu", min_params: int = 1 << 20, double_quant: bool = False,
                    move_to=None) -> QuantizeReport:
    """Convert the eligible linear layers of ``module`` to NF4 frozen weights. ``device`` is where it computes (decides ``auto``)."""
    return FrozenQuantizer(Nf4Format(make_nf4_backend(backend, device), double_quant), min_params).run(module, move_to)
