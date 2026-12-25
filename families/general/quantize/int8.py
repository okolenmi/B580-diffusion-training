"""Frozen weights stored in int8: the autograd op and the format (the arithmetic is in ``int8_backends``)."""

from __future__ import annotations

from typing import override
import warnings
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .frozen import FrozenQuantizer, QuantizeReport
from .int8_backends import Int8Backend, make_int8_backend, shape_problem
from .weight import FrozenWeight


class Int8LinearFn(torch.autograd.Function):
    """``x @ W.T + bias`` against an int8 weight. The weight is frozen, so backward only returns ``dL/dx``.

    ``dL/dx = dL/dy @ W``. ``dense`` rebuilds this one layer's bf16 weight and drops it again, so the memory the
    quantization saved stays saved, and gives the exact gradient of the int8 network. ``int8`` keeps the weight in int8
    and quantizes ``dL/dy`` instead: no dense weight at all, a little more gradient error.
    """

    @staticmethod
    def forward(ctx, x: Tensor, w8: Tensor, scale: Tensor, bias: Tensor | None, backend: Int8Backend, grad: str) -> Tensor:
        ctx.backend, ctx.dtype, ctx.grad = backend, x.dtype, grad
        ctx.save_for_backward(w8, scale)
        return backend.linear(x, w8, scale, bias)

    @staticmethod
    def backward(ctx, grad: Tensor):
        w8, scale = ctx.saved_tensors
        if ctx.grad == "int8":
            dx = ctx.backend.dx_int8(grad, w8, scale)
        else:
            dense = ctx.backend.dequant(w8, scale)
            dx = grad.to(dense.dtype) @ dense
        return dx.to(ctx.dtype), None, None, None, None, None


class Int8Format(FrozenWeight):
    label = "int8"
    NAMES = ("weight_int8", "weight_scale")
    low_precision = True
    GRADS = ("dense", "int8")

    def __init__(self, backend: Int8Backend, grad: str = "dense"):
        if grad not in self.GRADS:
            raise ValueError(f"unknown int8 gradient path {grad!r}; choose from {self.GRADS}")
        super().__init__(backend)
        self.grad = grad
        self._warned = False

    def shape_problem(self, shape: Sequence[int]) -> str | None:
        return shape_problem(shape)

    def quantize(self, weight: Tensor) -> tuple[Tensor, Tensor]:
        return self.backend.prepare(weight)

    @override
    def dense(self, tensors, shape, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        return self.backend.dequant(*tensors).to(dtype)

    def linear(self, x: Tensor, tensors, bias: Tensor | None, shape) -> Tensor:
        w8, scale = tensors
        problem = self.backend.call_problem(x, w8)
        if problem is None:
            return Int8LinearFn.apply(x, w8, scale, bias, self.backend, self.grad)
        if not self._warned:
            self._warned = True
            warnings.warn(f"int8 linear falls back to the dense weight: {problem}", stacklevel=3)
        return F.linear(x, self.dense(tensors, shape, x.dtype), None if bias is None else bias.to(x.dtype))

    @override
    def read_bytes(self, element_bytes: int) -> float:
        return 1.0


def quantize_frozen(module: nn.Module, *, backend: str = "auto", device="cpu", min_params: int = 1 << 20, grad: str = "dense", move_to=None) -> QuantizeReport:
    """Convert the eligible linear layers of ``module`` to int8 frozen weights. ``device`` is where it computes (decides ``auto``)."""
    return FrozenQuantizer(Int8Format(make_int8_backend(backend, device), grad), min_params).run(module, move_to)
