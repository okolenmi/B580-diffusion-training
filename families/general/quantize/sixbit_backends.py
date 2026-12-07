"""The arithmetic behind 6-bit frozen weights: along a row, groups of weights share one fp16 scale and each weight is a signed 6-bit integer.

A weight ``[N, K]`` (K a multiple of the group) is stored as three tensors:

* ``q_lo`` uint8 ``[N, K/2]``: the low four bits of two neighbours, the even index in the low nibble;
* ``q_hi`` uint8 ``[N, K/4]``: the high two bits of four neighbours, index ``4j + i`` at bits ``2i..2i+1``;
* ``scale`` fp16 ``[N, K/group]``: absmax / 31 of the group, rounded to fp16.

The code ``u`` of a weight is 0..63 and its value is ``(u - 32) * scale``, so the codes in use are -31..31 and the largest weight of a group is exact.
A group of zeros has scale 0 and dequantizes to zeros. The two planes keep every load of a fused kernel aligned (no code straddles a byte).

The torch codec is the reference. A fused kernel must match it bit for bit: the product is one fp32 multiplication followed by one cast, and
``tests/data/sixbit_vector.json`` pins the bytes. Quantizing is done once per layer, in torch.
"""

from __future__ import annotations

import importlib

import torch
import torch.nn.functional as F
from torch import Tensor

GROUPS = (32, 64, 128)  # the group sizes a fused kernel is built for
CHUNK_ELEMENTS = 1 << 24  # weights quantized per pass: 64 MB of float32 temporaries each
SMALL_ROWS = 16  # at most this many activation rows may take the kernel's fused linear (decoding); more run as dequantize + matmul


def shape_problem(weight_shape, group: int) -> str | None:
    if len(weight_shape) != 2:
        return f"a {len(weight_shape)}-dimensional weight"
    return None if weight_shape[1] % group == 0 else f"{weight_shape[1]} columns is not a multiple of {group}"


class SixbitCodec:
    """Quantize and dequantize with plain torch operations; exact, any device."""

    @staticmethod
    def quantize(weight: Tensor, group: int) -> tuple[Tensor, Tensor, Tensor]:
        """``weight`` ``[N, K]`` -> ``(q_lo, q_hi, scale)``; round half to even, codes clamped to -32..31."""
        if group not in GROUPS:
            raise ValueError(f"6-bit group {group} is not one of {GROUPS}")
        problem = shape_problem(weight.shape, group)
        if problem is not None:
            raise ValueError(f"cannot store this weight as 6-bit: {problem}")
        n, k = weight.shape
        weight = weight.detach()
        q_lo = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
        q_hi = torch.empty((n, k // 4), dtype=torch.uint8, device=weight.device)
        scale = torch.empty((n, k // group), dtype=torch.float16, device=weight.device)
        step = max(1, CHUNK_ELEMENTS // k)  # rows are independent, so a slice gives the same bytes as the whole and its float temporaries stay small
        for start in range(0, n, step):
            rows = slice(start, min(n, start + step))
            q_lo[rows], q_hi[rows], scale[rows] = SixbitCodec._quantize_rows(weight[rows], group)
        return q_lo, q_hi, scale

    @staticmethod
    def _quantize_rows(weight: Tensor, group: int) -> tuple[Tensor, Tensor, Tensor]:
        n, k = weight.shape
        blocks = weight.float().reshape(n, k // group, group)
        scale = (blocks.abs().amax(dim=2) / 31).to(torch.float16)
        stored = scale.float().unsqueeze(2)  # rounded with the stored scale, so the error is that of what dequantization uses
        codes = torch.round(blocks / torch.where(stored == 0, torch.ones_like(stored), stored)).clamp(-32, 31)
        codes = torch.where(stored == 0, torch.zeros_like(codes), codes)
        u = (codes + 32).to(torch.uint8).reshape(n, k)
        q_lo = (u[:, 0::2] & 15) | ((u[:, 1::2] & 15) << 4)
        high = (u >> 4).reshape(n, k // 4, 4)
        q_hi = high[..., 0] | (high[..., 1] << 2) | (high[..., 2] << 4) | (high[..., 3] << 6)
        return q_lo, q_hi, scale

    @staticmethod
    def dequant(q_lo: Tensor, q_hi: Tensor, scale: Tensor, group: int, dtype: torch.dtype) -> Tensor:
        n, k = q_lo.shape[0], q_lo.shape[1] * 2
        low = torch.stack([q_lo & 15, q_lo >> 4], dim=2).reshape(n, k)
        high = torch.stack([(q_hi >> shift) & 3 for shift in (0, 2, 4, 6)], dim=2).reshape(n, k)
        codes = (low | (high << 4)).float() - 32
        return (codes * scale.float().repeat_interleave(group, dim=1)).to(dtype)


class SixbitBackend:
    name = "?"
    codec = SixbitCodec

    def problem(self) -> str | None:
        return None

    def quantize(self, weight: Tensor, group: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.codec.quantize(weight, group)

    def dequant(self, q_lo: Tensor, q_hi: Tensor, scale: Tensor, group: int, dtype: torch.dtype) -> Tensor:
        raise NotImplementedError

    def linear(self, x: Tensor, q_lo: Tensor, q_hi: Tensor, scale: Tensor, bias: Tensor | None, group: int) -> Tensor:
        """``x @ W.T + bias`` against the stored weight. The weight is rebuilt for the call and dropped again."""
        return F.linear(x, self.dequant(q_lo, q_hi, scale, group, x.dtype), None if bias is None else bias.to(x.dtype))


class TorchSixbitBackend(SixbitBackend):
    name = "torch"

    def dequant(self, q_lo, q_hi, scale, group, dtype):
        return self.codec.dequant(q_lo, q_hi, scale, group, dtype)


class XpuKernelsSixbitBackend(TorchSixbitBackend):
    """The fused kernels of ``xpu_kernels.triton.sixbit`` where they can run; the torch chain otherwise.

    The module must offer ``usable(q_lo) -> bool`` (an accelerator tensor it can read), ``dequant_sixbit(q_lo, q_hi, scale, group, dtype)``
    returning the dense ``[N, K]`` weight, and may offer ``linear_sixbit(x, q_lo, q_hi, scale, bias, group)`` for at most ``SMALL_ROWS``
    activation rows, which reads the 6-bit weight directly and never builds the dense one.
    """

    name = "xpu_kernels"

    def __init__(self):
        self._module = None

    def problem(self) -> str | None:
        try:
            module = importlib.import_module("xpu_kernels.triton.sixbit")
        except ImportError as error:
            return f"the xpu-kernels package with its 6-bit kernel is not importable ({error}); pip install -U xpu-kernels"
        if not hasattr(module, "dequant_sixbit") or not hasattr(module, "usable"):
            return "xpu_kernels.triton.sixbit lacks dequant_sixbit or usable; pip install -U xpu-kernels"
        self._module = module
        return None

    def dequant(self, q_lo, q_hi, scale, group, dtype):
        if self._module is not None and dtype in (torch.bfloat16, torch.float16, torch.float32) and self._module.usable(q_lo):
            return self._module.dequant_sixbit(q_lo, q_hi, scale, group, dtype)
        return super().dequant(q_lo, q_hi, scale, group, dtype)

    def linear(self, x, q_lo, q_hi, scale, bias, group):
        fused = getattr(self._module, "linear_sixbit", None)
        if fused is not None and x.dtype in (torch.bfloat16, torch.float16) and x.numel() // x.shape[-1] <= SMALL_ROWS and self._module.usable(q_lo):
            return fused(x, q_lo, q_hi, scale, bias, group)
        return super().linear(x, q_lo, q_hi, scale, bias, group)


def make_sixbit_backend(choice: str, device) -> SixbitBackend:
    """``auto`` is the fused kernels on an XPU when the package loads, otherwise torch; ``xpu_kernels`` insists on them."""
    if choice not in ("auto", "xpu_kernels", "torch"):
        raise ValueError(f"unknown 6-bit backend {choice!r}; choose auto, xpu_kernels or torch")
    if choice == "torch" or (choice == "auto" and torch.device(device).type != "xpu"):
        return TorchSixbitBackend()
    backend = XpuKernelsSixbitBackend()
    problem = backend.problem()
    if problem is not None:
        if choice == "xpu_kernels":
            raise RuntimeError(f"6-bit backend xpu_kernels: {problem}")
        return TorchSixbitBackend()
    return backend
