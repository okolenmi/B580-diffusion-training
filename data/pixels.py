"""What picture values mean: the networks' floats in [-1, 1], the 8 bits a file keeps, and how far two pictures are apart."""

from __future__ import annotations

import torch
from torch import Tensor


def to_uint8(pixels: Tensor) -> Tensor:
    """[-1, 1] floats (values outside are clipped) -> uint8."""
    return ((pixels.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)


def to_signed(stored: Tensor) -> Tensor:
    """uint8 -> floats in [-1, 1]."""
    return stored.float() / 127.5 - 1.0


def psnr(a: Tensor, b: Tensor, peak: float = 2.0) -> float:
    """Peak signal-to-noise ratio in dB; ``peak`` is the width of the value range (2 for [-1, 1], 255 for 8 bits)."""
    error = (a.float() - b.float()).pow(2).mean()
    return float(10 * torch.log10(peak * peak / error.clamp_min(1e-12)))
