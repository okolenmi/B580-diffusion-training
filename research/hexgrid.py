"""A hexagonal sampling lattice over square pictures, and the convolution that fits it.

Samples sit at ``a * (q + r/2, r * sqrt(3)/2)`` for integers ``q`` and ``r``; each has six neighbours at the same distance ``a``. They are stored in axial
form, an array indexed ``[r, q + q0]``, so an ordinary convolution runs on them and the lattice's six neighbours are the center and two of the four
corner taps of a 3x3 kernel (the other two are masked). The picture's rectangle becomes a slanted strip in the array; ``mask`` says which cells are inside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SQRT3_2 = math.sqrt(3.0) / 2.0
TAPS = ((0, 1, 1), (1, 1, 1), (1, 1, 0))  # kernel[dr + 1][dq + 1]: the (+1,+1) and (-1,-1) corners are the two that are not neighbours


def hex_kernel_mask() -> Tensor:
    return torch.tensor(TAPS, dtype=torch.float32)


@dataclass(frozen=True)
class HexLattice:
    """A hexagonal lattice covering an ``height`` x ``width`` square grid at the same sample density: ``spacing`` is chosen so a hexagon has the area of one pixel."""

    height: int
    width: int
    spacing: float = math.sqrt(2.0 / math.sqrt(3.0))

    @property
    def rows(self) -> int:
        return int((self.height - 1) / (self.spacing * SQRT3_2)) + 1

    @property
    def offset(self) -> int:
        return self.rows // 2 + 1

    @property
    def columns(self) -> int:
        return int((self.width - 1) / self.spacing) + 2 + self.offset

    def positions(self) -> tuple[Tensor, Tensor]:
        """(x, y) in square-pixel units of every cell of the axial array, shape (rows, columns)."""
        r = torch.arange(self.rows, dtype=torch.float32)[:, None]
        q = torch.arange(self.columns, dtype=torch.float32)[None, :] - self.offset
        return self.spacing * (q + r / 2), (self.spacing * SQRT3_2 * r).expand(self.rows, self.columns)

    def mask(self) -> Tensor:
        x, y = self.positions()
        return ((x >= 0) & (x <= self.width - 1) & (y >= 0) & (y <= self.height - 1)).float()

    def count(self) -> int:
        return int(self.mask().sum())

    def sample(self, square: Tensor, mode: str = "bilinear") -> Tensor:
        """(B, C, H, W) -> (B, C, rows, columns); cells outside the picture are zero."""
        x, y = self.positions()
        grid = torch.stack([2 * x / (self.width - 1) - 1, 2 * y / (self.height - 1) - 1], dim=-1)[None].expand(square.shape[0], -1, -1, -1)
        out = F.grid_sample(square, grid.to(square), mode=mode, padding_mode="border", align_corners=True)
        return out * self.mask().to(square)

    def resample(self, axial: Tensor, mode: str = "bilinear") -> Tensor:
        """(B, C, rows, columns) -> (B, C, H, W): the square grid read from the lattice, interpolating in axial coordinates."""
        j = torch.arange(self.width, dtype=torch.float32)[None, :]
        i = torch.arange(self.height, dtype=torch.float32)[:, None]
        r = (i / (self.spacing * SQRT3_2)).expand(self.height, self.width)
        k = j / self.spacing - r / 2 + self.offset
        grid = torch.stack([2 * k / (self.columns - 1) - 1, 2 * r / (self.rows - 1) - 1], dim=-1)[None].expand(axial.shape[0], -1, -1, -1)
        return F.grid_sample(axial, grid.to(axial), mode=mode, padding_mode="border", align_corners=True)

    def round_trip(self, square: Tensor, mode: str = "bilinear") -> Tensor:
        return self.resample(self.sample(square, mode), mode)


class HexConv2d(nn.Conv2d):
    """A 3x3 convolution on axial arrays that sees the six neighbours and the center, and keeps the cells outside the picture at zero."""

    def __init__(self, in_channels: int, out_channels: int, mask: Tensor | None = None, **kwargs):
        super().__init__(in_channels, out_channels, 3, padding=1, **kwargs)
        self.register_buffer("taps", hex_kernel_mask()[None, None])
        self.register_buffer("inside", mask[None, None].float() if mask is not None else torch.ones(1, 1, 1, 1))
        with torch.no_grad():
            self.weight.mul_(self.taps)

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(x, self.weight * self.taps, self.bias, padding=1) * self.inside.to(x)
