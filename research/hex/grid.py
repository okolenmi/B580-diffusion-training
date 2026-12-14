"""The two grids a network can sit on, behind one interface, so the same U-Net is built on a square grid or a hexagonal lattice and the two are compared.

A grid says what its tensors look like (``(B, C, H, W)`` or ``(B, C, 2, I, J)``) and makes the layers that know the geometry: convolution, strided
convolution, up-sampling, normalization, attention tokens. Cells outside the picture (the lattice's margin) are kept at zero and left out of statistics and attention.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lattice import HexCells, HexLattice


class Grid(ABC):
    levels: int
    channels_dim: int = 1

    @abstractmethod
    def noise_shape(self, batch: int, channels: int, level: int = 0) -> tuple[int, ...]: ...

    @abstractmethod
    def mask(self, level: int) -> Tensor | None:
        """1 for cells inside the picture (broadcastable over ``(B, C, ...)``), or None when every cell is."""

    @abstractmethod
    def conv(self, cin: int, cout: int, level: int) -> nn.Module: ...

    @abstractmethod
    def down(self, cin: int, cout: int, level: int) -> nn.Module:
        """Level ``level`` -> ``level + 1``."""

    @abstractmethod
    def up(self, level: int) -> nn.Module:
        """Level ``level + 1`` -> ``level``."""

    @abstractmethod
    def pointwise(self, cin: int, cout: int) -> nn.Module: ...

    @abstractmethod
    def norm(self, channels: int, level: int, groups: int = 32) -> nn.Module: ...

    @abstractmethod
    def to_tokens(self, x: Tensor) -> Tensor:
        """(B, C, ...) -> (B, N, C)."""

    @abstractmethod
    def from_tokens(self, tokens: Tensor, like: Tensor) -> Tensor: ...

    def key_mask(self, level: int) -> Tensor | None:
        """Attention keys that exist: (N,) bool, or None."""
        mask = self.mask(level)
        return None if mask is None else mask.flatten().bool()

    @abstractmethod
    def from_square(self, square: Tensor) -> Tensor:
        """Picture-grid tensor (B, C, H, W) -> this grid's."""

    @abstractmethod
    def to_square(self, field: Tensor) -> Tensor: ...


class SquareGrid(Grid):
    def __init__(self, height: int, width: int, levels: int = 3):
        if height % (1 << levels) or width % (1 << levels):
            raise ValueError(f"a {height}x{width} grid cannot be halved {levels} times")
        self.height, self.width, self.levels = height, width, levels

    def noise_shape(self, batch, channels, level=0):
        return (batch, channels, self.height >> level, self.width >> level)

    def mask(self, level):
        return None

    def conv(self, cin, cout, level):
        return nn.Conv2d(cin, cout, 3, padding=1)

    def down(self, cin, cout, level):
        return nn.Conv2d(cin, cout, 3, stride=2, padding=1)

    def up(self, level):
        return nn.Upsample(scale_factor=2, mode="nearest")

    def pointwise(self, cin, cout):
        return nn.Conv2d(cin, cout, 1)

    def norm(self, channels, level, groups=32):
        return nn.GroupNorm(groups, channels)

    def to_tokens(self, x):
        return x.flatten(2).transpose(1, 2)

    def from_tokens(self, tokens, like):
        return tokens.transpose(1, 2).reshape(like.shape)

    def from_square(self, square):
        return square

    def to_square(self, field):
        return field


class HexConv(nn.Module):
    """The hexagonal 3x3: a cell and its six neighbours, the same seven weights everywhere. Per output cell that is 7 taps against a square kernel's 9, and
    nothing is computed for cells that are not there. The row neighbours are a 1x3 convolution over both arrays at once; the four neighbours in the rows
    above and below are a 2x2 convolution of the other array, shifted one way for the even array and the other for the odd."""

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.center = nn.Conv3d(cin, cout, (1, 1, 3), padding=(0, 0, 1))
        self.cross = nn.Conv2d(cin, cout, 2, bias=False)
        self.register_buffer("mask", mask[None, None], persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        even, odd = x[:, :, 0], x[:, :, 1]
        around = torch.stack((self.cross(F.pad(odd, (0, 1, 0, 1))), self.cross(F.pad(even, (1, 0, 1, 0)))), dim=2)
        return (self.center(x) + around) * self.mask.to(x.dtype)


class HexDown(nn.Module):
    """``HexConv`` evaluated only at the cells of the next coarser lattice (its even array is the fine even array at even rows and columns, its odd array the
    fine even array at odd ones), so it costs a quarter of a convolution followed by a subsample and reads the same seven neighbours."""

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.center = nn.Conv2d(cin, cout, (1, 3), stride=2)
        self.cross = nn.Conv2d(cin, cout, 2, stride=2, bias=False)
        self.register_buffer("mask", mask[None, None], persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        even, odd = x[:, :, 0], x[:, :, 1]
        half = even.shape[-2] // 2
        new_even = self.center(F.pad(even, (1, 1, 0, 0))) + self.cross(odd)
        new_odd = self.center(F.pad(even, (2, 0, 1, 0)))[:, :, :half] + self.cross(F.pad(odd, (1, 0, 1, 0)))
        return torch.stack((new_even, new_odd), dim=2) * self.mask.to(x.dtype)


class HexUp(nn.Module):
    """Straight-line interpolation onto the finer lattice, from a table: a point of the coarse lattice is copied, a point halfway along an edge is the mean of its ends."""

    def __init__(self, resampler, shape: tuple[int, int], mask: Tensor):
        super().__init__()
        self.resampler, self.shape = resampler, shape
        self.register_buffer("mask", mask[None, None], persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        out = self.resampler(x.flatten(2)).reshape(*x.shape[:2], 2, *self.shape)
        return out * self.mask.to(x.dtype)


class MaskedGroupNorm(nn.Module):
    """GroupNorm whose mean and variance come from the cells inside the picture only, so the margin of the arrays does not move the statistics."""

    def __init__(self, groups: int, channels: int, mask: Tensor, eps: float = 1e-5):
        super().__init__()
        self.groups, self.eps = groups, eps
        self.weight, self.bias = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels))
        self.register_buffer("mask", mask.reshape(1, 1, 1, -1), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        b, c = x.shape[:2]
        v = x.float().reshape(b, self.groups, c // self.groups, -1)
        n = self.mask.sum() * (c // self.groups)
        mean = (v * self.mask).sum((2, 3), keepdim=True) / n
        centered = (v - mean) * self.mask
        var = centered.pow(2).sum((2, 3), keepdim=True) / n
        out = ((v - mean) * torch.rsqrt(var + self.eps)).reshape(x.shape)
        shape = (1, c) + (1,) * (x.dim() - 2)
        return (out * self.weight.view(shape) + self.bias.view(shape)).to(x.dtype) * self.mask.reshape(1, 1, *x.shape[2:]).to(x.dtype)


class HexGrid(Grid):
    def __init__(self, lattice: HexLattice | HexCells):
        self.lattice, self.levels = lattice, lattice.levels

    def noise_shape(self, batch, channels, level=0):
        rows, columns = (n >> level for n in self.lattice.shape)
        return (batch, channels, 2, rows, columns)

    def mask(self, level):
        return self.lattice.mask(level)

    def conv(self, cin, cout, level):
        return HexConv(cin, cout, self.mask(level))

    def down(self, cin, cout, level):
        return HexDown(cin, cout, self.mask(level + 1))

    def up(self, level):
        return HexUp(self.lattice.up[level], tuple(n >> level for n in self.lattice.shape), self.mask(level))

    def pointwise(self, cin, cout):
        return nn.Conv3d(cin, cout, 1)

    def norm(self, channels, level, groups=32):
        return MaskedGroupNorm(groups, channels, self.mask(level))

    def to_tokens(self, x):
        return x.flatten(2).transpose(1, 2)

    def from_tokens(self, tokens, like):
        return tokens.transpose(1, 2).reshape(like.shape)

    def from_square(self, square):
        if isinstance(self.lattice, HexCells):
            raise TypeError("a tight hex picture is already on the lattice; convert pictures with research.hex.heximage")
        return self.lattice.sample(square)

    def to_square(self, field):
        if isinstance(self.lattice, HexCells):
            from .resampling import hex_to_square

            width, height = self.lattice.pixel_size
            return hex_to_square(field, self.lattice.positions(0), width, height, width, height, self.lattice.cutoff)
        return self.lattice.resample(field)
