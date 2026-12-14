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
        self.masked = bool((mask != 1).any())  # a tight patch has no margin cells: multiplying by its all-ones mask would only cost time

    def forward(self, x: Tensor) -> Tensor:
        even, odd = x[:, :, 0], x[:, :, 1]
        around = torch.stack((self.cross(F.pad(odd, (0, 1, 0, 1))), self.cross(F.pad(even, (1, 0, 1, 0)))), dim=2)
        b, c, p, r, j = x.shape
        core = F.conv2d(x.permute(0, 2, 1, 3, 4).reshape(b * p, c, r, j), self.center.weight.squeeze(2), self.center.bias, padding=(0, 1))
        core = core.reshape(b, p, -1, r, j).permute(0, 2, 1, 3, 4)
        out = core + around
        return out * self.mask.to(x.dtype) if self.masked else out


class HexDown(nn.Module):
    """``HexConv`` evaluated only at the cells of the next coarser lattice (its even array is the fine even array at even rows and columns, its odd array the
    fine even array at odd ones), so it costs a quarter of a convolution followed by a subsample and reads the same seven neighbours."""

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.center = nn.Conv2d(cin, cout, (1, 3), stride=2)
        self.cross = nn.Conv2d(cin, cout, 2, stride=2, bias=False)
        self.register_buffer("mask", mask[None, None], persistent=False)
        self.masked = bool((mask != 1).any())

    def forward(self, x: Tensor) -> Tensor:
        even, odd = x[:, :, 0], x[:, :, 1]
        half = even.shape[-2] // 2
        new_even = self.center(F.pad(even, (1, 1, 0, 0))) + self.cross(odd)
        new_odd = self.center(F.pad(even, (2, 0, 1, 0)))[:, :, :half] + self.cross(F.pad(odd, (1, 0, 1, 0)))
        out = torch.stack((new_even, new_odd), dim=2)
        return out * self.mask.to(x.dtype) if self.masked else out


class HexUp(nn.Module):
    """Straight-line interpolation onto the finer lattice, from a table: a point of the coarse lattice is copied, a point halfway along an edge is the mean of its ends."""

    def __init__(self, resampler, shape: tuple[int, int], mask: Tensor):
        super().__init__()
        self.shape = shape
        self.register_buffer("mask", mask[None, None], persistent=False)
        self.masked = bool((mask != 1).any())
        # The gather table holds six taps, but a coarse lattice (spacing 2a) has at most two points within
        # one fine spacing of any fine point: itself, or the two ends of an edge. The rest are exact zeros
        # the generic resampler still gathers and multiplies by, forward and backward. Keep the two.
        self.resampler = None
        index, weight = resampler.index, resampler.weight
        if weight.shape[1] >= 2 and bool((weight[:, 2:] == 0).all()):
            self.register_buffer("up_index0", index[:, 0].clone(), persistent=False)
            self.register_buffer("up_index1", index[:, 1].clone(), persistent=False)
            self.register_buffer("up_weight0", weight[:, 0].clone(), persistent=False)
            self.register_buffer("up_weight1", weight[:, 1].clone(), persistent=False)
        elif weight.shape[1] == 1:
            self.register_buffer("up_index0", index[:, 0].clone(), persistent=False)
            self.register_buffer("up_index1", index[:, 0].clone(), persistent=False)
            self.register_buffer("up_weight0", weight[:, 0].clone(), persistent=False)
            self.register_buffer("up_weight1", torch.zeros_like(weight[:, 0]), persistent=False)
        else:
            self.resampler = resampler

    def forward(self, x: Tensor) -> Tensor:
        flat = x.flatten(2)
        if self.resampler is not None:
            out = self.resampler(flat)
        else:
            out = flat.index_select(-1, self.up_index0) * self.up_weight0.to(flat.dtype) \
                + flat.index_select(-1, self.up_index1) * self.up_weight1.to(flat.dtype)
        out = out.reshape(*x.shape[:2], 2, *self.shape)
        return out * self.mask.to(x.dtype) if self.masked else out


class MaskedGroupNorm(nn.Module):
    """GroupNorm whose mean and variance come from the cells inside the picture only, so the margin of the arrays does not move the statistics."""

    def __init__(self, groups: int, channels: int, mask: Tensor, eps: float = 1e-5):
        super().__init__()
        self.groups, self.eps = groups, eps
        self.weight, self.bias = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels))
        self.register_buffer("mask", mask.reshape(1, 1, 1, -1), persistent=False)
        self.masked = bool((mask != 1).any())

    def forward(self, x: Tensor) -> Tensor:
        if not self.masked:  # every cell is inside the picture: the fused GroupNorm over the flattened cells is the same statistics
            b, c = x.shape[:2]
            return F.group_norm(x.reshape(b, c, -1), self.groups, self.weight, self.bias, self.eps).reshape(x.shape)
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
