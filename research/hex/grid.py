"""The two grids a network can sit on, behind one interface, so the same U-Net is built on a square grid or a hexagonal lattice and the two are compared.

A grid says what its tensors look like (``(B, C, H, W)`` or ``(B, C, 2, I, J)``) and makes the layers that know the geometry: convolution, strided
convolution, up-sampling, normalization, attention tokens. Cells outside the picture (the lattice's margin) are kept at zero and left out of statistics and attention.
"""

from __future__ import annotations

from typing import override
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lattice import HexCells, HexLattice


def masked_mean(value: Tensor, mask: Tensor | None) -> Tensor:
    """The mean of ``value`` over the cells inside the picture (``mask`` as ``Grid.mask`` gives it)."""
    if mask is None:
        return value.mean()
    mask = mask.to(value)
    return (value * mask).sum() / (mask.expand_as(value).sum())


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

    def masked(self, x: Tensor, level: int = 0) -> Tensor:
        """``x`` with the cells outside the picture zeroed."""
        mask = self.mask(level)
        return x if mask is None else x * mask.to(x)

    def cells(self, level: int = 0) -> float:
        """Number of cells inside the picture."""
        mask = self.mask(level)
        return float(mask.sum()) if mask is not None else float(math.prod(self.noise_shape(1, 1, level)[2:]))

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

    @override
    def mask(self, level):
        return None

    @override
    def conv(self, cin, cout, level):
        return nn.Conv2d(cin, cout, 3, padding=1)

    @override
    def down(self, cin, cout, level):
        return nn.Conv2d(cin, cout, 3, stride=2, padding=1)

    @override
    def up(self, level):
        return nn.Upsample(scale_factor=2, mode="nearest")

    def pointwise(self, cin, cout):
        return nn.Conv2d(cin, cout, 1)

    @override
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


def _dense_hex_weight(centre: Tensor, cross: Tensor, odd_centre_row: int) -> Tensor:
    """One dense ``(2Cout, 2Cin, 3, 3)`` Conv2d weight (channels interleaved by parity) for the hex stencil.

    ``centre`` is ``(Cout, Cin, 3)``, ``cross`` is ``(Cout, Cin, 2, 2)``. An even output reads its own parity
    in the centre row of the kernel and the other parity one kernel step down-right; an odd output reads the
    other parity up-left. The dense form computes 18 taps where the stencil has 7, and wins anyway in
    practice: it is a single oneDNN convolution over parity-stacked channels instead of three split ones
    with pads and a stack between them (measured 2-3.7x faster forward+backward at the VAE's shapes).
    """
    Cout, Cin = centre.shape[:2]
    centre4 = centre.view(Cout, Cin, 1, 3)
    own_even = F.pad(centre4, (0, 0, 1, 1))  # centre taps in kernel row 1 (even output; odd output of HexConv too)
    own_odd = own_even if odd_centre_row == 1 else F.pad(centre4, (0, 0, odd_centre_row, 2 - odd_centre_row))
    cross_even = F.pad(cross, (1, 0, 1, 0))  # cross taps at kernel rows/cols 1..2 (even output)
    cross_odd = F.pad(cross, (0, 1, 0, 1))   # cross taps at kernel rows/cols 0..1 (odd output)
    W = torch.cat((torch.cat((own_even, cross_even), dim=1), torch.cat((cross_odd, own_odd), dim=1)), dim=0)
    return W.view(2, Cout, 2, Cin, 3, 3).permute(1, 0, 3, 2, 4, 5).reshape(2 * Cout, 2 * Cin, 3, 3)


def _interleaved_bias(bias: Tensor) -> Tensor:
    return torch.stack((bias, bias), dim=1).reshape(-1)


class HexConv(nn.Module):
    """The hexagonal 3x3: a cell and its six neighbours, the same seven weights everywhere. Per output cell that is 7 taps against a square kernel's 9, and
    nothing is computed for cells that are not there. One dense ``Conv2d`` over the two parity arrays stacked as interleaved
    channels (see ``_dense_hex_weight``), masked to the stencil's taps so the parameter count stays 7 per output channel
    pair. A state dict saved with the older centre/cross parameters is remapped on load (``_load_from_state_dict``)."""

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.conv = nn.Conv2d(2 * cin, 2 * cout, 3, padding=1)
        self.register_buffer("mask", mask[None, None], persistent=False)
        self.masked = bool((mask != 1).any())  # a tight patch has no margin cells: multiplying by its all-ones mask would only cost time
        struct = _dense_hex_weight(torch.ones(cout, cin, 3), torch.ones(cout, cin, 2, 2), odd_centre_row=1)
        self.register_buffer("struct", struct, persistent=False)
        with torch.no_grad():  # initialise from the centre/cross inits this layout replaced, so the scale is the old one
            centre = nn.Conv3d(cin, cout, (1, 1, 3), padding=(0, 0, 1))
            cross = nn.Conv2d(cin, cout, 2, bias=False)
            self.conv.weight.copy_(_dense_hex_weight(centre.weight[:, :, 0, 0, :], cross.weight, odd_centre_row=1))
            self.conv.bias.copy_(_interleaved_bias(centre.bias))

    def forward(self, x: Tensor) -> Tensor:
        b, c, p, r, j = x.shape
        out = F.conv2d(x.reshape(b, 2 * c, r, j), self.conv.weight * self.struct, self.conv.bias, padding=1)
        out = out.reshape(b, -1, p, r, j)
        return out * self.mask.to(x.dtype) if self.masked else out

    def _load_from_state_dict(self, state_dict, prefix, *args):
        centre_w = prefix + "center.weight"
        if centre_w in state_dict:  # a file saved with the split centre/cross parameters
            wc = state_dict.pop(centre_w)
            bc = state_dict.pop(prefix + "center.bias")
            wx = state_dict.pop(prefix + "cross.weight")
            state_dict[prefix + "conv.weight"] = _dense_hex_weight(wc[:, :, 0, 0, :], wx, odd_centre_row=1)
            state_dict[prefix + "conv.bias"] = _interleaved_bias(bc)
        super()._load_from_state_dict(state_dict, prefix, *args)


def effective_param_count(module: nn.Module) -> int:
    """Number of trained weights, counting a ``HexConv``'s structurally masked-out dense entries as absent."""
    total = 0
    for name, p in module.named_parameters():
        owner = module.get_submodule(name.rpartition(".")[0]) if "." in name else module
        if isinstance(owner, HexConv) and p is owner.conv.weight:
            total += int(owner.struct.sum())
        else:
            total += p.numel()
    return total


def dense_hex_state(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """A saved state dict with split centre/cross hex-conv parameters, rewritten to dense ones (see ``HexConv``)."""
    out = dict(state)
    for key in [k for k in state if k.endswith("center.weight")]:
        prefix = key.removesuffix("center.weight")
        wc, wx = state[key], state.get(prefix + "cross.weight")
        if wc.dim() != 5 or wx is None:
            continue
        out[prefix + "conv.weight"] = _dense_hex_weight(wc[:, :, 0, 0, :], wx, odd_centre_row=1)
        out[prefix + "conv.bias"] = _interleaved_bias(state[prefix + "center.bias"])
        del out[key], out[prefix + "center.bias"], out[prefix + "cross.weight"]
    return out


class HexDown(nn.Module):
    """``HexConv`` evaluated only at the cells of the next coarser lattice (its even array is the fine even array at even rows and columns, its odd array the
    fine even array at odd ones), so it costs a quarter of a convolution followed by a subsample and reads the same seven neighbours. Not one dense strided
    convolution like ``HexConv``: the odd centre taps sit one column left of the even ones, which no single kernel alignment expresses (a 3x4 kernel with
    asymmetric padding can, but measured slower -- the activation pad copy eats the saved launches)."""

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


def _up_arithmetic(CE: Tensor, CO: Tensor) -> Tensor:
    """Straight-line interpolation between the lattices by sublattice arithmetic (no gathers).

    A fine point coincides with a coarse point or sits halfway along an edge of the coarse lattice, so each
    of the eight sublattices (parity x row parity x column parity) is a copy or the mean of two coarse
    cells. Edge-replicated shifts make a missing partner copy its neighbour, which is what the gather
    table's renormalised weights do -- except where no coarse point is within one fine spacing at all
    (the last row and column), where the table's nearest-point tie-break depends on float rounding in
    its own construction. Those border cells are overwritten from the table in ``HexUp.forward``.
    """
    CEr = torch.cat((CE[..., 1:], CE[..., -1:]), dim=-1)
    COr = torch.cat((CO[..., 1:], CO[..., -1:]), dim=-1)
    COd = torch.cat((CO[..., 1:, :], CO[..., -1:, :]), dim=-2)
    COdr = torch.cat((COd[..., 1:], COd[..., -1:]), dim=-1)
    even = CE.new_zeros(*CE.shape[:2], 2 * CE.shape[2], 2 * CE.shape[3])
    even[..., 0::2, 0::2] = CE
    even[..., 0::2, 1::2] = CE * 0.5 + CEr * 0.5
    even[..., 1::2, 0::2] = COd * 0.5 + COdr * 0.5
    even[..., 1::2, 1::2] = COdr
    odd = torch.zeros_like(even)
    odd[..., 0::2, 0::2] = CE * 0.5 + CO * 0.5
    odd[..., 0::2, 1::2] = CE * 0.5 + COr * 0.5
    odd[..., 1::2, 0::2] = CE * 0.5 + COd * 0.5
    odd[..., 1::2, 1::2] = CE * 0.5 + COdr * 0.5
    return torch.stack((even, odd), dim=2)


class HexUp(nn.Module):
    """Straight-line interpolation onto the finer lattice: a point of the coarse lattice is copied, a point halfway along an edge is the mean of its ends.

    Computed by sublattice arithmetic (``_up_arithmetic``); the border ring, where the gather table's
    nearest-point tie-breaks are float-rounding artefacts, is taken from the table itself (trimmed to the
    two taps that are ever nonzero -- a coarse lattice has at most two points within one fine spacing).
    """

    def __init__(self, resampler, shape: tuple[int, int], mask: Tensor):
        super().__init__()
        self.shape = shape
        self.register_buffer("mask", mask[None, None], persistent=False)
        self.masked = bool((mask != 1).any())
        self.resampler = None
        index, weight = resampler.index, resampler.weight
        rows_ok = weight.shape[1] >= 2 and bool((weight[:, 2:] == 0).all())
        if rows_ok or weight.shape[1] == 1:
            index1 = index[:, 1] if weight.shape[1] >= 2 else index[:, 0]
            weight1 = weight[:, 1] if weight.shape[1] >= 2 else torch.zeros_like(weight[:, 0])
            border = torch.zeros(2, *shape, dtype=torch.bool)
            border[:, 0, :] = border[:, -1, :] = True
            border[:, :, 0] = border[:, :, -1] = True
            pos = border.flatten().nonzero().flatten()
            self.register_buffer("border_pos", pos, persistent=False)
            self.register_buffer("border_index0", index[pos, 0].clone(), persistent=False)
            self.register_buffer("border_index1", index1[pos].clone(), persistent=False)
            self.register_buffer("border_weight0", weight[pos, 0].clone(), persistent=False)
            self.register_buffer("border_weight1", weight1[pos].clone(), persistent=False)
        else:
            self.resampler = resampler

    def forward(self, x: Tensor) -> Tensor:
        if self.resampler is not None:
            out = self.resampler(x.flatten(2)).reshape(*x.shape[:2], 2, *self.shape)
        else:
            out = _up_arithmetic(x[:, :, 0], x[:, :, 1])
            flat = x.flatten(2)
            vals = flat.index_select(-1, self.border_index0) * self.border_weight0.to(flat.dtype) \
                + flat.index_select(-1, self.border_index1) * self.border_weight1.to(flat.dtype)
            out = out.flatten(2).index_copy(-1, self.border_pos, vals).reshape(*x.shape[:2], 2, *self.shape)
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
        return (batch, channels, 2, *self.lattice.shape_at(level))

    def mask(self, level):
        return self.lattice.mask(level)

    def conv(self, cin, cout, level):
        return HexConv(cin, cout, self.mask(level))

    def down(self, cin, cout, level):
        return HexDown(cin, cout, self.mask(level + 1))

    def up(self, level):
        return HexUp(self.lattice.up[level], self.lattice.shape_at(level), self.mask(level))

    def pointwise(self, cin, cout):
        return nn.Conv3d(cin, cout, 1)

    def norm(self, channels, level, groups=32):
        return MaskedGroupNorm(groups, channels, self.mask(level))

    def to_tokens(self, x):
        return x.flatten(2).transpose(1, 2)

    def from_tokens(self, tokens, like):
        return tokens.transpose(1, 2).reshape(like.shape)

    def from_square(self, square):
        return self.lattice.from_square(square)

    def to_square(self, field):
        return self.lattice.to_square(field)
