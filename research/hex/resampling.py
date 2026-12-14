"""Resampling between a square picture and the hexagonal brick layout, for images rather than crops.

The old point-table resampler (`resample.py`) is exact but builds an N x M distance table and a
nearest-neighbour list for every target; at picture size that is far too much memory and time. Here
the same ideal low-pass is done as two separable passes over the rows and columns, so memory stays
linear and the work is a few taps per sample.

The square picture has pixel centres on integer coordinates. The lattice uses the brick layout of
`lattice.py`: even rows at ``(a*j, 2h*i)`` and odd rows at ``(a*(j - 1/2), (2*i - 1)*h)``. A
separable Lanczos filter of the pixel grid reproduces the lattice samples. A small radial prefilter
removes the square band's corners, which a hexagonal lattice cannot carry below density sqrt(3).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .resample import lanczos_jinc

LOBES = 3.0


def _offsets(cutoff: float, lobes: float = LOBES) -> Tensor:
    half = int(math.ceil(lobes / (2.0 * cutoff)))
    return torch.arange(-half + 1, half + 1, dtype=torch.float32)


def _kernel(distance: Tensor, cutoff: float, lobes: float = LOBES) -> Tensor:
    """Windowed-sinc low-pass at ``cutoff`` cycles per source pixel, zero beyond ``lobes`` zero crossings."""
    u = 2.0 * cutoff * distance
    value = torch.sinc(u) * torch.sinc(u / lobes)
    return torch.where(u.abs() < lobes, value, torch.zeros_like(value))


def axis_weights(positions: Tensor, count: int, cutoff: float, *,
                 normalize: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    """Gather indices and weights for one axis: ``(positions, count) -> (N, K) index, weight and the raw sum``.

    Source samples outside the axis are read from its first or last sample, so a picture edge repeats
    instead of darkening. ``normalize=False`` keeps the unnormalised taps, which a two-parity filter
    needs so the two lattices share one normalisation.
    """
    positions = positions.float()
    base = torch.floor(positions).long()
    offsets = _offsets(cutoff).to(positions.device)
    index = base[:, None] + offsets[None, :].long()
    weight = _kernel(positions[:, None] - index.float(), cutoff)
    total = weight.sum(1)
    if normalize:
        weight = weight / total.clamp_min(1e-12)[:, None]
    return index.clamp_(0, max(count - 1, 0)), weight, total


def _apply(x: Tensor, index: Tensor, weight: Tensor, dim: int) -> Tensor:
    """``x`` gathered along ``dim`` by ``index`` and summed with ``weight`` (N, K)."""
    index, weight = index.to(x.device), weight.to(x.device, x.dtype)
    out = None
    shape = [1] * x.dim()
    shape[dim] = -1
    for k in range(index.shape[1]):
        term = x.index_select(dim, index[:, k]) * weight[:, k].view(shape)
        out = term if out is None else out + term
    return out


def radial_lowpass(x: Tensor, cutoff: float, lobes: float = LOBES) -> Tensor:
    """Low-pass a ``(B, C, H, W)`` field with a radial windowed sinc; edges repeat.

    This is the honest loss of mapping square pixels onto a lattice below density sqrt(3): the lattice's
    band is a disc of radius ``cutoff``, and the pixels' square corners above it cannot be stored.
    """
    radius = int(math.ceil(lobes / (2.0 * cutoff)))
    grid = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    r = torch.sqrt(grid[:, None] ** 2 + grid[None, :] ** 2)
    kernel = lanczos_jinc(r, cutoff, lobes)
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    weight = kernel.view(1, 1, *kernel.shape).expand(x.shape[1], 1, *kernel.shape).contiguous()
    padded = F.pad(x.float(), (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(padded, weight, groups=x.shape[1]).to(x.dtype)


def square_to_hex(square: Tensor, positions: tuple[Tensor, Tensor], cutoff: float = 0.5) -> Tensor:
    """``(B, C, H, W)`` square picture -> ``(B, C, 2, I, J)`` brick field.

    ``positions`` is the lattice's ``(x, y)`` pair of ``(2, I, J)`` arrays. Below density sqrt(3)
    the caller should run :func:`radial_lowpass` on ``square`` first.
    """
    x, y = (p.to(square.device) for p in positions)
    xe, xo = x[0, 0, :], x[1, 0, :]
    ye, yo = y[0, :, 0], y[1, :, 0]
    even = _apply(square, *axis_weights(xe, square.shape[-1], cutoff)[:2], dim=3)
    odd = _apply(square, *axis_weights(xo, square.shape[-1], cutoff)[:2], dim=3)
    even = _apply(even, *axis_weights(ye, square.shape[-2], cutoff)[:2], dim=2)
    odd = _apply(odd, *axis_weights(yo, square.shape[-2], cutoff)[:2], dim=2)
    return torch.stack((even, odd), dim=2)


def hex_to_square(field: Tensor, positions: tuple[Tensor, Tensor], width: int, height: int,
                  source_width: int, source_height: int, cutoff: float = 0.5) -> Tensor:
    """``(B, C, 2, I, J)`` brick field -> ``(B, C, height, width)`` square picture.

    ``source_width``/``source_height`` are the picture extent the lattice covered. ``width``/``height``
    may differ from it: the target pixels are mapped to source coordinates the way a resize does, so
    a smaller preview is a proper downscale. The two parities are filtered together and normalised
    once, so no energy is counted twice.
    """
    x, y = (p.to(field.device) for p in positions)
    even, odd = field[:, :, 0], field[:, :, 1]
    if width == source_width and height == source_height:
        xt = torch.arange(width, dtype=torch.float32, device=field.device)
        yt = torch.arange(height, dtype=torch.float32, device=field.device)
    else:
        xt = (torch.arange(width, dtype=torch.float32, device=field.device) + 0.5) * source_width / width - 0.5
        yt = (torch.arange(height, dtype=torch.float32, device=field.device) + 0.5) * source_height / height - 0.5
    # Cell positions in units of the array index: even x = a*j, odd x = a*(j - 1/2);
    # even y = 2h*i, odd y = (2h)*(i - 1/2). Filter in index units, so the cutoff is
    # cycles per cell: cutoff (cycles/pixel) * spacing (pixels/cell).
    step = x[0, 0, 1] - x[0, 0, 0] if field.shape[-1] > 1 else torch.ones((), device=field.device) * abs(x[0, 0, 0]).clamp_min(1.0)
    pitch = y[0, 1, 0] - y[0, 0, 0] if field.shape[-2] > 1 else torch.ones((), device=field.device) * abs(y[0, 0, 0]).clamp_min(1.0)
    ix_e, wx_e, sx_e = axis_weights(xt / step, field.shape[-1], cutoff * float(step), normalize=False)
    ix_o, wx_o, sx_o = axis_weights(xt / step + 0.5, field.shape[-1], cutoff * float(step), normalize=False)
    iy_e, wy_e, sy_e = axis_weights(yt / pitch, field.shape[-2], cutoff * float(pitch), normalize=False)
    iy_o, wy_o, sy_o = axis_weights(yt / pitch + 0.5, field.shape[-2], cutoff * float(pitch), normalize=False)
    he = _apply(even, ix_e, wx_e, dim=3)
    ho = _apply(odd, ix_o, wx_o, dim=3)
    ve = _apply(he, iy_e, wy_e, dim=2)
    vo = _apply(ho, iy_o, wy_o, dim=2)
    z = sy_e[:, None] * sx_e[None, :] + sy_o[:, None] * sx_o[None, :]
    return (ve + vo) / z.clamp_min(1e-12)[None, None]
