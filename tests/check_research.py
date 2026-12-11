"""The research code (``research/``): the hexagonal lattice's geometry, its convolution, and how much the square-to-hex conversion loses."""

from __future__ import annotations

import math

import torch

from research.hexgrid import SQRT3_2, TAPS, HexConv2d, HexLattice, hex_kernel_mask
from tests.support import check, run


def geometry() -> None:
    taps = [(dq, dr) for dr in (-1, 0, 1) for dq in (-1, 0, 1) if TAPS[dr + 1][dq + 1] and (dq, dr) != (0, 0)]
    lengths = {round(math.hypot(dq + dr / 2, dr * SQRT3_2), 9) for dq, dr in taps}
    check(len(taps) == 6 and lengths == {1.0}, f"the six neighbour taps of the kernel are all one lattice spacing from the center ({lengths})")
    square = {round(math.hypot(dx, dy), 6) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)}
    check(len(square) == 2, "a square grid's eight neighbours are at two distances, which is what the lattice is for")
    lattice = HexLattice(64, 64)
    check(abs(lattice.count() / 63 ** 2 - 1.0) < 0.02, f"the lattice has about as many samples as the area between the outer pixel centers holds ({lattice.count()} for {63 ** 2})")
    x, y = lattice.positions()
    k = lattice.offset
    a, b = (3, 5 + k), (4, 5 + k)
    check(abs(float(torch.hypot(x[b] - x[a], y[b] - y[a])) - lattice.spacing) < 1e-5, "neighbouring rows are one spacing apart as the axial layout claims")


def convolution() -> None:
    lattice = HexLattice(32, 32)
    conv = HexConv2d(2, 3, lattice.mask(), bias=False)
    check(float((conv.weight.detach() * (1 - hex_kernel_mask())).abs().sum()) == 0.0, "the two corner taps that are not neighbours start at zero")
    x = lattice.sample(torch.randn(1, 2, 32, 32))
    conv.weight.data.normal_()
    out = conv(x).detach()
    reference = torch.nn.functional.conv2d(x, conv.weight.detach() * hex_kernel_mask(), padding=1) * lattice.mask()
    check(torch.allclose(out, reference) and float((out * (1 - lattice.mask())).abs().sum()) == 0.0, "cells outside the picture stay zero after the convolution")
    probe = torch.zeros(1, 1, lattice.rows, lattice.columns)
    probe[0, 0, 10, 12 + lattice.offset] = 1.0
    single = HexConv2d(1, 1, torch.ones(lattice.rows, lattice.columns), bias=False)
    single.weight.data.fill_(1.0)
    hit = single(probe)[0, 0].nonzero().tolist()
    check(len(hit) == 7, f"one impulse reaches the cell and its six neighbours and no more ({len(hit)})")


def conversion() -> None:
    """What the conversion costs: relative error of a picture after square -> hex -> square, for smooth and for fine content."""
    size = 64
    y, x = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    lattice = HexLattice(size, size)

    def error(picture: torch.Tensor, mode: str = "bilinear") -> float:
        back = lattice.round_trip(picture[None, None], mode)[0, 0]
        edge = slice(4, size - 4)
        return float(((back - picture)[edge, edge] ** 2).mean().sqrt() / picture[edge, edge].std())

    smooth = torch.sin(2 * math.pi * 2 * x) * torch.cos(2 * math.pi * 3 * y)
    fine = torch.sin(2 * math.pi * 20 * x + 3 * y)
    noise = torch.randn(size, size)
    smooth_error, fine_error, noise_error = error(smooth), error(fine), error(noise)
    print(f"  round-trip relative error (bilinear): smooth {smooth_error:.3f}, fine stripes {fine_error:.3f}, white noise {noise_error:.3f}; bicubic smooth {error(smooth, 'bicubic'):.3f}")
    check(smooth_error < 0.05, f"a smooth picture comes back almost unchanged ({smooth_error:.3f})")
    check(smooth_error < fine_error < noise_error + 1e-6, "the loss grows with fine detail, white noise being the worst case")


if __name__ == "__main__":
    run(geometry, convolution, conversion)
