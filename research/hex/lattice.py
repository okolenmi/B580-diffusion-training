"""The hexagonal lattice and how a square picture maps onto it.

Samples sit on rows of a *brick* layout kept as two dense arrays, ``E`` (even rows) and ``Õ`` (odd rows), stacked as ``(2, I, J)``:

    E[i, j]  at  ( a*j,        2*i*h )          h = a * sqrt(3) / 2
    Õ[i, j]  at  ( a*(j - 1/2), (2*i - 1)*h )

so E[i, j] has the six neighbours E[i, j+-1] and Õ[i..i+1, j..j+1], and Õ[i, j] has Õ[i, j+-1] and E[i-1..i, j-1..j]: each one spacing ``a`` away.
A rectangle of picture is a rectangle of array, with nothing stored that the picture does not need, which is what lets an ordinary convolution do the
work without wasted cells. A coarser lattice (spacing 2a) is the same formula at double scale and is made of points of the finer one (``E[::2, ::2]``
and ``E[1::2, 1::2]``), so down-sampling is exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import torch
from torch import Tensor

from .resample import Resampler, lanczos_jinc, lanczos_square

SQRT3_2 = math.sqrt(3.0) / 2.0

#: Samples per pixel at which the lattice's inscribed band reaches the pixels' 0.5 cycles/px in every direction: the
#: fewest samples holding that band (sqrt(3)/2 of the pixel count) — hexagonal sampling's efficiency optimum.
PEAK_EFFICIENCY_DENSITY = SQRT3_2


@dataclass(frozen=True)
class HexLattice:
    """A lattice over a ``height`` x ``width`` square grid. ``density`` is samples per pixel (the default √3/2 ≈ 0.87
    holds the pixels' 0.5 cycles/px in every direction with the fewest samples; 1 is as many as the pixels hold; from
    1.73 the whole square band is held); ``levels`` is how many times the array may be halved, which sets its size to a
    multiple of ``2**levels``."""

    height: int
    width: int
    density: float = PEAK_EFFICIENCY_DENSITY
    levels: int = 3
    _tables: dict[int, tuple[Tensor, Tensor, Tensor]] = field(default_factory=dict, compare=False, repr=False, init=False)

    @property
    def spacing(self) -> float:
        return math.sqrt(2.0 / (math.sqrt(3.0) * self.density))

    @cached_property
    def shape(self) -> tuple[int, int]:
        unit = 1 << self.levels
        rows = math.ceil((self.height + self.spacing * SQRT3_2) / (2 * self.spacing * SQRT3_2)) + 1
        columns = math.ceil((self.width - 0.5) / self.spacing) + 2
        return -(-rows // unit) * unit, -(-columns // unit) * unit

    def _level(self, level: int) -> tuple[Tensor, Tensor, Tensor]:
        """(x, y, mask) of a level, built once: they depend only on the shape and are read-only for all callers."""
        if level not in self._tables:
            rows, columns = (n >> level for n in self.shape)
            scale = 1 << level
            a, h = self.spacing * scale, self.spacing * SQRT3_2 * scale
            i = torch.arange(rows, dtype=torch.float64)[:, None]
            j = torch.arange(columns, dtype=torch.float64)[None, :]
            x = torch.stack([a * j + 0 * i, a * (j - 0.5) + 0 * i]).float()
            y = torch.stack([2 * i * h + 0 * j, (2 * i - 1) * h + 0 * j]).float()
            mask = ((x >= -0.5) & (x <= self.width - 0.5) & (y >= -0.5) & (y <= self.height - 0.5)).float()
            self._tables[level] = (x, y, mask)
        return self._tables[level]

    def positions(self, level: int = 0) -> tuple[Tensor, Tensor]:
        """(x, y) in pixel units of every cell of the level's ``(2, I, J)`` arrays."""
        return self._level(level)[:2]

    def mask(self, level: int = 0) -> Tensor:
        """1 where a cell lies inside the picture's area, 0 for the margin of the arrays."""
        return self._level(level)[2]

    def count(self) -> int:
        return int(self.mask().sum())

    def _points(self, level: int = 0) -> Tensor:
        x, y = self.positions(level)
        return torch.stack([x.flatten(), y.flatten()], dim=1)

    def _pixels(self) -> Tensor:
        i, j = torch.meshgrid(torch.arange(self.height, dtype=torch.float32), torch.arange(self.width, dtype=torch.float32), indexing="ij")
        return torch.stack([j.flatten(), i.flatten()], dim=1)

    @property
    def cutoff(self) -> float:
        """Cycles per pixel the lattice can carry in every direction: the pixels' 1/2, or the inscribed circle of the lattice's own band if that is smaller."""
        return min(0.5, 1.0 / (math.sqrt(3.0) * self.spacing))

    @property
    def square_band(self) -> bool:
        """Whether the lattice's band holds the whole square band of the pixels (it does from a density of 1.73): then the pixels' own square low-pass is the
        right kernel and nothing of the picture's diagonals is cut; below that the kernel is the circle the lattice carries in every direction."""
        return 1.0 / (math.sqrt(3.0) * self.spacing) >= math.sqrt(0.5) - 1e-6

    @property
    def _radius(self) -> float:
        return 3.0 * math.sqrt(2.0) if self.square_band else 1.5 / self.cutoff

    def _kernel(self, delta: Tensor) -> Tensor:
        if self.square_band:
            return lanczos_square(delta, 0.5)
        return lanczos_jinc(delta.norm(dim=-1), self.cutoff)

    @cached_property
    def into(self) -> Resampler:
        """Square pixels -> lattice."""
        return Resampler.build(self._points(), self._pixels(), self._kernel, self._radius, 1.0)

    @cached_property
    def back(self) -> Resampler:
        """Lattice -> square pixels, from the cells inside the picture only."""
        inside = self.mask().flatten().bool()
        built = Resampler.build(self._pixels(), self._points()[inside], self._kernel, self._radius, self.density)
        return Resampler(inside.nonzero().flatten()[built.index], built.weight)

    @cached_property
    def up(self) -> list[Resampler]:
        """For each level, the straight-line interpolation of the next coarser level onto it: a point of the coarser lattice is copied, a point halfway
        along an edge of it is the mean of that edge's two ends."""
        out = []
        for level in range(self.levels):
            a = self.spacing * (1 << level)
            built = Resampler.build(self._points(level), self._points(level + 1), lambda delta: torch.ones(delta.shape[:-1]), a * 1.0001, 0.25 / (a * a * SQRT3_2) * 2)
            out.append(built)
        return out

    def sample(self, square: Tensor, refine: int = 3) -> Tensor:
        """(B, C, H, W) -> (B, C, 2, I, J), zero in the margin. Each of the ``refine`` passes adds the lattice image of what ``resample`` still gets wrong
        (iterative back-projection), so that reading the lattice back reproduces the picture more closely than one interpolation does."""
        mask = self.mask().to(square)
        field = self.into(square.flatten(2)).reshape(*square.shape[:2], 2, *self.shape) * mask
        for _ in range(refine):
            miss = square - self.resample(field)
            field = field + self.into(miss.flatten(2)).reshape_as(field) * mask
        return field

    def resample(self, field: Tensor) -> Tensor:
        """(B, C, 2, I, J) -> (B, C, H, W)."""
        return self.back(field.flatten(2)).reshape(*field.shape[:2], self.height, self.width)

    def round_trip(self, square: Tensor, refine: int = 3) -> Tensor:
        return self.resample(self.sample(square, refine))


@dataclass(frozen=True)
class HexCells:
    """A rectangular patch of the lattice with every cell valid: the picture format of the hex images.

    Unlike ``HexLattice`` there is no mask and no wasted margin. The patch covers about
    ``density * rows * 2h * columns * a`` picture pixels; its pixel extent is exposed as
    ``pixel_size``. A convolutional network can train on any such patch, and any crop of one is
    another valid patch.
    """

    rows: int  # cells per parity, even-array rows
    columns: int
    density: float = 1.0
    levels: int = 3
    _tables: dict[int, tuple[Tensor, Tensor]] = field(default_factory=dict, compare=False, repr=False, init=False)

    def __post_init__(self) -> None:
        unit = 1 << self.levels
        if self.rows < unit or self.columns < unit or self.rows % unit or self.columns % unit:
            raise ValueError(f"a hex patch of {self.rows}x{self.columns} cells must be a multiple of {unit} on each side")

    @property
    def spacing(self) -> float:
        return math.sqrt(2.0 / (math.sqrt(3.0) * self.density))

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.columns

    @property
    def cutoff(self) -> float:
        return min(0.5, 1.0 / (math.sqrt(3.0) * self.spacing))

    @property
    def square_band(self) -> bool:
        return 1.0 / (math.sqrt(3.0) * self.spacing) >= math.sqrt(0.5) - 1e-6

    @property
    def pixel_size(self) -> tuple[int, int]:
        """(width, height) of picture the patch covers, rounded to whole pixels."""
        pitch = self.spacing * SQRT3_2
        return max(1, round(self.columns * self.spacing)), max(1, round(2 * self.rows * pitch))

    def _level(self, level: int) -> tuple[Tensor, Tensor]:
        if level not in self._tables:
            rows, columns = self.rows >> level, self.columns >> level
            scale = 1 << level
            a, h = self.spacing * scale, self.spacing * SQRT3_2 * scale
            i = torch.arange(rows, dtype=torch.float64)[:, None]
            j = torch.arange(columns, dtype=torch.float64)[None, :]
            x = torch.stack([a * j + 0 * i, a * (j - 0.5) + 0 * i]).float()
            y = torch.stack([2 * i * h + 0 * j, (2 * i - 1) * h + 0 * j]).float()
            self._tables[level] = (x, y)
        return self._tables[level]

    def positions(self, level: int = 0) -> tuple[Tensor, Tensor]:
        return self._level(level)

    def mask(self, level: int = 0) -> Tensor:
        x, _ = self._level(level)
        return torch.ones_like(x)

    def count(self) -> int:
        return 2 * self.rows * self.columns

    @cached_property
    def up(self) -> list[Resampler]:
        """For each level, the straight-line interpolation of the next coarser level onto it."""
        out = []
        for level in range(self.levels):
            a = self.spacing * (1 << level)
            built = Resampler.build(self._points(level), self._points(level + 1),
                                    lambda delta: torch.ones(delta.shape[:-1]), a * 1.0001, 0.25 / (a * a * SQRT3_2) * 2)
            out.append(built)
        return out

    def _points(self, level: int = 0) -> Tensor:
        x, y = self.positions(level)
        return torch.stack([x.flatten(), y.flatten()], dim=1)
