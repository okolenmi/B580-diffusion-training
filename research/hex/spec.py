"""What it takes to build a network again: the settings of the grid, the denoiser and the VAE, as plain data that goes into a saved file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from .grid import Grid, HexGrid, SquareGrid
from .lattice import PEAK_EFFICIENCY_DENSITY, HexCells, HexLattice
from .unet import GridUNet
from .vae import GridVAE


class Spec:
    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict):
        known = {f.name for f in fields(cls)}
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class GridSpec(Spec):
    kind: str  # "hex" or "square"
    height: int = 0
    width: int = 0
    density: float = PEAK_EFFICIENCY_DENSITY
    levels: int = 3
    tight: bool = False  # a hex picture patch (`rows` x `columns` cells), every cell valid
    rows: int = 0
    columns: int = 0

    def build(self) -> Grid:
        if self.kind == "square":
            return SquareGrid(self.height, self.width, self.levels)
        if self.kind == "hex":
            if self.tight:
                return HexGrid(HexCells(self.rows, self.columns, density=self.density, levels=self.levels))
            return HexGrid(HexLattice(self.height, self.width, density=self.density, levels=self.levels))
        raise ValueError(f"unknown grid kind {self.kind!r}")


@dataclass(frozen=True)
class NetSpec(Spec):
    in_channels: int = 4
    widths: tuple = (128, 256, 512)
    blocks: int = 2
    attention: tuple = (1, 2)
    context_dim: int = 2048
    pooled_dim: int = 1280
    groups: int = 32
    heads: int = 8

    def build(self, grid: Grid, checkpointing: bool = False) -> GridUNet:
        return GridUNet(grid, self.in_channels, tuple(self.widths), self.blocks, tuple(self.attention), self.context_dim, self.pooled_dim, self.groups, self.heads, checkpointing)


@dataclass(frozen=True)
class VAESpec(Spec):
    widths: tuple = (32, 64, 128, 128)
    blocks: int = 1
    latent: int = 4
    channels: int = 3
    groups: int = 8
    group_sizes: tuple = ()  # channels per normalization group at each level; empty = ``groups`` groups everywhere

    def build(self, grid: Grid, checkpointing: bool = False) -> GridVAE:
        return GridVAE(grid, tuple(self.widths), self.blocks, self.latent, self.channels, self.groups, checkpointing, tuple(self.group_sizes))

    def sizes(self) -> tuple[int, ...]:
        """Channels per normalization group at each level."""
        return tuple(self.group_sizes) if self.group_sizes else tuple(w // self.groups for w in self.widths)
