"""A variational autoencoder that lives entirely on a grid: pictures are converted once, the network works on the lattice, the loss is taken on the lattice."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .blocks import ResidualBlock, recomputed
from .grid import Grid


class GridVAE(nn.Module):
    """Encoder and decoder halve the grid ``grid.levels`` times (one entry of ``widths`` per level, finest first). The latent has ``latent`` channels at the coarsest level."""

    def __init__(self, grid: Grid, widths: tuple[int, ...] = (32, 64, 128, 128), blocks: int = 1, latent: int = 4, channels: int = 3, groups: int = 8,
                 checkpointing: bool = False, group_sizes: tuple[int, ...] = ()):
        """``groups`` normalization groups for every width, or, with ``group_sizes`` (channels per group, one per level), as many groups as the width holds of that size: a
        wider level then adds groups instead of changing the old ones."""
        super().__init__()
        self._size: dict[int, int] = {}
        for width, size in zip(widths, group_sizes, strict=False):
            if self._size.setdefault(width, size) != size or width % size:
                raise ValueError(f"width {width} with group size {size}: the group size must divide the width and be the same wherever the width occurs")
        self._groups = groups
        if len(widths) != grid.levels + 1:
            raise ValueError(f"{len(widths)} widths for a grid halved {grid.levels} times (need {grid.levels + 1})")
        self.grid, self.latent, self.checkpointing = grid, latent, checkpointing
        last = grid.levels
        self.stem = grid.conv(channels, widths[0], 0)
        self.enc, self.downs = nn.ModuleList(), nn.ModuleList()
        cin = widths[0]
        for level, width in enumerate(widths):
            for _ in range(blocks):
                self.enc.append(ResidualBlock(grid, cin, width, level, self._g))
                cin = width
            if level < last:
                self.downs.append(grid.down(cin, cin, level))
        self.mid_in = nn.Sequential(ResidualBlock(grid, cin, cin, last, self._g), ResidualBlock(grid, cin, cin, last, self._g))
        self.moments = nn.Sequential(grid.norm(cin, last, self._g(cin)), nn.SiLU(), grid.pointwise(cin, 2 * latent))
        self.expand = grid.pointwise(latent, cin)
        self.mid_out = nn.Sequential(ResidualBlock(grid, cin, cin, last, self._g), ResidualBlock(grid, cin, cin, last, self._g))
        self.dec, self.ups = nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(len(widths))):
            for _ in range(blocks + 1):
                self.dec.append(ResidualBlock(grid, cin, widths[level], level, self._g))
                cin = widths[level]
            if level > 0:
                self.ups.append(nn.ModuleList([grid.up(level - 1), grid.conv(cin, cin, level - 1)]))
        self.out_norm, self.out = grid.norm(cin, 0, self._g(cin)), grid.conv(cin, channels, 0)
        self.blocks = blocks

    def _g(self, channels: int) -> int:
        return channels // self._size[channels] if self._size else self._groups

    def _run(self, module: nn.Module, h: Tensor) -> Tensor:
        return recomputed(module, h, enabled=self.checkpointing and self.training)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h, k = self.stem(x), 0
        for level in range(self.grid.levels + 1):
            for _ in range(self.blocks):
                h = self._run(self.enc[k], h)
                k += 1
            if level < self.grid.levels:
                h = self.downs[level](h)
        mean, logvar = self.moments(self._run(self.mid_in, h)).chunk(2, dim=1)
        return mean, logvar.clamp(-30.0, 20.0)

    def decode(self, z: Tensor) -> Tensor:
        h, k = self._run(self.mid_out, self.expand(z)), 0
        for level in reversed(range(self.grid.levels + 1)):
            for _ in range(self.blocks + 1):
                h = self._run(self.dec[k], h)
                k += 1
            if level > 0:
                up, conv = self.ups[self.grid.levels - level]
                h = conv(up(h))
        return self.out(F.silu(self.out_norm(h)))

    def sample(self, mean: Tensor, logvar: Tensor) -> Tensor:
        """A draw from the posterior; the cells outside the picture stay empty."""
        return self.grid.masked(mean + torch.exp(0.5 * logvar) * torch.randn_like(mean), self.grid.levels)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean, logvar = self.encode(x)
        return self.decode(self.sample(mean, logvar)), mean, logvar
