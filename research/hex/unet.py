"""A U-Net that does not know which grid it sits on: every layer that depends on geometry comes from a ``Grid``."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .grid import Grid


def timestep_embedding(t: Tensor, dim: int) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    angle = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([angle.cos(), angle.sin()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, grid: Grid, cin: int, cout: int, level: int, embed: int, groups: int):
        super().__init__()
        self.norm1, self.conv1 = grid.norm(cin, level, groups), grid.conv(cin, cout, level)
        self.norm2, self.conv2 = grid.norm(cout, level, groups), grid.conv(cout, cout, level)
        self.embed = nn.Linear(embed, cout)
        self.skip = grid.pointwise(cin, cout) if cin != cout else nn.Identity()

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.embed(F.silu(emb)).reshape(*emb.shape[:1], -1, *([1] * (x.dim() - 2)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class Attention(nn.Module):
    """Self-attention over the cells of the picture and cross-attention to the text."""

    def __init__(self, grid: Grid, channels: int, level: int, heads: int, context_dim: int, groups: int):
        super().__init__()
        self.grid, self.heads = grid, heads
        self.norm = grid.norm(channels, level, groups)
        self.q1, self.k1, self.v1, self.o1 = (nn.Linear(channels, channels) for _ in range(4))
        self.q2, self.o2 = nn.Linear(channels, channels), nn.Linear(channels, channels)
        self.k2, self.v2 = nn.Linear(context_dim, channels), nn.Linear(context_dim, channels)
        self.norm_t1, self.norm_t2 = nn.LayerNorm(channels), nn.LayerNorm(channels)
        keys = grid.key_mask(level)
        self.register_buffer("keys", None if keys is None else keys[None, None, None], persistent=False)

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        b, n, c = q.shape
        split = lambda z: z.reshape(b, z.shape[1], self.heads, c // self.heads).transpose(1, 2)  # noqa: E731
        out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
        return out.transpose(1, 2).reshape(b, n, c)

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        tokens = self.grid.to_tokens(self.norm(x))
        h = self.norm_t1(tokens)
        tokens = tokens + self.o1(self._attend(self.q1(h), self.k1(h), self.v1(h), self.keys))
        h = self.norm_t2(tokens)
        tokens = tokens + self.o2(self._attend(self.q2(h), self.k2(context), self.v2(context), None))
        return x + self.grid.from_tokens(tokens, x)


class GridUNet(nn.Module):
    """Predicts a velocity from a noisy field, the timestep and the text. ``widths`` has one entry per level (finest first); ``attention`` lists the levels that attend."""

    def __init__(self, grid: Grid, in_channels: int = 4, widths: tuple[int, ...] = (128, 256, 512), blocks: int = 2, attention: tuple[int, ...] = (1, 2),
                 context_dim: int = 2048, pooled_dim: int = 1280, groups: int = 32, heads: int = 8):
        super().__init__()
        if len(widths) != grid.levels + 1:
            raise ValueError(f"{len(widths)} widths for a grid halved {grid.levels} times (need {grid.levels + 1})")
        self.grid, self.widths, self.in_channels = grid, widths, in_channels
        embed = widths[0] * 4
        self.time = nn.Sequential(nn.Linear(widths[0], embed), nn.SiLU(), nn.Linear(embed, embed))
        self.pooled = nn.Linear(pooled_dim, embed)
        self.stem = grid.conv(in_channels, widths[0], 0)
        make = lambda cin, cout, level: ResBlock(grid, cin, cout, level, embed, groups)  # noqa: E731
        attend = lambda c, level: Attention(grid, c, level, heads, context_dim, groups) if level in attention else nn.Identity()  # noqa: E731
        self.down_blocks, self.down_attn, self.downs, skips = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), [widths[0]]
        cin = widths[0]
        for level, width in enumerate(widths):
            for _ in range(blocks):
                self.down_blocks.append(make(cin, width, level))
                self.down_attn.append(attend(width, level))
                cin = width
                skips.append(cin)
            if level < len(widths) - 1:
                self.downs.append(grid.down(cin, cin, level))
                skips.append(cin)
        last = len(widths) - 1
        self.mid1, self.mid_attn, self.mid2 = make(cin, cin, last), attend(cin, last) if last in attention else Attention(grid, cin, last, heads, context_dim, groups), make(cin, cin, last)
        self.up_blocks, self.up_attn, self.ups = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(len(widths))):
            for k in range(blocks + 1):
                self.up_blocks.append(make(cin + skips.pop(), widths[level], level))
                self.up_attn.append(attend(widths[level], level))
                cin = widths[level]
            if level > 0:
                self.ups.append(nn.ModuleList([grid.up(level - 1), grid.conv(cin, cin, level - 1)]))
        self.out_norm, self.out = grid.norm(cin, 0, groups), grid.conv(cin, in_channels, 0)
        nn.init.zeros_(self.out.center.weight if hasattr(self.out, "center") else self.out.weight)
        if hasattr(self.out, "cross"):
            nn.init.zeros_(self.out.cross.weight)

    def forward(self, x: Tensor, t: Tensor, context: Tensor, pooled: Tensor) -> Tensor:
        emb = self.time(timestep_embedding(t, self.widths[0]).to(x.dtype)) + self.pooled(pooled.to(x.dtype))
        context = context.to(x.dtype)
        h, saved, b = self.stem(x), [], len(self.down_blocks) // len(self.widths)
        saved.append(h)
        for n, (block, attn) in enumerate(zip(self.down_blocks, self.down_attn)):
            h = block(h, emb)
            h = attn(h, context) if isinstance(attn, Attention) else h
            saved.append(h)
            if n % b == b - 1 and n // b < len(self.downs):
                h = self.downs[n // b](h)
                saved.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb), context), emb)
        per = b + 1
        for n, (block, attn) in enumerate(zip(self.up_blocks, self.up_attn)):
            h = block(torch.cat([h, saved.pop()], dim=1), emb)
            h = attn(h, context) if isinstance(attn, Attention) else h
            if n % per == per - 1 and n // per < len(self.ups):
                up, conv = self.ups[n // per]
                h = conv(up(h))
        return self.out(F.silu(self.out_norm(h)))
