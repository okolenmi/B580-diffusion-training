"""A variational autoencoder that lives entirely on a grid: pictures are converted once, the network works on the lattice, the loss is taken on the lattice."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from engine.savable import Savable
from hardware.errors import is_out_of_memory

from .grid import Grid
from .scales import UpdateScales


class Block(nn.Module):
    def __init__(self, grid: Grid, cin: int, cout: int, level: int, groups: Callable[[int], int]):
        """``groups(channels)``: the number of normalization groups for that many channels."""
        super().__init__()
        self.norm1, self.conv1 = grid.norm(cin, level, groups(cin)), grid.conv(cin, cout, level)
        self.norm2, self.conv2 = grid.norm(cout, level, groups(cout)), grid.conv(cout, cout, level)
        self.skip = grid.pointwise(cin, cout) if cin != cout else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        return self.skip(x) + h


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
                self.enc.append(Block(grid, cin, width, level, self._g))
                cin = width
            if level < last:
                self.downs.append(grid.down(cin, cin, level))
        self.mid_in = nn.Sequential(Block(grid, cin, cin, last, self._g), Block(grid, cin, cin, last, self._g))
        self.moments = nn.Sequential(grid.norm(cin, last, self._g(cin)), nn.SiLU(), grid.pointwise(cin, 2 * latent))
        self.expand = grid.pointwise(latent, cin)
        self.mid_out = nn.Sequential(Block(grid, cin, cin, last, self._g), Block(grid, cin, cin, last, self._g))
        self.dec, self.ups = nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(len(widths))):
            for _ in range(blocks + 1):
                self.dec.append(Block(grid, cin, widths[level], level, self._g))
                cin = widths[level]
            if level > 0:
                self.ups.append(nn.ModuleList([grid.up(level - 1), grid.conv(cin, cin, level - 1)]))
        self.out_norm, self.out = grid.norm(cin, 0, self._g(cin)), grid.conv(cin, channels, 0)
        self.blocks = blocks

    def _g(self, channels: int) -> int:
        return channels // self._size[channels] if self._size else self._groups

    def _run(self, module: nn.Module, h: Tensor) -> Tensor:
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, h, use_reentrant=False)
        return module(h)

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
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        mask = self.grid.mask(self.grid.levels)
        return z if mask is None else z * mask.to(z)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean, logvar = self.encode(x)
        return self.decode(self.sample(mean, logvar)), mean, logvar


def masked_mean(value: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return value.mean()
    mask = mask.to(value)
    return (value * mask).sum() / (mask.expand_as(value).sum())


@torch.no_grad()
def edge_cells(field: Tensor, share: float) -> Tensor:
    """1 for the ``share`` of cells of each picture with the strongest contrast to their neighbours along the two array axes (none where there is no contrast at all), 0 elsewhere, shape ``(B, 1, ...)``.
    ``field`` is ``(B, C, 2, R, J)`` or ``(B, C, H, W)``; the contrast is taken on the stored cells, so it needs no conversion to pixels."""
    f = field.float()
    along_columns = F.pad((f[..., 1:] - f[..., :-1]).abs().sum(1, keepdim=True), (0, 1))
    along_rows = F.pad((f[..., 1:, :] - f[..., :-1, :]).abs().sum(1, keepdim=True), (0, 0, 0, 1))
    contrast = (along_columns + along_rows).flatten(1)
    picked = torch.zeros_like(contrast).scatter_(1, contrast.topk(max(1, int(share * contrast.shape[1])), dim=1).indices, 1.0) * (contrast > 0)
    return picked.reshape(f.shape[0], 1, *f.shape[2:])


def psnr(a: Tensor, b: Tensor) -> float:
    """PSNR of pictures in [-1, 1] (range 2)."""
    return float(10 * torch.log10(4.0 / (a.float() - b.float()).pow(2).mean().clamp_min(1e-12)))


def edge_psnr(trip: Tensor, floor: Tensor, share: float = 0.1) -> float:
    """PSNR over the ``share`` of pixels with the strongest local contrast in ``floor`` (lines, text, outlines): the places where a blur costs
    little of the whole picture's PSNR and a lot of what a person sees. Both are pictures ``(B, C, H, W)`` in [-1, 1]."""
    f = floor.float()
    contrast = ((f[..., :-1, 1:] - f[..., :-1, :-1]).abs().sum(1) + (f[..., 1:, :-1] - f[..., :-1, :-1]).abs().sum(1)).flatten()
    squared = (trip.float() - f)[..., :-1, :-1].pow(2).mean(1).flatten()
    error = squared[contrast.topk(max(1, int(share * contrast.numel()))).indices].mean()
    return float(10 * torch.log10(4.0 / error.clamp_min(1e-12)))


@dataclass
class VAEConfig:
    steps: int = 2000
    batch: int = 4
    lr: float = 1e-4
    warmup: int = 100
    kl: float = 1e-6
    seed: int = 0
    ema: float = 0.999
    lr_end: float = 1.0  # share of ``lr`` reached at the last step, by a cosine from the end of the warmup; 1 keeps it constant
    edge_weight: float = 0.0  # weight of the L1 over the cells with the strongest contrast, added to the L1 over all of them
    edge_share: float = 0.1  # the share of cells that count as edges


@dataclass
class HexVAEModel(Savable):
    """The weights of a ``GridVAE`` and, in ``extra``, what rebuilds it (``grid``: GridSpec, ``vae``: VAESpec) and ``latent_scale`` (1 / the latents' standard deviation on
    held-out pictures: multiply latents by it before a denoiser sees them)."""

    KIND = "hex_vae"

    state: dict
    step: int
    config: dict
    extra: dict

    def parts(self):
        return self.state, {"step": self.step, "config": self.config, "extra": self.extra}

    @classmethod
    def from_parts(cls, tensors, settings):
        return cls(tensors, settings["step"], settings["config"], settings["extra"])

    def label(self) -> str:
        return f"step{self.step}"

    def network(self, checkpointing: bool = False):
        from .spec import GridSpec, VAESpec

        grid = GridSpec.from_dict(self.extra["grid"]).build()
        net = VAESpec.from_dict(self.extra["vae"]).build(grid, checkpointing)
        net.load_state_dict(self.state)
        return grid, net


class VAETrainer:
    """``source(batch)`` returns fields already on the grid (``(B, 3, H, W)`` or ``(B, 3, 2, R, C)``) in [-1, 1]. Conversion is the
    data's business, not the step's: the loss (L1 on the grid, plus a small KL) never leaves it. With ``compile`` the network is
    compiled with ``torch.compile`` after the first shape is known: the first step waits for the compiler, later steps are about twice
    as fast; a different batch size compiles again."""

    def __init__(self, model: GridVAE, source: Callable[[int], Tensor], config: VAEConfig, device: torch.device, autocast: torch.dtype | None = None,
                 compile: bool = False, resumed: int = 0, scales: UpdateScales | None = None, siblings: dict[tuple[int, int], GridVAE] | None = None):
        """``siblings``: networks for other patch shapes that share ``model``'s weights (``tie``), used for the batches whose patches have that shape; only the largest is compiled.
        ``resumed``: steps the weights already have behind them; they count in the exported model's step, not in the learning-rate warmup (the optimizer's moments start again).
        ``scales``: the share of each update that each weight takes (old weights of an expanded network); the average follows what the weights become."""
        self.resumed = resumed
        self._scaled = scales.bind(model, device) if scales is not None else []
        self.model, self.source, self.config, self.device, self.autocast = model.to(device), source, config, device, autocast
        self.grid = model.grid
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.0, betas=(0.9, 0.99))
        self.step_count = 0
        self.average = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.siblings = {shape: net.to(device) for shape, net in (siblings or {}).items()}
        self._compiled = torch.compile(self.model) if compile else None
        self.compile_error: str | None = None

    def _lr(self) -> float:
        c = self.config
        rise = min(1.0, (self.step_count + 1) / max(c.warmup, 1))
        run = min(1.0, max(0.0, (self.step_count - c.warmup) / max(c.steps - 1 - c.warmup, 1)))
        fall = c.lr_end + (1.0 - c.lr_end) * 0.5 * (1.0 + math.cos(math.pi * run))
        return c.lr * rise * fall

    def step(self) -> dict[str, Tensor]:
        """One optimizer step. The numbers come back as tensors on the device: reading a float waits for the card, so the caller does it only when it shows
        them, not every step. A compiler that cannot run the graph, forward or backward (the backward graph is compiled at the first backward), leaves this
        and every later step eager."""
        for group in self.optimizer.param_groups:
            group["lr"] = self._lr()
        target = self.source(self.config.batch).to(self.device)
        self.model.train()
        sibling = self.siblings.get(self._patch_of(target))
        if sibling is not None:
            sibling.train()
            parts = self._forward_backward(sibling, target, sibling.grid)
        elif self._compiled is not None:
            try:
                parts = self._forward_backward(self._compiled, target, self.grid)
            except Exception as error:  # noqa: BLE001  (the compiler is a request to the card's backend, not part of the model: if it cannot run, the model still does)
                if is_out_of_memory(error):
                    raise
                self.compile_error = f"{type(error).__name__}: {error}"
                self._compiled = None
        if sibling is None and self._compiled is None:
            parts = self._forward_backward(self.model, target, self.grid)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        before = [p.detach().clone() for p, _ in self._scaled]
        self.optimizer.step()
        with torch.no_grad():
            for (p, mask), was in zip(self._scaled, before, strict=True):
                p.copy_(was + (p - was) * mask)
        decay = min(self.config.ema, (1 + self.step_count) / (10 + self.step_count))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.average.parameters()), list(self.model.parameters()), 1.0 - decay)
        self.step_count += 1
        return parts

    def _patch_of(self, target: Tensor) -> tuple[int, int]:
        """The grid shape the network sees for this batch (the key of ``siblings``)."""
        return (target.shape[-2], target.shape[-1])

    def _forward_backward(self, network: Callable, target: Tensor, grid: Grid) -> dict[str, Tensor]:
        with torch.autocast(self.device.type, dtype=self.autocast, enabled=self.autocast is not None):
            recon, mean, logvar = network(target)
        return self._backward(recon, target, mean, logvar, grid)

    def _backward(self, recon: Tensor, target: Tensor, mean: Tensor, logvar: Tensor, grid: Grid) -> dict[str, Tensor]:
        """L1 over the grid (and, with ``edge_weight``, over the strongest-contrast cells of the target again: averaging over a whole picture lets blur
        on lines cost little), plus a small KL."""
        mask = grid.mask(0)
        error = (recon.float() - target.float()).abs()
        l1 = masked_mean(error, mask)
        kl = masked_mean(0.5 * (mean.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()), grid.mask(grid.levels))
        loss, parts = l1 + self.config.kl * kl, {"l1": l1.detach(), "kl": kl.detach()}
        if self.config.edge_weight > 0:
            edges = edge_cells(target, self.config.edge_share)
            edges = edges if mask is None else edges * mask.to(edges)
            edge = (error.mean(1, keepdim=True) * edges).sum() / edges.sum().clamp_min(1.0)
            loss, parts["edge"] = loss + self.config.edge_weight * edge, edge.detach()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        return {"loss": loss.detach(), **parts}

    @torch.no_grad()
    def evaluate(self, field: Tensor) -> dict[str, float]:
        """With the averaged weights (the ones that are saved), on fields never trained on, in the picture domain (what a person sees):
        the network's reconstruction against the stored field's own picture (the conversion alone). The same number for a square grid,
        where the stored field is already the picture."""
        field = field.to(self.device)
        mean, _ = self.average.encode(field)
        trip = self.grid.to_square(self.average.decode(mean))
        floor = self.grid.to_square(field)
        return {"psnr": psnr(trip, floor), "psnr_edge": edge_psnr(trip, floor), "latent_samples": self._cells(self.grid.levels)}

    @torch.no_grad()
    def latent_scale(self, field: Tensor) -> float:
        """1 / the standard deviation of the latent means over the cells of the field; a denoiser wants latents of about unit size."""
        mean, _ = self.average.encode(field.to(self.device))
        mask = self.grid.mask(self.grid.levels)
        values = mean.float() if mask is None else mean.float()[mask.expand_as(mean).bool()]
        return float(1.0 / values.std().clamp_min(1e-6))

    def _cells(self, level: int) -> float:
        mask = self.grid.mask(level)
        return float(mask.sum()) if mask is not None else float(math.prod(self.grid.noise_shape(1, 1, level)[2:]))

    def reconstruct(self, field: Tensor) -> Tensor:
        """The averaged network's reconstructions of ``field``, in picture terms on the host."""
        with torch.no_grad():
            mean, _ = self.average.encode(field.to(self.device))
            return self.grid.to_square(self.average.decode(mean)).float().cpu()

    @torch.no_grad()
    def converted(self, field: Tensor) -> Tensor:
        """The stored ``field``'s picture without the network (the conversion alone), on the host: what the lattice
        keeps before the network sees anything."""
        return self.grid.to_square(field.to(self.device)).float().cpu()

    def export(self, extra: dict) -> HexVAEModel:
        """The averaged weights, on the host."""
        return HexVAEModel({k: v.detach().cpu() for k, v in self.average.state_dict().items()}, self.resumed + self.step_count, asdict(self.config), extra)
