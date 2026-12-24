"""Training a ``GridUNet`` on cached latents: the data on the grid, text conditioning, the loop, drawing from the averaged copy.

The objective and the sampler are the project's rectified flow (``diffusion.flow``, the Euler sampler of ``engine.generate``); what is added here is
that noise, loss and samples live where the grid's cells are."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from diffusion.flow import FlowObjective
from diffusion.noise import seeded_noise
from engine.conditioner import Conditioner
from engine.generate.sampling import Euler, FlowDenoiser
from engine.generate.scheme import FlowScheme
from hardware.accelerator import autocast

from .grid import Grid, masked_mean
from .grid_trainer import GridConfig, GridTrainer
from .saved import HexModel
from .unet import GridUNet


@dataclass(frozen=True)
class TrainConfig(GridConfig):
    batch: int = 8
    lr: float = 2e-4
    weight_decay: float = 0.01
    caption_dropout: float = 0.1
    shift: float = 1.0
    guidance: float = 4.0
    sample_steps: int = 28


@torch.no_grad()
def draw(net, grid: Grid, shift: float, text, prompts: Sequence[str], seed: int, steps: int, guidance: float, device, precision: torch.dtype | None = None) -> Tensor:
    """Noise on the grid, Euler steps with text guidance, and the result back on the picture grid: latents ``(B, C, H, W)``."""
    noise = grid.masked(seeded_noise(seed, grid.noise_shape(len(prompts), net.in_channels)).to(device))
    with autocast(device, precision):
        with_text, without_text = text(prompts), text([""] * len(prompts))
        denoise = FlowDenoiser(lambda x, t, positive: net(x, t, *(with_text if positive else without_text)), guidance)
        x0 = Euler().run(denoise, noise, FlowScheme(shift).sigmas(steps))
    return grid.to_square(x0.float())


class GridData:
    """The cached latents moved onto the grid once (clean signal only: noise is always drawn on the grid itself), kept on the host in half precision."""

    def __init__(self, grid: Grid, samples: Sequence[str], read: Callable[[str], Tensor], device, chunk: int = 16):
        self.samples = list(samples)
        parts = []
        with torch.no_grad():
            for start in range(0, len(self.samples), chunk):
                square = torch.stack([read(s) for s in self.samples[start:start + chunk]]).float().to(device)
                parts.append(grid.from_square(square).half().cpu())
        self.fields = torch.cat(parts)

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def conversion_error(grid: Grid, square: Tensor) -> float:
        """Relative RMS error of one round trip square -> grid -> square on these latents: what the grid cannot carry of them."""
        with torch.no_grad():
            back = grid.to_square(grid.from_square(square))
        return float((back - square).pow(2).mean().sqrt() / square.std())


class Order:
    """Which samples make step ``n``: a fresh shuffle each epoch from the seed, so a run and its twin see the same data in the same order."""

    def __init__(self, count: int, batch: int, seed: int):
        self.count, self.batch, self.seed = count, batch, seed
        self.per_epoch = max(count // batch, 1)

    def at(self, step: int) -> tuple[int, list[int]]:
        epoch, k = divmod(step, self.per_epoch)
        order = list(range(self.count))
        random.Random(f"{self.seed}:{epoch}").shuffle(order)
        return epoch, [order[(k * self.batch + n) % self.count] for n in range(self.batch)]


POOLED = 1280  # the pooled-text part of an SDXL conditioning's vector (the size embeddings after it are not used)


def conditioner_text(conditioner: Conditioner, device: torch.device) -> Callable:
    """``text(prompts) -> (tokens, pooled)`` for the U-Net, from an SDXL conditioner, on ``device``."""
    def text(prompts):
        encoded = conditioner.encode(list(prompts))
        return encoded.ctx.to(device), encoded.y[:, :POOLED].to(device)
    return text


class HexTrainer(GridTrainer):
    MODEL = HexModel

    def __init__(self, model: GridUNet, grid: Grid, data: GridData, captions: Callable[[str, int], str], text: Callable[[Sequence[str]], tuple[Tensor, Tensor]],
                 config: TrainConfig, device, precision: torch.dtype | None = None):
        super().__init__(model, grid, config, torch.device(device), precision)
        self.data, self.captions, self.text = data, captions, text
        self.flow = FlowObjective(config.shift)
        self.order = Order(len(data), config.batch, config.seed)
        self.generator = torch.Generator().manual_seed(config.seed)

    def _optimizer(self) -> torch.optim.Optimizer:
        """Weight decay on the weights only, not on biases and norm gains."""
        decay = [p for p in self.model.parameters() if p.ndim >= 2]
        rest = [p for p in self.model.parameters() if p.ndim < 2]
        return torch.optim.AdamW([{"params": decay, "weight_decay": self.config.weight_decay}, {"params": rest, "weight_decay": 0.0}], lr=self.config.lr)

    def step(self) -> float:
        c = self.config
        epoch, ids = self.order.at(self.step_count)
        x0 = self.data.fields[ids].to(self.device, torch.float32)
        prompts = [self.captions(self.data.samples[i], epoch) if random.Random(f"{c.seed}:{self.step_count}:{n}").random() >= c.caption_dropout else ""
                   for n, i in enumerate(ids)]
        ctx, pooled = self.text(prompts)
        noise = self.grid.masked(torch.randn(x0.shape, generator=self.generator).to(self.device))
        t = self.flow.sample_t(len(ids), "logit_normal", 0.0, 1.0, self.generator).to(self.device)
        x_t, target, _ = self.flow.noisy(x0, noise, t)
        self._set_lr()
        with self._autocast():
            prediction = self.model(x_t, t, ctx, pooled)
        loss = masked_mean((prediction.float() - target.float()).pow(2), self.grid.mask(0))
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._update()
        return float(loss.detach())

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], seed: int) -> Tensor:
        """Pictures-grid latents (B, C, H, W) from the averaged weights."""
        return draw(self.average, self.grid, self.config.shift, self.text, prompts, seed, self.config.sample_steps, self.config.guidance, self.device, self.precision)
