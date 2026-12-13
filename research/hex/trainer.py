"""Training a ``GridUNet`` on cached latents: the data on the grid, text conditioning, the loop, an averaged copy for sampling."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from engine.savable import Savable

from .flow import RectifiedFlow
from .grid import Grid
from .unet import GridUNet


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 2000
    batch: int = 8
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup: int = 100
    ema: float = 0.999
    caption_dropout: float = 0.1
    shift: float = 1.0
    seed: int = 0
    guidance: float = 4.0
    sample_steps: int = 28


@torch.no_grad()
def draw(net, grid, flow, text, prompts: Sequence[str], seed: int, steps: int, guidance: float, device, context) -> Tensor:
    """Noise on the grid, Euler steps with text guidance, and the result back on the picture grid: latents ``(B, C, H, W)``."""
    noise = torch.randn(grid.noise_shape(len(prompts), net.in_channels), generator=torch.Generator().manual_seed(seed)).to(device)
    mask = grid.mask(0)
    if mask is not None:
        noise = noise * mask.to(device)
    with context:
        x0 = flow.sample(net, noise, text(prompts), text([""] * len(prompts)), steps, guidance)
    return grid.to_square(x0.float())


@dataclass
class HexModel(Savable):
    """A trained denoiser's averaged weights, the step they are from, the training settings and, in ``extra``, what rebuilds it: ``grid`` (GridSpec), ``net`` (NetSpec)."""

    KIND = "hex_model"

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
        """(grid, network with the weights loaded)."""
        from .spec import GridSpec, NetSpec

        grid = GridSpec.from_dict(self.extra["grid"]).build()
        net = NetSpec.from_dict(self.extra["net"]).build(grid, checkpointing)
        net.load_state_dict(self.state)
        return grid, net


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


class HexTrainer:
    def __init__(self, model: GridUNet, grid: Grid, data: GridData, captions: Callable[[str, int], str], text: Callable[[Sequence[str]], tuple[Tensor, Tensor]],
                 config: TrainConfig, device, autocast: torch.dtype | None = None):
        self.model, self.grid, self.data, self.captions, self.text, self.config = model.to(device), grid, data, captions, text, config
        self.device, self.autocast = device, autocast
        self.flow = RectifiedFlow(config.shift)
        self.average = copy.deepcopy(self.model).requires_grad_(False)
        decay = [p for p in self.model.parameters() if p.ndim >= 2]
        rest = [p for p in self.model.parameters() if p.ndim < 2]
        self.optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config.weight_decay}, {"params": rest, "weight_decay": 0.0}], lr=config.lr)
        self.order = Order(len(data), config.batch, config.seed)
        self.generator = torch.Generator().manual_seed(config.seed)
        self.step_count = 0
        mask = grid.mask(0)
        self.mask = None if mask is None else mask.to(device)

    def _context(self):
        return torch.autocast(self.device.type if hasattr(self.device, "type") else str(self.device).split(":")[0], self.autocast) if self.autocast else torch.autocast("cpu", enabled=False)

    def step(self) -> float:
        c = self.config
        epoch, ids = self.order.at(self.step_count)
        x0 = self.data.fields[ids].to(self.device, torch.float32)
        prompts = [self.captions(self.data.samples[i], epoch) if random.Random(f"{c.seed}:{self.step_count}:{n}").random() >= c.caption_dropout else ""
                   for n, i in enumerate(ids)]
        ctx, pooled = self.text(prompts)
        noise = torch.randn(x0.shape, generator=self.generator).to(self.device)
        if self.mask is not None:
            noise = noise * self.mask
        t = self.flow.draw(len(ids), self.generator).to(self.device)
        x_t, target = self.flow.mix(x0, noise, t)
        for group in self.optimizer.param_groups:
            group["lr"] = c.lr * min(1.0, (self.step_count + 1) / max(c.warmup, 1))
        with self._context():
            prediction = self.model(x_t, t, ctx, pooled)
        loss = self.flow.loss(prediction, target, self.mask)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        decay = min(c.ema, (1 + self.step_count) / (10 + self.step_count))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.average.parameters()), list(self.model.parameters()), 1.0 - decay)
        self.step_count += 1
        return float(loss)

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], seed: int) -> Tensor:
        """Pictures-grid latents (B, C, H, W) from the averaged weights."""
        was = self.average.training
        self.average.eval()
        out = draw(self.average, self.grid, self.flow, self.text, prompts, seed, self.config.sample_steps, self.config.guidance, self.device, self._context())
        self.average.train(was)
        return out

    def export(self, extra: dict) -> HexModel:
        """The averaged weights (on the host) with what is needed to build the network again."""
        return HexModel({k: v.detach().cpu() for k, v in self.average.state_dict().items()}, self.step_count, asdict(self.config), extra)
