"""Hex Trainer: a small diffusion U-Net trained from scratch on the cached latents, on a hexagonal lattice or on the square grid as its twin."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import torch

from data.latent_cache import LatentSet
from data.prompts import PromptTable
from engine.conditioner import Conditioner
from hardware.accelerator import mixed_precision
from families.api.parts import VAEPart
from graph import DisplayModule, Group, Inputs, Port
from nodes.research.grid_training import GridTrainingNode
from nodes.research.show import show_latents
from research.hex.grid import SquareGrid
from research.hex.lattice import PEAK_EFFICIENCY_DENSITY
from research.hex.spec import GridSpec, NetSpec
from research.hex.saved import HexModel
from research.hex.unet_trainer import GridData, HexTrainer, TrainConfig, conditioner_text
from storage.text import WORDS, items
SAMPLE_SEED = 0  # not the run's: runs with different seeds are compared on the same pictures


class HexTrainerNode(GridTrainingNode):
    """Trains a small text-conditioned diffusion model (rectified flow) from scratch on the latents of a dataset, on a hexagonal lattice (``hex``) or on the
    ordinary square grid (``square``), and returns its averaged weights and writes sample pictures. The noise is drawn on the lattice itself and only the clean latents are
    converted (once, with the conversion's error reported), so the model never has to read white noise through an interpolation. Wire the same dataset, seed and
    settings to a ``square`` twin to compare. Text comes from the Conditioner (SDXL's encoders; its pooled vector and tokens are used)."""

    DISPLAY_NAME = "Hex Trainer"
    READS_SETTINGS = ("device.default", "precision.vae", "precision.autocast", "seed.base")
    GROUPS = (Group("run", "Run"), Group("model", "Network"), Group("loop", "Training", collapsed=True), Group("samples", "Sample pictures", collapsed=True))
    INPUTS = {
        "latents": Port("latents", LatentSet, doc="All of one shape; images of another shape are left out (use one bucket)."),
        "prompts": Port("prompts", PromptTable),
        "conditioner": Port("conditioner", Conditioner, doc="SDXL text encoders."),
        "vae": Port("vae", VAEPart, doc="Decodes the sample pictures; the one the cache was built with."),
        "grid": Port("grid", str, required=False, default="hex", choices=("hex", "square"), group="run", doc="The lattice the network and the noise live on."),
        "density": Port("density", float, required=False, default=PEAK_EFFICIENCY_DENSITY, minimum=0.5, maximum=3.0, group="model",
                        doc="Hexagonal samples per latent pixel. The default √3/2≈0.87 holds the pixels' 0.5 cycles/px in every direction with the fewest samples "
                            "(86.6% of the pixel count); from 1.73 the lattice holds the pixels' whole band and the conversion loses almost nothing, at 1.73 times the samples."),
        "widths": Port("widths", str, required=False, default="128 256 512", group="model", doc="Channels per level, finest first; three numbers halve the grid twice."),
        "blocks": Port("blocks", int, required=False, default=2, minimum=1, maximum=6, group="model", doc="Residual blocks per level."),
        "attention_levels": Port("attention_levels", str, required=False, default="1 2", group="model", doc="Levels (0 = finest) that attend over cells and to the text."),
        "autosave_every": Port("autosave_every", int, required=False, default=0, minimum=0, group="loop",
                               doc="Steps between writes of `autosave.safetensors` in the directory, so a crash or an out-of-memory stop does not lose the run; 0 = off."),
        "checkpointing": Port("checkpointing", bool, required=False, default=True, group="loop",
                              doc="Recompute each block's activations in the backward pass instead of keeping them: about a third more time for a fraction of the memory. Turn off only when memory is plentiful."),
        "steps": Port("steps", int, required=False, default=2000, minimum=1, group="run"),
        "batch_size": Port("batch_size", int, required=False, default=4, minimum=1, group="run"),
        "learning_rate": Port("learning_rate", float, required=False, default=2e-4, minimum=0.0, group="run"),
        "warmup": Port("warmup", int, required=False, default=100, minimum=0, group="loop"),
        "ema": Port("ema", float, required=False, default=0.999, minimum=0.0, maximum=0.99999, group="loop", doc="The averaged weights that samples and the saved file use."),
        "caption_dropout": Port("caption_dropout", float, required=False, default=0.1, minimum=0.0, maximum=1.0, group="loop", doc="Share of steps trained without text, for guidance."),
        "shift": Port("shift", float, required=False, default=1.0, minimum=0.1, group="loop", doc="Timestep shift toward the noisy end (1 = none)."),
        "guidance": Port("guidance", float, required=False, default=4.0, minimum=1.0, group="samples", doc="Text guidance of the sample pictures."),
        "sample_every": Port("sample_every", int, required=False, default=500, minimum=0, group="samples", doc="Steps between sample pictures; 0 = only at the end."),
        "samples": Port("samples", int, required=False, default=4, minimum=1, maximum=16, group="samples", doc="Prompts of the dataset to draw pictures for."),
        "sample_steps": Port("sample_steps", int, required=False, default=28, minimum=2, group="samples"),
        "seed": Port("seed", int, required=False, minimum=0, group="loop",
                     doc="Weights, data order and noise; empty: the graph's seed. The samples are always drawn from seed 0, so two runs show the same pictures."),
        "directory": Port("directory", str, required=False, default="output/hex", group="run", doc="Sample pictures go here (the weights are saved by Save Hex Model)."),
    }
    OUTPUTS = {"model": Port("model", HexModel, doc="The averaged weights; wire it to Save Hex Model.")}
    MODULES = (DisplayModule("status", "line", "Run", value_key="status", group="overview", doc="Step, loss, speed and the conversion's error."),
               DisplayModule("images", "image", "Samples", value_key="images", group="pictures", doc="Pictures of the averaged weights."))

    def make(self, inp: Inputs) -> dict[str, Any]:
        device = torch.device(self.device)
        shapes = Counter(inp.latents.shapes[s] for s in inp.latents.samples)
        (height, width), count = shapes.most_common(1)[0]
        samples = [s for s in inp.latents.samples if inp.latents.shapes[s] == (height, width)]
        widths = items(inp.widths, int, WORDS)
        spec = GridSpec(inp.grid, height, width, inp.density, len(widths) - 1)
        grid = spec.build()
        with self.context.task("Putting the latents on the grid", total=1):
            data = GridData(grid, samples, inp.latents.get, device)
        floor = self._floor(grid, inp.latents, samples, device)
        seed = self.resolve_seed(inp.seed)
        torch.manual_seed(seed)
        net_spec = NetSpec(int(inp.latents.spec["channels"]), widths, inp.blocks, items(inp.attention_levels, int, WORDS), groups=32 if min(widths) % 32 == 0 else 8)
        net = net_spec.build(grid, inp.checkpointing)
        extra = {"grid": spec.as_dict(), "net": net_spec.as_dict(), "latent": [height, width]}
        config = TrainConfig(steps=inp.steps, batch=inp.batch_size, lr=inp.learning_rate, warmup=inp.warmup, ema=inp.ema, seed=seed,
                             caption_dropout=inp.caption_dropout, shift=inp.shift, guidance=inp.guidance, sample_steps=inp.sample_steps)
        autocast = self.context.settings.get("precision.autocast")
        trainer = HexTrainer(net, grid, data, lambda sample, epoch: inp.prompts.prompt_at(sample, epoch), conditioner_text(inp.conditioner, device), config, device,
                             mixed_precision(autocast, device))
        inp.conditioner.warm(sorted({inp.prompts.prompt_at(s, 0) for s in samples} | {""}))
        directory = Path(inp.directory)
        parameters = sum(p.numel() for p in net.parameters())
        header = f"{inp.grid} {height}x{width} latents, {len(samples)} images ({len(inp.latents.samples) - len(samples)} left out), {parameters / 1e6:.0f}M parameters"
        self.show_status(f"{header}; {floor}")
        shown: list[dict] = []
        losses: list[float] = []

        def report(step: int, loss: float, last: bool, speed: str) -> None:
            losses.append(loss)
            recent = f"step {step}/{inp.steps}  loss {sum(losses[-20:]) / len(losses[-20:]):.4f}"
            if step % 20 == 0 or last:
                self.show_status(f"{recent}  {speed}  |  {header}; {floor}", images=shown)
            if (inp.sample_every and step % inp.sample_every == 0) or last:
                shown[:] = self._samples(inp, trainer, samples, step, directory)
                self.show_status(f"{recent}  |  {header}; {floor}", images=shown)

        self.train(trainer, inp, directory, extra,
                   running=f"batch {inp.batch_size}, latent {height}x{width}, {inp.grid}, density {inp.density}, checkpointing {'on' if inp.checkpointing else 'off'}",
                   advice="lower batch_size, attention_levels or widths, or density", report=report)
        return {"model": trainer.export(extra)}

    def _floor(self, grid, latents: LatentSet, samples: list[str], device) -> str:
        if isinstance(grid, SquareGrid):
            return "no conversion"
        sample = torch.stack([latents.get(s) for s in samples[:32]]).float().to(device)
        error = GridData.conversion_error(grid, sample)
        if error > 0.05:
            self.warn(f"Hex Trainer: one trip of your latents through the lattice loses {error:.1%} (relative RMS); "
                      f"a density of 1.75 or more keeps almost all of it")
        return f"conversion loses {error:.1%} of the latents' RMS"

    def _samples(self, inp: Inputs, trainer: HexTrainer, samples: list[str], step: int, directory: Path) -> list[dict]:
        prompts = list(dict.fromkeys(inp.prompts.prompt_at(s, 0) for s in samples))[:inp.samples]
        return show_latents(self, inp.vae, trainer.generate(prompts, SAMPLE_SEED), prompts, directory / "samples", f"step{step:06d}", SAMPLE_SEED, {"step": step, "grid": inp.grid})
