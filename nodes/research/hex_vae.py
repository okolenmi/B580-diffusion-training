"""Hex VAE Trainer: a picture autoencoder whose latent lives on a hexagonal lattice (or on the square grid as its twin)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from engine.devices import Accelerator, resolve_dtype
from engine.generate.recipe import Image, ImageStore, Recipe
from graph import DisplayModule, Group, Inputs, Port
from nodes.base import EngineNode
from nodes.dataset.handles import ImageSet
from nodes.research.hex_trainer import numbers
from engine.savable import write
from research.hex.spec import GridSpec, VAESpec
from research.hex.pictures import CropsAhead, PictureCrops, split_held_out
from research.hex.vae import HexVAEModel, VAEConfig, VAETrainer


class HexVAETrainerNode(EngineNode):
    """Trains an autoencoder from scratch on crops of the dataset's pictures. A crop is converted to the grid once (the hexagonal picture format of research/hex), the encoder
    and decoder work on the lattice only, and the reconstruction loss is taken on the lattice. The status line reports, on pictures held out of training, the whole trip in
    picture terms and the conversion alone, so what the lattice costs and what the network costs are separate. ``square`` runs the same network on the ordinary grid;
    ``compile`` hands it to torch.compile (about twice the steps per second once compiled; the first step waits for the compiler, and a backend that cannot run it
    leaves the run in eager mode with a note in the status line)."""

    DISPLAY_NAME = "Hex VAE Trainer"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default", "precision.autocast")
    GROUPS = (Group("run", "Run"), Group("model", "Network"), Group("loop", "Training", collapsed=True))
    INPUTS = {
        "dataset": Port("dataset", ImageSet, doc="Pictures to train on; about one in ten (at least one), picked by a hash of the file name, is held out for the reported numbers: the same pictures however the dataset grows."),
        "resume": Port("resume", HexVAEModel, required=False,
                       doc="A VAE to continue training (from Load or an earlier trainer). The network is the saved one: grid, density, widths, blocks and latent below are then taken from "
                           "it and ignored; crop is not (the network is convolutional, so the same weights train on larger or smaller crops). Only the weights are kept, so the learning rate "
                           "warms up again; steps counts the new steps and the saved model's step adds them to the old."),
        "grid": Port("grid", str, required=False, default="hex", choices=("hex", "square"), group="run"),
        "crop": Port("crop", int, required=False, default=256, minimum=32, maximum=1024, group="run", doc="Side of the training crops in pixels (a multiple of 8). Memory grows with its square: 512 needs about four times the memory of 256 at the same batch."),
        "steps": Port("steps", int, required=False, default=2000, minimum=1, group="run"),
        "batch_size": Port("batch_size", int, required=False, default=4, minimum=1, group="run"),
        "learning_rate": Port("learning_rate", float, required=False, default=1e-4, minimum=0.0, group="run"),
        "density": Port("density", float, required=False, default=1.0, minimum=0.5, maximum=3.0, group="model",
                        doc="Hexagonal samples per picture pixel. 1.75 and more hold the pixels' whole band; the lattice (and the cost) grows with it."),
        "widths": Port("widths", str, required=False, default="32 64 128 128", group="model", doc="Channels per level, finest first; four numbers halve the grid three times (8 x 8 fewer cells)."),
        "blocks": Port("blocks", int, required=False, default=1, minimum=1, maximum=4, group="model"),
        "latent": Port("latent", int, required=False, default=4, minimum=1, maximum=64, group="model", doc="Channels of the latent (SDXL's has 4)."),
        "checkpointing": Port("checkpointing", bool, required=False, default=False, group="loop",
                               doc="Recompute blocks in the backward pass instead of keeping their activations: saves memory, costs about 15 % more step time "
                                   "at 256px. Turn it on only when the card runs out."),
        "compile": Port("compile", bool, required=False, default=False, group="loop",
                        doc="Compile the network with torch.compile: about twice the steps per second once compiled, but the first step waits for the compiler "
                            "(tens of seconds to a few minutes) and a different batch size compiles again."),
        "ema": Port("ema", float, required=False, default=0.999, minimum=0.0, maximum=0.99999, group="loop",
                    doc="Decay of the averaged weights that the held-out scores, the reconstruction pictures and the saved file use (0 saves the raw weights). Averaging removes the step-to-step noise of a constant rate."),
        "lr_end": Port("lr_end", float, required=False, default=1.0, minimum=0.0, maximum=1.0, group="loop",
                       doc="The learning rate at the last step as a share of learning_rate, reached by a cosine after the warmup; 1 keeps it constant. "
                           "Lower it (0.1) for a run meant to settle."),
        "warmup": Port("warmup", int, required=False, default=100, minimum=0, group="loop"),
        "autosave_every": Port("autosave_every", int, required=False, default=0, minimum=0, group="loop", doc="Steps between writes of `autosave.safetensors` in the directory; 0 = off."),
        "kl": Port("kl", float, required=False, default=1e-6, minimum=0.0, group="loop", doc="Weight of the KL term."),
        "eval_every": Port("eval_every", int, required=False, default=250, minimum=0, group="loop", doc="Steps between reconstructions of held-out crops and the reported numbers; 0 = at the end."),
        "seed": Port("seed", int, required=False, default=0, minimum=0, group="loop"),
        "directory": Port("directory", str, required=False, default="output/hex_vae", group="loop", doc="Reconstruction pictures go here (the weights are saved by Save)."),
    }
    OUTPUTS = {"model": Port("model", HexVAEModel, doc="The weights; wire it to Save.")}
    MODULES = (DisplayModule("status", "line", "Run", value_key="status", size=(12, 1), group="overview", doc="Step, loss, held-out PSNR (the trip and the conversion alone), speed, peak memory."),
               DisplayModule("images", "image", "Reconstructions", value_key="images", size=(6, 6), group="pictures", doc="Held-out crops: original left, reconstruction right."))

    def _specs(self, inp: Inputs) -> tuple[GridSpec, VAESpec]:
        """The grid and network to build: the saved ones when resuming (the node's own architecture fields are then
        ignored, but the crop is the node's), else the ones the fields describe."""
        resume = inp.resume
        if resume is not None and not isinstance(resume, HexVAEModel):
            raise self.error(f"resume needs a hex_vae (HexVAEModel), not {type(resume).__name__}: "
                             "wire Load holding a Hex VAE Trainer's file, or that trainer's model output")
        if resume is not None:
            if "grid" not in resume.extra or "vae" not in resume.extra:
                raise self.error("this VAE file does not say how its network is built, so it cannot be continued")
            saved = GridSpec.from_dict(resume.extra["grid"])
            self._check_crop(inp.crop, saved.levels)
            return replace(saved, height=inp.crop, width=inp.crop), VAESpec.from_dict(resume.extra["vae"])
        self._check_crop(inp.crop, len(numbers(inp.widths)) - 1)
        widths = numbers(inp.widths)
        spec = GridSpec(inp.grid, inp.crop, inp.crop, inp.density, len(widths) - 1)
        return spec, VAESpec(widths, inp.blocks, inp.latent, 3, 8 if min(widths) % 8 == 0 else 1)

    def _check_crop(self, crop: int, levels: int) -> None:
        if crop % max(8, 2 ** levels):
            raise self.error(f"the crop must be a multiple of {max(8, 2 ** levels)} for a network with {levels} halvings")

    def make(self, inp: Inputs) -> dict[str, Any]:
        resume = inp.resume
        spec, vae_spec = self._specs(inp)
        crop = spec.height
        device = torch.device(self.device)
        paths = [inp.dataset.paths[i] for i in inp.dataset.ids]
        if len(paths) < 2:
            raise self.error("the dataset needs at least two pictures: one is held out")
        train_paths, held_paths = split_held_out(paths)
        held = len(held_paths)
        train, test = PictureCrops(train_paths, crop, inp.seed), PictureCrops(held_paths, crop, inp.seed)
        grid = spec.build()
        torch.manual_seed(inp.seed)
        net = vae_spec.build(grid, inp.checkpointing)
        if resume is not None:
            net.load_state_dict(resume.state)
        extra = {"grid": spec.to_dict(), "vae": vae_spec.to_dict()}
        autocast = self.context.settings.get("precision.autocast")
        feed = CropsAhead(train, inp.batch_size)
        trainer = VAETrainer(net, feed, VAEConfig(inp.steps, inp.batch_size, inp.learning_rate, inp.warmup, inp.kl, inp.seed, inp.ema, inp.lr_end), device,
                             None if autocast == "off" or device.type == "cpu" else resolve_dtype(autocast, torch.bfloat16), compile=inp.compile, resumed=resume.step if resume is not None else 0)
        fixed = test.fixed(min(8, max(inp.batch_size, 4)))
        header = (f"{spec.kind} {crop}px, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, {len(paths) - held} pictures (+{held} held out)"
                  + (f", continuing from step {resume.step}" if resume is not None else ""))
        memory, shown, scores, loss = Accelerator(str(device)), [], {}, {}
        memory.reset_peak()
        directory = Path(inp.directory)
        if inp.compile:
            self._status(f"compiling the {spec.kind} network with torch.compile: the first step waits for the compiler (tens of seconds to a few minutes), "
                         "later steps are about twice as fast", [])
        warmed, reported = 0.0, False
        try:
            with self.context.task("Training", total=inp.steps) as task:
                for n in range(inp.steps):
                    if self.context.should_cancel():
                        break
                    try:
                        loss = trainer.step()
                    except torch.OutOfMemoryError as error:
                        raise RuntimeError(f"out of memory in step {n + 1} ({header}, batch {inp.batch_size}, density {spec.density}, checkpointing "
                                           f"{'on' if inp.checkpointing else 'off'}): lower batch_size, crop, widths or density, or turn checkpointing on; "
                                           f"the card said: {error}") from error
                    if not warmed:
                        warmed = time.time()  # the first step also paid for the compiler and the card's first kernels: speed counts the steps after it
                    task.update(n + 1)
                    if inp.autosave_every and (n + 1) % inp.autosave_every == 0:
                        write(trainer.export(extra), directory, "autosave", overwrite=True, labelled=False)
                    last = n + 1 == inp.steps
                    if (inp.eval_every and (n + 1) % inp.eval_every == 0) or last:
                        scores = trainer.evaluate(fixed)
                        shown = self._pictures(trainer, fixed, n + 1, directory, spec.kind)
                    if (n + 1) % 20 == 0 or last:
                        held_out = f"  held-out PSNR {scores['psnr']:.2f} dB (conversion alone {scores['conversion_psnr']:.1f}), {int(scores['latent_samples'])} latent samples" if scores else ""
                        fallback = ""
                        if trainer.compile_error and not reported:
                            fallback, reported = f"  |  torch.compile failed, ran eager: {trainer.compile_error}", True
                        self._status(f"step {n + 1}/{inp.steps}  l1 {float(loss['l1']):.4f}{held_out}  {n / max(time.time() - warmed, 1e-9):.2f} it/s  "
                                     f"peak {(memory.peak_mb() or 0) / 1024:.1f} GB{fallback}  |  {header}", shown)
        finally:
            feed.close()
        extra["latent_scale"] = trainer.latent_scale(fixed)
        return {"model": trainer.export(extra)}

    def _status(self, text: str, shown: list[dict] | None = None) -> None:
        frame: dict[str, Any] = {"step": 1, "status": text}
        if shown:
            frame["images"] = shown
        self.context.report(f"node:{self.uid}", frame)

    @torch.no_grad()
    def _pictures(self, trainer: VAETrainer, fixed: torch.Tensor, step: int, directory: Path, grid: str) -> list[dict]:
        recon = trainer.reconstruct(fixed)
        pairs = torch.cat([fixed, recon], dim=3).clamp(-1, 1)
        images = [Image(Recipe(prompt=f"original | reconstruction (step {step})", width=p.shape[-1], height=p.shape[-2]), ((p + 1) * 127.5).round().to(torch.uint8), {"step": step, "grid": grid})
                  for p in pairs]
        store = ImageStore(directory / "reconstructions")
        for k, image in enumerate(images):
            store.save(image, stem=f"step{step:06d}_{k}")
        if not self.context.env.has("artifacts"):
            return []
        paths = self.context.env.service("artifacts").put(self.uid, images)
        return [{"path": p, "seed": 0, "width": i.pixels.shape[-1], "height": i.pixels.shape[-2], "prompt": i.recipe.prompt} for p, i in zip(paths, images, strict=True)]
