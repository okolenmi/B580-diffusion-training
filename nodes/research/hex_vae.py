"""Hex VAE Trainer: trains a picture autoencoder whose latent lives on a hexagonal lattice (or on the square grid as its twin)."""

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
from engine.savable import write
from research.hex.lattice import PEAK_EFFICIENCY_DENSITY
from research.hex.scales import UpdateScales
from research.hex.spec import GridSpec, VAESpec
from research.hex.pictures import CropsAhead, PictureCrops, split_held_out
from research.hex.vae import HexVAEModel, VAEConfig, VAETrainer


#: The trainer's density presets (hexagonal samples per picture pixel); the port's "from model" keeps the saved density.
PRESET_DENSITIES = {"peak √3/2 ≈ 0.87": PEAK_EFFICIENCY_DENSITY, "parity 1.0": 1.0, "whole band 1.75": 1.75}


class HexVAETrainerNode(EngineNode):
    """Trains the autoencoder of ``model`` (from Hex VAE Builder, Hex VAE Expander, Load or an earlier run) on crops of the dataset's pictures. A crop is converted to the grid once (the hexagonal picture format of research/hex), the encoder
    and decoder work on the lattice only, and the reconstruction loss is taken on the lattice. The status line reports, on pictures held out of training, the whole trip in
    picture terms and the conversion alone, so what the lattice costs and what the network costs are separate. ``hex_compare`` puts the conversion alone on the left of the
    reconstruction pictures instead of the original, so the difference between the halves is the network's alone. ``density`` overrides the model's density for the run
    (presets; hex models only). ``compile`` hands it to torch.compile (about twice the steps per second once compiled; the first step waits for the compiler, and a backend that cannot run it
    leaves the run in eager mode with a note in the status line)."""

    DISPLAY_NAME = "Hex VAE Trainer"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default", "precision.autocast")
    GROUPS = (Group("run", "Run"), Group("loop", "Training", collapsed=True), Group("output", "Output", collapsed=True))
    INPUTS = {
        "dataset": Port("dataset", ImageSet, doc="Pictures to train on; about one in ten (at least one), picked by a hash of the file name, is held out for the reported numbers: the same pictures however the dataset grows."),
        "model": Port("model", HexVAEModel,
                      doc="The VAE to train (Hex VAE Builder for a new one, Hex VAE Expander for a grown one, Load for a saved one). Its network is used as it is; only the weights go on from "
                          "there, so the learning rate warms up again, and steps counts the new steps: the saved model's step adds them to the old."),
        "scales": Port("scales", UpdateScales, required=False,
                       doc="How much of each update every weight takes (from Hex VAE Expander: old weights frozen or slowed next to the new ones). Without it every weight is trained fully."),
        "crop": Port("crop", int, required=False, default=272, minimum=32, maximum=1024, group="run", doc="Side of the training crops in pixels (a multiple of 8). The default 272 (not 256) because at the default density √3/2 it holds about as many hex cells as 256px did at density 1 (64k), covering more picture for the same cells. Memory grows with its square: 512 needs about four times the memory of 256 at the same batch."),
        "density": Port("density", str, required=False, default="from model", choices=("from model", *PRESET_DENSITIES), group="run",
                        doc="Hexagonal samples per picture pixel for this run, overriding the model's own density (hex models only; a square model ignores it). "
                            "Presets: peak √3/2≈0.87 holds the 0.5 cycles/px band in every direction at 86.6% of the pixel count; parity 1.0 is as many samples as pixels; "
                            "whole band 1.75 holds the pixels' whole square band. The exported model carries the density actually trained at."),
        "steps": Port("steps", int, required=False, default=2000, minimum=1, group="run"),
        "batch_size": Port("batch_size", int, required=False, default=4, minimum=1, group="run"),
        "learning_rate": Port("learning_rate", float, required=False, default=1e-4, minimum=0.0, group="run"),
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
        "autosave_every": Port("autosave_every", int, required=False, default=0, minimum=0, group="output", doc="Steps between writes of `autosave.safetensors` in the directory; 0 = off."),
        "kl": Port("kl", float, required=False, default=1e-6, minimum=0.0, group="loop", doc="Weight of the KL term."),
        "eval_every": Port("eval_every", int, required=False, default=250, minimum=0, group="output", doc="Steps between reconstructions of held-out crops and the reported numbers; 0 = at the end."),
        "hex_compare": Port("hex_compare", bool, required=False, default=False, group="output",
                            doc="Reconstructions show the conversion alone (square -> hex -> square) on the left instead of the original: the difference between the halves "
                                "is then the network's doing alone, and the conversion's softness is visible in the left half itself."),
        "seed": Port("seed", int, required=False, default=0, minimum=0, group="loop"),
        "directory": Port("directory", str, required=False, default="output/hex_vae", group="output", doc="Reconstruction pictures go here (the weights are saved by Save)."),
    }
    OUTPUTS = {"model": Port("model", HexVAEModel, doc="The weights; wire it to Save.")}
    MODULES = (DisplayModule("status", "line", "Run", value_key="status", size=(12, 1), group="overview", doc="Step, loss, held-out PSNR (the trip and the conversion alone), speed, peak memory."),
               DisplayModule("images", "image", "Reconstructions", value_key="images", size=(6, 6), group="pictures", doc="Held-out crops: original (or, with hex_compare, the conversion alone) left, reconstruction right."))

    def _specs(self, inp: Inputs) -> tuple[GridSpec, VAESpec]:
        """The grid (on the node's crop) and the network the model was made with."""
        model = inp.model
        if not isinstance(model, HexVAEModel):
            raise self.error(f"model needs a hex_vae (HexVAEModel), not {type(model).__name__}: wire Hex VAE Builder, Hex VAE Expander, "
                             "or Load holding a Hex VAE Trainer's file")
        if "grid" not in model.extra or "vae" not in model.extra:
            raise self.error("this VAE file does not say how its network is built, so it cannot be trained")
        saved = GridSpec.from_dict(model.extra["grid"])
        self._check_crop(inp.crop, saved.levels)
        density = saved.density if inp.density == "from model" else PRESET_DENSITIES[inp.density]
        return replace(saved, height=inp.crop, width=inp.crop, density=density), VAESpec.from_dict(model.extra["vae"])

    def _check_crop(self, crop: int, levels: int) -> None:
        if crop % max(8, 2 ** levels):
            raise self.error(f"the crop must be a multiple of {max(8, 2 ** levels)} for a network with {levels} halvings")

    def make(self, inp: Inputs) -> dict[str, Any]:
        model = inp.model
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
        net.load_state_dict(model.state)
        if inp.scales is not None:
            try:
                inp.scales.bind(net, device)
            except ValueError as error:
                raise self.error(str(error)) from error
        extra = {"grid": spec.to_dict(), "vae": vae_spec.to_dict()}
        autocast = self.context.settings.get("precision.autocast")
        feed = CropsAhead(train, inp.batch_size)
        trainer = VAETrainer(net, feed, VAEConfig(inp.steps, inp.batch_size, inp.learning_rate, inp.warmup, inp.kl, inp.seed, inp.ema, inp.lr_end), device,
                             None if autocast == "off" or device.type == "cpu" else resolve_dtype(autocast, torch.bfloat16), compile=inp.compile, resumed=model.step, scales=inp.scales)
        fixed = test.fixed(min(8, max(inp.batch_size, 4)))
        header = (f"{spec.kind} {crop}px, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, {len(paths) - held} pictures (+{held} held out)"
                  + (f", continuing from step {model.step}" if model.step else "")
                  + (f", {inp.scales.frozen_share:.0%} of the scaled weights frozen" if inp.scales is not None else "")
                  + (f", density {spec.density:g} (overridden)" if inp.density != "from model" else ""))
        directory = Path(inp.directory)
        if inp.compile:
            self._status(f"compiling the {spec.kind} network with torch.compile: the first step waits for the compiler (tens of seconds to a few minutes), "
                         "later steps are about twice as fast", [])
        try:
            self._train(inp, trainer, train, fixed, header, spec.kind, extra, directory)
        finally:
            feed.close()
        return {"model": trainer.export(extra)}

    def _train(self, inp: Inputs, trainer: VAETrainer, train: PictureCrops, fixed: torch.Tensor, header: str, grid: str, extra: dict, directory: Path) -> None:
        """The steps: report, evaluate, autosave and stop when asked; ``extra`` gets the latent scale at the end."""
        memory, shown, scores, loss = Accelerator(str(trainer.device)), [], {}, {}
        memory.reset_peak()
        warmed, reported = 0.0, False
        with self.context.task("Training", total=inp.steps) as task:
            for n in range(inp.steps):
                if self.context.should_cancel():
                    break
                try:
                    loss = trainer.step()
                except torch.OutOfMemoryError as error:
                    raise RuntimeError(f"out of memory in step {n + 1} ({header}, batch {inp.batch_size}, checkpointing "
                                       f"{'on' if inp.checkpointing else 'off'}): lower batch_size or crop, or turn checkpointing on; "
                                       f"the card said: {error}") from error
                if not warmed:
                    warmed = time.time()  # the first step also paid for the compiler and the card's first kernels: speed counts the steps after it
                task.update(n + 1)
                if inp.autosave_every and (n + 1) % inp.autosave_every == 0:
                    write(trainer.export(extra), directory, "autosave", overwrite=True, labelled=False)
                last = n + 1 == inp.steps
                if (inp.eval_every and (n + 1) % inp.eval_every == 0) or last:
                    scores = trainer.evaluate(fixed)
                    shown = self._pictures(trainer, fixed, n + 1, directory, grid, inp.hex_compare)
                if (n + 1) % 20 == 0 or last:
                    held_out = f"  held-out PSNR {scores['psnr']:.2f} dB (conversion alone {scores['conversion_psnr']:.1f}), {int(scores['latent_samples'])} latent samples" if scores else ""
                    fallback = ""
                    if trainer.compile_error and not reported:
                        fallback, reported = f"  |  torch.compile failed, ran eager: {trainer.compile_error}", True
                    skipped = f"  |  skipped {len(train.unreadable)} unreadable" if train.unreadable else ""
                    self._status(f"step {n + 1}/{inp.steps}  l1 {float(loss['l1']):.4f}{held_out}  {n / max(time.time() - warmed, 1e-9):.2f} it/s  "
                                 f"peak {(memory.peak_mb() or 0) / 1024:.1f} GB{fallback}{skipped}  |  {header}", shown)
        extra["latent_scale"] = trainer.latent_scale(fixed)

    def _status(self, text: str, shown: list[dict] | None = None) -> None:
        frame: dict[str, Any] = {"step": 1, "status": text}
        if shown:
            frame["images"] = shown
        self.context.report(f"node:{self.uid}", frame)

    @torch.no_grad()
    def _pictures(self, trainer: VAETrainer, fixed: torch.Tensor, step: int, directory: Path, grid: str, hex_compare: bool) -> list[dict]:
        recon = trainer.reconstruct(fixed)
        left = trainer.converted(fixed) if hex_compare else fixed
        label = "conversion" if hex_compare else "original"
        pairs = torch.cat([left, recon], dim=3).clamp(-1, 1)
        images = [Image(Recipe(prompt=f"{label} | reconstruction (step {step})", width=p.shape[-1], height=p.shape[-2]), ((p + 1) * 127.5).round().to(torch.uint8), {"step": step, "grid": grid, "left": label})
                  for p in pairs]
        store = ImageStore(directory / "reconstructions")
        for k, image in enumerate(images):
            store.save(image, stem=f"step{step:06d}_{k}")
        if not self.context.env.has("artifacts"):
            return []
        paths = self.context.env.service("artifacts").put(self.uid, images)
        return [{"path": p, "seed": 0, "width": i.pixels.shape[-1], "height": i.pixels.shape[-2], "prompt": i.recipe.prompt} for p, i in zip(paths, images, strict=True)]
