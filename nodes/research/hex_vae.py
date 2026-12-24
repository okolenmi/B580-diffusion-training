"""Hex VAE Trainer: trains a picture autoencoder whose latent lives on a hexagonal lattice (or on the square grid as its twin)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from hardware.accelerator import Accelerator, mixed_precision
from hardware.errors import is_out_of_memory
from data.pixels import to_uint8
from engine.generate.recipe import Image, ImageStore, Recipe
from graph import DisplayModule, Group, Inputs, Port
from nodes.base import EngineNode
from engine.savable import write
from research.hex.frame import FrameTrainer
from research.hex.grid import effective_param_count
from research.hex.heximage import HexCrops, HexSet, cell_patch, square_size
from research.hex.lattice import HexCells
from research.hex.pictures import CropsAhead, split_held_out
from research.hex.scales import UpdateScales
from research.hex.sizes import ladder, tie
from research.hex.spec import GridSpec, VAESpec
from research.hex.saved import HexVAEModel
from research.hex.vae_trainer import VAEConfig, VAETrainer


class HexVAETrainerNode(EngineNode):
    """Trains the autoencoder of ``model`` (from Hex VAE Builder, Hex VAE Expander, Load or an earlier run) on crops of stored hex pictures. The conversion happened once,
    when the folder was built; the encoder and decoder work on the lattice only, and the reconstruction loss is taken on the lattice. The status line reports, on pictures
    held out of training, the network's reconstruction in picture terms and the stored pictures' conversion loss against their sources, so what the lattice costs and what
    the network costs are separate. Reconstructions always show the stored field's own picture (the conversion alone) on the left and the reconstruction on the right (with frame averaging, one pass and then the six-pass average), so the
    difference between the halves is the network's alone. ``compile`` hands it to torch.compile (about twice the steps per second once compiled; the first step waits for the
    compiler, and a backend that cannot run it leaves the run in eager mode with a note in the status line)."""

    DISPLAY_NAME = "Hex VAE Trainer"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default", "precision.autocast")
    GROUPS = (Group("run", "Run"), Group("loop", "Training", collapsed=True), Group("loss", "Loss", collapsed=True), Group("output", "Output", collapsed=True))
    INPUTS = {
        "hexes": Port("hexes", HexSet, doc="Stored hex pictures (Hex Image Converter). About one picture in ten (at least one), picked by a hash of its file name, is held out for the reported numbers: the same pictures however the dataset grows."),
        "model": Port("model", HexVAEModel,
                      doc="The VAE to train (Hex VAE Builder for a new one, Hex VAE Expander for a grown one, Load for a saved one). Its network is used as it is; only the weights go on from "
                          "there, so the learning rate warms up again, and steps counts the new steps: the saved model's step adds them to the old."),
        "scales": Port("scales", UpdateScales, required=False,
                       doc="How much of each update every weight takes (from Hex VAE Expander: old weights frozen or slowed next to the new ones). Without it every weight is trained fully."),
        "crop_columns": Port("crop_columns", int, required=False, default=240, minimum=8, maximum=4096, group="run", doc="Width of the training crops in hex cells (columns of each parity array), rounded to a multiple of 2^levels of the model. The default patch 240x136 cells (65,280 cells) is the old 272px crop at density √3/2; at another density the same cells cover proportionally less or more of the picture. Memory grows with the patch's cell count."),
        "crop_rows": Port("crop_rows", int, required=False, default=136, minimum=8, maximum=4096, group="run", doc="Height of the training crops in hex cells (rows of each parity array). 136 with 240 columns makes a patch covering a roughly square piece of picture (row pitch is √3/2 of the column spacing, two parities)."),
        "crop_smallest": Port("crop_smallest", float, required=False, default=1.0, minimum=0.1, maximum=1.0, group="run",
                              doc="Train on crops of several sizes: from the crop above down to this share of its width, in steps of crop_step columns (rows follow at the same proportion, every side a "
                                  "multiple of 2^levels). Each batch has one size, drawn at random, and every size uses the same weights; the held-out score and pictures stay on the largest crop, so they remain "
                                  "comparable. 1 trains on the one size. A network trained on one size alone scores worse on others, and a small crop is mostly border."),
        "crop_step": Port("crop_step", int, required=False, default=32, minimum=8, maximum=1024, group="run", doc="Width in cells between the sizes of crop_smallest, rounded up to a multiple of 2^levels."),
        "frame_average": Port("frame_average", bool, required=False, default=False, group="loop",
                              doc="Hex only: run the shared trunk on all six 60-degree rotations of each crop (drawn twice the patch size so every rotation has true content) and average the counter-rotated reconstructions. The six-pass average is a different object from a single latent: it needs six encodes of the picture, and its score says little about one latent pass (long equal-time runs, docs/research/hex-grid.md: six passes about 29 dB against 27 for a plain net, one pass about 19 against 26). It defaults off. The status line and the pictures show both numbers when it is on. Costs about 6x the step time. Ignored on the square grid."),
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
        "edge_weight": Port("edge_weight", float, required=False, default=0.0, minimum=0.0, group="loss",
                            doc="Adds this times the L1 over the cells with the strongest contrast (the sharpest edge_share of each crop) to the L1 over all cells. A mean over the whole picture lets a blur on lines and "
                                "text cost little; this makes it cost more. 0 = off. The status line then also shows the edge L1."),
        "edge_share": Port("edge_share", float, required=False, default=0.1, minimum=0.01, maximum=0.5, group="loss", doc="Share of cells of each crop that count as edges for edge_weight."),
        "kl": Port("kl", float, required=False, default=1e-6, minimum=0.0, group="loss", doc="Weight of the KL term."),
        "eval_every": Port("eval_every", int, required=False, default=250, minimum=0, group="output", doc="Steps between reconstructions of held-out crops and the reported numbers; 0 = at the end."),
        "seed": Port("seed", int, required=False, default=0, minimum=0, group="loop"),
        "directory": Port("directory", str, required=False, default="output/hex_vae", group="output", doc="Reconstruction pictures go here (the weights are saved by Save)."),
    }
    OUTPUTS = {"model": Port("model", HexVAEModel, doc="The weights; wire it to Save.")}
    MODULES = (DisplayModule("status", "line", "Run", value_key="status", group="overview", doc="Step, loss, held-out PSNR, speed, peak memory; the header names the stored pictures' conversion loss."),
               DisplayModule("images", "image", "Reconstructions", value_key="images", group="pictures", doc="Held-out crops: the stored picture left, the one-pass reconstruction next to it (what a saved model delivers) and, with frame averaging, the six-pass average (what the reported PSNR scores) on the right."))

    def _specs(self, inp: Inputs) -> tuple[GridSpec, VAESpec, int, int]:
        """The tight grid the crops use, the network the model was made with, and its rows and columns of cells."""
        model = inp.model
        if not isinstance(model, HexVAEModel):
            raise self.error(f"model needs a hex_vae (HexVAEModel), not {type(model).__name__}: wire Hex VAE Builder, Hex VAE Expander, "
                             "or Load holding a Hex VAE Trainer's file")
        if "grid" not in model.extra or "vae" not in model.extra:
            raise self.error("this VAE file does not say how its network is built, so it cannot be trained")
        saved, vae_spec = model.grid_spec, model.spec
        levels = len(vae_spec.widths) - 1
        rows, columns = cell_patch(inp.crop_rows, inp.crop_columns, levels)
        if saved.kind not in ("hex", "square"):
            raise self.error(f"the saved model's grid kind {saved.kind!r} is unknown (it can train on hex or square)")
        return self._grid(saved.kind, rows, columns, inp.hexes.density, levels), vae_spec, rows, columns

    @staticmethod
    def _grid(kind: str, rows: int, columns: int, density: float, levels: int) -> GridSpec:
        if kind == "hex":
            return GridSpec("hex", rows=rows, columns=columns, density=density, levels=levels, tight=True)
        width, height = square_size(rows, columns, density, levels)
        return GridSpec("square", height=height, width=width, density=density, levels=levels)

    def make(self, inp: Inputs) -> dict[str, Any]:
        model, hexes = inp.model, inp.hexes
        if not isinstance(hexes, HexSet):
            raise self.error(f"hexes needs stored hex pictures (Hex Image Converter), not {type(hexes).__name__}")
        spec, vae_spec, rows, columns = self._specs(inp)
        device = torch.device(self.device)
        paths = [hexes.images.paths[i] for i in hexes.ids]
        if len(paths) < 2:
            raise self.error("the hex folder needs at least two pictures: one is held out")
        train_paths, held_paths = split_held_out(paths)
        by_path = {hexes.images.paths[i]: i for i in hexes.ids}
        train_ids, held_ids = [by_path[p] for p in train_paths], [by_path[p] for p in held_paths]
        held = len(held_ids)
        mode = "hex" if spec.kind == "hex" else "square"
        frame = bool(inp.frame_average and spec.kind == "hex")
        crop_rows, crop_columns = (2 * rows, 2 * columns) if frame else (rows, columns)
        sizes = ladder((rows, columns), inp.crop_smallest, inp.crop_step, spec.levels)
        times = 2 if frame else 1
        train = HexCrops(hexes, columns=crop_columns, rows=crop_rows, seed=inp.seed, ids=train_ids, mode=mode, levels=spec.levels, flip=True,
                         shapes=[(times * r, times * c) for r, c in sizes])
        test = HexCrops(hexes, columns=crop_columns, rows=crop_rows, seed=inp.seed, ids=held_ids, mode=mode, levels=spec.levels)
        grid = spec.build()
        torch.manual_seed(inp.seed)
        net = vae_spec.build(grid, inp.checkpointing)
        net.load_state_dict(model.state)
        siblings = {}
        for r, c in sizes[1:]:
            other = self._grid(spec.kind, r, c, spec.density, spec.levels)
            sibling = vae_spec.build(other.build(), inp.checkpointing)
            tie(sibling, net)
            siblings[(r, c) if spec.kind == "hex" else (other.height, other.width)] = sibling
        if inp.scales is not None:
            try:
                inp.scales.bind(net, device)
            except ValueError as error:
                raise self.error(str(error)) from error
        extra = {"grid": spec.as_dict(), "vae": vae_spec.as_dict()}
        autocast = self.context.settings.get("precision.autocast")
        feed = CropsAhead(train, inp.batch_size)
        trainer_cls = FrameTrainer if frame else VAETrainer
        extra_trainer = {"patch_shape": (rows, columns)} if frame else {}
        config = VAEConfig(steps=inp.steps, batch=inp.batch_size, lr=inp.learning_rate, warmup=inp.warmup, ema=inp.ema, seed=inp.seed,
                           kl=inp.kl, lr_end=inp.lr_end, edge_weight=inp.edge_weight, edge_share=inp.edge_share)
        trainer = trainer_cls(net, feed, config, device,
                              mixed_precision(autocast, device), compile=inp.compile, resumed=model.step, scales=inp.scales, siblings=siblings, **extra_trainer)
        fixed = test.fixed(min(8, max(inp.batch_size, 4)))
        if spec.kind == "hex":
            width, height = HexCells(rows, columns, density=spec.density, levels=spec.levels).pixel_size
        else:
            width, height = spec.width, spec.height
        conversion = sum(hexes.info(i).psnr_stored for i in held_ids) / held
        header = (f"{spec.kind} {rows}x{columns} cells ({width}x{height}px), density {spec.density:g}, {effective_param_count(net) / 1e6:.1f}M parameters, "
                  f"{len(train_ids)} pictures (+{held} held out, conversion alone {conversion:.1f} dB vs source)"
                  + (", frame-averaged (6 rotations)" if frame else "")
                  + (f", crops of {len(sizes)} sizes down to {sizes[-1][0]}x{sizes[-1][1]}" if len(sizes) > 1 else "")
                  + (f", edge L1 x{inp.edge_weight:g} on the sharpest {inp.edge_share:.0%}" if inp.edge_weight else "")
                  + (f", continuing from step {model.step}" if model.step else "")
                  + (f", {inp.scales.frozen_share:.0%} of the scaled weights frozen" if inp.scales is not None else ""))
        directory = Path(inp.directory)
        if inp.compile:
            self._status(f"compiling the {spec.kind} network with torch.compile: the first step waits for the compiler (tens of seconds to a few minutes), "
                         "later steps are about twice as fast", [])
        try:
            self._train(inp, trainer, train, fixed, header, spec.kind, extra, directory)
        finally:
            feed.close()
        return {"model": trainer.export(extra)}

    def _train(self, inp: Inputs, trainer: VAETrainer, train: HexCrops, fixed: torch.Tensor, header: str, grid: str, extra: dict, directory: Path) -> None:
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
                except Exception as error:  # noqa: BLE001 - only an out-of-memory is explained
                    if not is_out_of_memory(error):
                        raise
                    raise RuntimeError(f"out of memory in step {n + 1} ({header}, batch {inp.batch_size}, checkpointing "
                                       f"{'on' if inp.checkpointing else 'off'}): lower batch_size or the crop patch, or turn checkpointing on; "
                                       f"the card said: {error}") from error
                if not warmed:
                    warmed = time.time()  # the first step also paid for the compiler and the card's first kernels: speed counts the steps after it
                task.update(n + 1)
                if inp.autosave_every and (n + 1) % inp.autosave_every == 0:
                    write(trainer.export(extra), directory, "autosave", overwrite=True, labelled=False)
                last = n + 1 == inp.steps
                if (inp.eval_every and (n + 1) % inp.eval_every == 0) or last:
                    scores = trainer.evaluate(fixed)
                    shown = self._pictures(trainer, fixed, n + 1, directory, grid)
                if (n + 1) % 20 == 0 or last:
                    single = f" ({scores['psnr_single']:.2f} dB, edges {scores['psnr_single_edge']:.2f}, from one latent pass)" if "psnr_single" in scores else ""
                    held_out = (f"  held-out PSNR {scores['psnr']:.2f} dB, edges {scores['psnr_edge']:.2f} dB vs the stored pictures{single}, {int(scores['latent_samples'])} latent samples"
                                if scores else "")
                    fallback = ""
                    if trainer.compile_error and not reported:
                        fallback, reported = f"  |  torch.compile failed, ran eager: {trainer.compile_error}", True
                    skipped = f"  |  skipped {len(train.unreadable)} unreadable" if train.unreadable else ""
                    edge = f"  edge l1 {float(loss['edge']):.4f}" if "edge" in loss else ""
                    self._status(f"step {n + 1}/{inp.steps}  l1 {float(loss['l1']):.4f}{edge}{held_out}  {n / max(time.time() - warmed, 1e-9):.2f} it/s  "
                                 f"peak {(memory.peak_mb() or 0) / 1024:.1f} GB{fallback}{skipped}  |  {header}", shown)
        extra["latent_scale"] = trainer.latent_scale(fixed)

    def _status(self, text: str, shown: list[dict] | None = None) -> None:
        frame: dict[str, Any] = {"step": 1, "status": text}
        if shown:
            frame["images"] = shown
        self.context.report(f"node:{self.uid}", frame)

    @torch.no_grad()
    def _pictures(self, trainer: VAETrainer, fixed: torch.Tensor, step: int, directory: Path, grid: str) -> list[dict]:
        recon = trainer.reconstruct(fixed)
        left = trainer.converted(fixed)
        label = "stored"
        six = getattr(trainer, "reconstruct_six", None)
        panels = [left, recon] + ([six(fixed)] if six else [])
        pairs = torch.cat(panels, dim=3)
        caption = f"{label} | one pass | six passes" if six else f"{label} | reconstruction"
        images = [Image(Recipe(prompt=f"{caption} (step {step})", width=p.shape[-1], height=p.shape[-2]), to_uint8(p), {"step": step, "grid": grid, "left": label})
                  for p in pairs]
        store = ImageStore(directory / "reconstructions")
        for k, image in enumerate(images):
            store.save(image, stem=f"step{step:06d}_{k}")
        if not self.context.env.has("artifacts"):
            return []
        paths = self.context.env.service("artifacts").put(self.uid, images)
        return [{"path": p, "seed": 0, "width": i.pixels.shape[-1], "height": i.pixels.shape[-2], "prompt": i.recipe.prompt} for p, i in zip(paths, images, strict=True)]
