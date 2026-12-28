"""Training Pictures: the pictures the training step receives, decoded, to look at."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from data.batcher import Batcher, Example
from engine.conditioner import Conditioner
from engine.generate.recipe import Image, ImageStore, Recipe
from families.api.conditioning import prompt_line
from families.api.parts import VAEPart
from graph import DisplayModule, Inputs, Port
from nodes.base import EngineNode
from nodes.cards import card_pictures
from storage.names import clean_name

SHOWN = 24  # pictures the node's own display lists; every picture is saved


def batch_indices(total: int, wanted: int) -> list[int]:
    """``wanted`` batches spread evenly over an epoch of ``total`` (all of them when ``wanted`` is 0 or more than there are)."""
    if wanted <= 0 or wanted >= total:
        return list(range(total))
    return sorted({round(k * (total - 1) / max(wanted - 1, 1)) for k in range(wanted)})


class TrainingPicturesNode(EngineNode):
    """Decodes the latents of chosen batches the way the step sees them: cut out of the bucket's canvas by the validity mask, so the padding is not
    there, with the prompt each gets in that epoch (with a conditioner wired). What looks wrong here (a stretched, shifted, flipped, cropped or broken picture) is what
    the model is trained on. The batches are rebuilt from the batcher's own plan and seed, so the same ones are trained on."""

    DISPLAY_NAME = "Training Pictures"
    CATEGORY = "Debug"
    READS_SETTINGS = ("device.default", "precision.vae")
    INPUTS = {
        "batches": Port("batches", Batcher),
        "conditioner": Port("conditioner", Conditioner, required=False, doc="Shows with each picture the captions it is trained with."),
        "vae": Port("vae", VAEPart, doc="Decodes the cached latents; the one the cache was built with shows what the model really gets."),
        "epoch": Port("epoch", int, required=False, default=0, minimum=0, doc="The epoch whose plan, padding offsets and prompts are shown."),
        "batches_shown": Port("batches_shown", int, required=False, default=4, minimum=0,
                              doc="How many batches, spread evenly over the epoch; 0 = all of them (every picture of the epoch)."),
        "directory": Port("directory", str, required=False, default="output/training-pictures",
                          doc="Where the PNGs and an index.json (prompt, size, canvas, offset of each) go. Files of the previous export here are replaced."),
    }
    OUTPUTS = {"saved": Port("saved", int, doc="Pictures written.")}
    LIVE_FRAMES = ("image",)
    MODULES = (DisplayModule("images", "image", "Pictures", value_key="images", group="pictures",
                             doc="The decoded pictures, with their prompts."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        batcher: Batcher = inp.batches
        part: VAEPart = inp.vae
        total = len(batcher.plan_for(inp.epoch).batches)
        indices = batch_indices(total, inp.batches_shown)
        examples = list(batcher.examples(inp.epoch, indices))
        images: list[Image] = []
        with self.machine.vae_decoder(part) as decode, torch.no_grad(), self.context.task("Decoding", total=len(examples)) as task:
            for n, example in enumerate(examples):
                prompt = inp.conditioner.texts([example.sample], example.epoch)[0] if inp.conditioner is not None else ""
                images.append(self._image(example, decode(example.latent[None])[0].cpu(), prompt))
                task.update(n + 1)
        paths = self._save(Path(inp.directory), images)
        self._show(images)
        return {"saved": len(paths)}

    @staticmethod
    def _image(example: Example, pixels: torch.Tensor, prompt: str) -> Image:
        height, width = pixels.shape[-2:]
        meta = {"sample": example.sample, "epoch": example.epoch, "batch": example.batch, "canvas_latent": list(example.canvas),
                "offset_latent": list(example.offset), "size_px": list(example.size_px), "prompt": prompt_line(prompt)}
        return Image(Recipe(prompt=meta["prompt"], width=width, height=height), pixels, meta)

    @staticmethod
    def _save(directory: Path, images: list[Image]) -> list[Path]:
        index = directory / "index.json"
        if index.is_file():
            for old in json.loads(index.read_text(encoding="utf8")):
                (directory / old["file"]).unlink(missing_ok=True)
        store = ImageStore(directory)
        return [store.save(image, stem=f"e{image.meta['epoch']}_b{image.meta['batch']}_{k}_{clean_name(image.meta['sample'])[:60]}")
                for k, image in enumerate(images)]

    def _show(self, images: list[Image]) -> None:
        if listed := card_pictures(self, images[:SHOWN]):
            self.show({"step": 1, "images": listed})
