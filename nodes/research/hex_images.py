"""Hex images as data: the converter into a dataset's hex pictures, and a preview of what was stored."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from data.library import ImageSet
from engine.generate.recipe import Image, ImageStore, Recipe
from graph import DisplayModule, Group, Inputs, Port
from nodes.base import EngineNode
from research.hex.heximage import ConvertSpec, HexSet, HexStore
from research.hex.lattice import PEAK_EFFICIENCY_DENSITY

_SERVICE = "datasets"


class HexImageConverterNode(EngineNode):
    """Converts a dataset's pictures once into stored hex pictures (the brick layout of ``research/hex``), under the
    dataset's own folder, and returns the handle every later experiment reads. A picture is capped at ``base`` pixels
    on its shorter side and ``max_aspect * base`` on its longer one, so a square 1024px picture holds about 0.95 M
    cells at the default density √3/2 (1.07 M at density 1) and a 2:1 picture twice that; smaller pictures are never enlarged. The conversion's measured
    loss (against the source, before and after the uint8 storage) is recorded per picture and reported here. A folder
    made with a different spec is a different folder; ``rebuild`` only re-converts pictures already in this one."""

    DISPLAY_NAME = "Hex Image Converter"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default",)
    GROUPS = (Group("convert", "Conversion"), Group("output", "Output", collapsed=True))
    INPUTS = {
        "dataset": Port("dataset", ImageSet,
                        doc="Pictures to convert (Dataset Library). The hex folder lives in this dataset's folder, so every experiment that wires the same dataset and settings reads the same stored cells."),
        "density": Port("density", float, required=False, default=PEAK_EFFICIENCY_DENSITY, minimum=0.5, maximum=3.0, group="convert",
                        doc="Hexagonal samples per picture pixel. √3/2≈0.87 (peak efficiency) holds the 0.5 cycles/px band with 86.6% of the cells; 1.0 is as many cells as pixels; "
                            "1.75 holds the pixels' whole square band (1.75x the cells, the smallest conversion loss)."),
        "base": Port("base", int, required=False, default=1024, minimum=64, maximum=4096, step=64, unit="px", group="convert",
                     doc="Cap of the shorter side of the converted picture. The longer side may reach max_aspect times this, so memory grows with the aspect, not its square."),
        "max_aspect": Port("max_aspect", float, required=False, default=2.0, minimum=1.0, maximum=4.0, group="convert",
                           doc="Cap of the longer side as a multiple of base. 2 keeps 2:1 pictures at about twice the cells of a square one."),
        "refine": Port("refine", int, required=False, default=3, minimum=0, maximum=8, group="convert",
                       doc="Back-projection passes after the first sampling. 3 makes the stored cells agree with the square picture; more only feeds interpolation noise back."),
        "rebuild": Port("rebuild", bool, required=False, default=False, group="output",
                        doc="Re-convert pictures that already have a file in this folder (their source may have changed). Off reuses them and only converts new pictures."),
        "preview": Port("preview", bool, required=False, default=True, group="output",
                        doc="Also write a PNG of the picture the stored cells represent (the conversion alone), for a quick look without a reader."),
    }
    OUTPUTS = {"hexes": Port("hexes", HexSet, doc="The stored hex pictures: ids, paths, exact cell counts and the conversion's measured PSNR. Wire it to Hex VAE Trainer or Hex Image Preview.")}
    MODULES = (DisplayModule("status", "line", "Folder", value_key="status", size=(12, 1), group="overview",
                             doc="Pictures converted or reused, cells, conversion PSNR against the sources, and where the folder is."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        images = inp.dataset
        if not images.dataset:
            raise self.error("the dataset port has no dataset name; wire it from Dataset Library")
        spec = ConvertSpec(density=inp.density, base=inp.base, max_aspect=inp.max_aspect, refine=inp.refine)
        store = HexStore(self.context.env.service(_SERVICE).hexes(images.dataset) / spec.key, spec)
        with self.context.task("Converting pictures", total=len(images)) as task:
            stats = store.build(images, device=self.device, overwrite=inp.rebuild, make_preview=inp.preview,
                                progress=lambda done, total: task.update(done, total),
                                should_stop=self.context.should_cancel)
        if stats.skipped:
            first = "; ".join(f"{Path(p).name}: {e}" for p, e in stats.skipped[:3])
            self.context.report("warning", {"node": self.uid, "message": f"Hex Image Converter: {len(stats.skipped)} picture(s) skipped; first: {first}"})
        try:
            hexes = store.view(images, skip_missing=True)
        except LookupError as error:
            raise self.error(f"{error}; first skipped picture: {stats.skipped[0][0]}: {stats.skipped[0][1]}" if stats.skipped else str(error)) from error
        quality = hexes.psnr
        self._status(f"{stats.converted} converted, {stats.reused} reused, {hexes.cells / 1e6:.2f}M cells in {len(hexes)} pictures; "
                     f"conversion {quality['stored_mean']:.1f} dB mean (min {quality['stored_min']:.1f}) against the sources; "
                     f"{self.context.env.service(_SERVICE).hexes(images.dataset) / spec.key}")
        return {"hexes": hexes}

    def _status(self, text: str) -> None:
        self.context.report(f"node:{self.uid}", {"step": 1, "status": text})


class HexImagePreviewNode(EngineNode):
    """Reads stored hex pictures back from their files, decodes the brick cells to ordinary 2D pictures, writes them as
    PNGs and shows them. This is the quick look at the data itself: no network, no VAE. ``ids`` picks pictures by id,
    otherwise the first ``count`` of the folder are shown."""

    DISPLAY_NAME = "Hex Image Preview"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default",)
    GROUPS = (Group("view", "View"), Group("output", "Output", collapsed=True))
    INPUTS = {
        "hexes": Port("hexes", HexSet, doc="Stored hex pictures (Hex Image Converter)."),
        "ids": Port("ids", str, required=False, default="", group="view",
                    doc="Comma- or space-separated image ids; empty takes the first count pictures."),
        "count": Port("count", int, required=False, default=4, minimum=1, maximum=32, group="view"),
        "directory": Port("directory", str, required=False, default="output/hex_preview", group="view"),
    }
    OUTPUTS = {"folder": Port("folder", str, doc="Where the preview PNGs were written.")}
    MODULES = (DisplayModule("images", "image", "Stored pictures", value_key="images", size=(6, 6), group="pictures",
                             doc="The 2D picture each stored hex field represents, decoded from the file."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        hexes = inp.hexes
        if not isinstance(hexes, HexSet):
            raise self.error(f"hexes needs stored hex pictures, not {type(hexes).__name__}")
        wanted = [part for part in inp.ids.replace(",", " ").split() if part] or list(hexes.ids[:inp.count])
        missing = [i for i in wanted if i not in hexes.entries]
        if missing:
            raise self.error(f"no stored picture with id {missing[0]!r}; the folder has {len(hexes)} pictures (first: {hexes.ids[0]})")
        directory = Path(inp.directory)
        store = ImageStore(directory)
        images: list[Image] = []
        with torch.no_grad():
            for image_id in wanted:
                pixels = hexes.preview(image_id, self.device)
                info = hexes.info(image_id)
                images.append(Image(Recipe(prompt=f"hex preview {image_id}", width=pixels.shape[-1], height=pixels.shape[-2]),
                                    ((pixels.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8),
                                    {"hex": image_id, "cells": info.cells, "psnr_stored": info.psnr_stored, "source": info.source}))
        for k, image in enumerate(images):
            store.save(image, stem=f"{k:03d}_{images[k].meta['hex']}")
        shown: list[dict] = []
        if self.context.env.has("artifacts"):
            paths = self.context.env.service("artifacts").put(self.uid, images)
            shown = [{"path": path, "seed": 0, "width": image.pixels.shape[-1], "height": image.pixels.shape[-2], "prompt": image.recipe.prompt}
                     for path, image in zip(paths, images, strict=True)]
        self.context.report(f"node:{self.uid}", {"step": 1, "images": shown, "status": f"{len(images)} stored picture(s) read from {hexes.root}"})
        return {"folder": str(directory)}
