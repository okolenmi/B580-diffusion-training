"""Dataset Library: pick a dataset and a set in it."""

from __future__ import annotations

from dataclasses import replace

from itertools import combinations
from typing import Any

from data.library import CHANNELS, DEFAULT_SET
from graph import Group, Inputs, Node, Port
from storage.text import WORDS, items
from nodes.datasets import library_of
from .handles import ImageSet

class DatasetLibraryNode(Node):
    DISPLAY_NAME = "Dataset Library"
    CATEGORY = "Dataset"
    GROUPS = (Group("filter", "Filter", collapsed=True),)
    INPUTS = {
        "dataset": Port("dataset", str, picker="dataset", doc="A dataset created on the Datasets page."),
        "set": Port("set", str, required=False, default=DEFAULT_SET, doc="Training set inside the dataset."),
        "only": Port("only", str, required=False, default="", group="filter",
                     doc="Only these images, by id, separated by spaces or commas; empty takes every image of the set. The Datasets page fills it in to caption a selection."),
        "min_side": Port("min_side", int, required=False, default=0, minimum=0, unit="px", group="filter",
                         doc="Skip images whose shorter side is smaller than this."),
        "caption_required": Port("caption_required", str, required=False, default="", group="filter",
                                 choices=("", *CHANNELS, *(" ".join(pair) for pair in combinations(CHANNELS, 2))),
                                 doc="Skip images with no caption in this channel; with two named, in either of them."),
    }
    OUTPUTS = {"dataset": Port("dataset", ImageSet, doc="The dataset's items: image ids, paths, sizes and captions, and which dataset they belong to (its caches and library). No pixels are read.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        with library_of(self.context, inp.dataset) as library:
            images = library.snapshot(inp.set, min_side=inp.min_side, caption_required=items(inp.caption_required, separators=WORDS), only=items(inp.only, separators=WORDS) or None)
        if not len(images):
            raise self.error(f"{inp.dataset!r} has no images in set {inp.set!r} after the filters")
        return {"dataset": replace(images, dataset=inp.dataset)}
