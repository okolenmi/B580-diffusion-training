"""Prompt nodes: start a prompt table from the captions, then append stages to it."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from data.library import CHANNELS
from data.prompts import CaptionDropout, CaptionPool, PromptTable, SplitTable, TagShuffle, TagSwap
from graph import Inputs, Node, Port
from .handles import ImageSet


class CaptionsNode(Node):
    """Base captions of one channel, the start of every prompt chain."""

    DISPLAY_NAME = "Captions"
    CATEGORY = "Dataset"
    READS_SETTINGS = ("seed.base",)
    INPUTS = {
        "images": Port("images", ImageSet),
        "channel": Port("channel", str, required=False, default="text", choices=CHANNELS),
        "seed": Port("seed", int, required=False, minimum=0,
                     doc="Seeds every stage after this node; the same seed gives the same prompts in every epoch. Empty derives it from the graph's base seed."),
    }
    OUTPUTS = {"prompts": Port("prompts", PromptTable)}

    def make(self, inp: Inputs) -> dict[str, Any]:
        images = inp.images
        if images is not None and len(images) and not any(images.caption(i, inp.channel).strip() for i in images.ids):
            # Empty prompts train unconditionally and quietly ruin a run; another filled channel means the
            # channel choice, not the data, is wrong (a library with no captions anywhere still passes).
            filled = [c for c in CHANNELS if c != inp.channel and any(images.caption(i, c).strip() for i in images.ids)]
            if filled:
                raise self.error(f"channel {inp.channel!r} is empty for every image but {filled} has captions; "
                                   f"set the channel to one that is filled instead of training on empty prompts")
        return {"prompts": PromptTable.from_images(inp.images, inp.channel, seed=self.derived_seed(inp.seed))}

    def diagnostics(self, inp: Inputs) -> dict[str, list[str]]:
        images = inp.images
        if images is None or not len(images):
            return {}
        if any(images.caption(i, inp.channel).strip() for i in images.ids):
            return {}
        filled = [c for c in CHANNELS if c != inp.channel and any(images.caption(i, c).strip() for i in images.ids)]
        if not filled:
            return {}
        return {"channel": [f"channel {inp.channel!r} is empty for every image but {filled} has captions; "
                             "training would run on empty prompts - set the channel to one that is filled"]}


class SplitPromptsNode(Node):
    """Each SDXL text encoder reads its own prompts: CLIP-L one chain, CLIP-G another (tags for one, a description for the other)."""

    DISPLAY_NAME = "Prompts per Encoder"
    CATEGORY = "Dataset"
    INPUTS = {
        "clip_l": Port("clip_l", PromptTable, doc="What CLIP-L reads."),
        "clip_g": Port("clip_g", PromptTable, doc="What CLIP-G reads; its pooled output also steers the whole image."),
    }
    OUTPUTS = {"prompts": Port("prompts", PromptTable)}

    def make(self, inp: Inputs) -> dict[str, Any]:
        if len(inp.clip_l) != len(inp.clip_g):
            raise self.error("the two chains must start from the same images")
        return {"prompts": SplitTable({"l": inp.clip_l, "g": inp.clip_g})}


class _StageNode(Node, base=True):
    """A node that returns its input table with one stage appended."""

    OUTPUTS = {"prompts": Port("prompts", PromptTable)}
    CATEGORY = "Dataset"

    @abstractmethod
    def stage(self, inp: Inputs): ...

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"prompts": inp.prompts.with_stage(self.stage(inp))}


class CaptionPoolNode(_StageNode):
    DISPLAY_NAME = "Caption Pool"
    INPUTS = {
        "prompts": Port("prompts", PromptTable),
        "mode": Port("mode", str, required=False, default="captions", choices=("captions", "parts")),
        "n_min": Port("n_min", int, required=False, default=1, minimum=1),
        "n_max": Port("n_max", int, required=False, default=3, minimum=1),
        "include_own": Port("include_own", bool, required=False, default=True),
        "dividers": Port("dividers", str, required=False, default=".,", advanced=True),
    }

    def stage(self, inp):
        return CaptionPool(inp.n_min, inp.n_max, inp.mode, inp.include_own, inp.dividers)


class CaptionDropoutNode(_StageNode):
    DISPLAY_NAME = "Caption Dropout"
    INPUTS = {
        "prompts": Port("prompts", PromptTable),
        "p": Port("p", float, required=False, default=0.1, minimum=0.0, maximum=1.0, step=0.01),
        "mode": Port("mode", str, required=False, default="substitute", choices=("substitute", "empty")),
    }

    def stage(self, inp):
        return CaptionDropout(inp.p, inp.mode)


class TagSwapNode(_StageNode):
    DISPLAY_NAME = "Tag Swap"
    INPUTS = {
        "prompts": Port("prompts", PromptTable),
        "mode": Port("mode", str, required=False, default="random", choices=("random", "walk"),
                     doc="random: a new tag each epoch. walk: the tags in order, one per epoch."),
        "keep_first": Port("keep_first", int, required=False, default=0, minimum=0,
                           doc="Leading tags (a trigger word, say) that always stay."),
    }

    def stage(self, inp):
        return TagSwap(inp.mode, inp.keep_first)


class TagShuffleNode(_StageNode):
    DISPLAY_NAME = "Tag Shuffle"
    INPUTS = {
        "prompts": Port("prompts", PromptTable),
        "keep_first": Port("keep_first", int, required=False, default=0, minimum=0),
        "drop": Port("drop", float, required=False, default=0.0, minimum=0.0, maximum=0.99, step=0.01,
                     doc="Chance of dropping each tag (the first tags stay)."),
    }

    def stage(self, inp):
        return TagShuffle(inp.keep_first, inp.drop)
