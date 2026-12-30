"""Hex VAE Builder: the weights of a new picture autoencoder, before any training."""

from __future__ import annotations

from typing import Any

import torch

from graph import Group, Inputs, Port
from graph.node import Node
from research.hex.spec import GridSpec, VAESpec
from research.hex.saved import HexVAEModel
from storage.text import WORDS, items


class HexVAEBuilderNode(Node):
    """Makes a new, untrained autoencoder: its grid, widths, blocks and latent. Training is a separate node (Hex VAE Trainer), so the choices that describe a network and
    those that describe a run never share a node. The result can be trained at any crop size: the network is convolutional. The 256px stand-in grid recorded with the
    untrained weights is replaced by the stored hex pictures' tight grid when the trainer starts, so no density choice is needed here."""

    DISPLAY_NAME = "Hex VAE Builder"
    CATEGORY = "Research"
    READS_SETTINGS = ("seed.base",)
    RESEARCH = True
    GROUPS = (Group("model", "Network"),)
    INPUTS = {
        "grid": Port("grid", str, required=False, default="hex", choices=("hex", "square"), group="model", doc="`square` is the same network on the ordinary grid: the twin to compare against."),
        "widths": Port("widths", str, required=False, default="32 64 128 128", group="model", doc="Channels per level, finest first; four numbers halve the grid three times (8 x 8 fewer cells)."),
        "blocks": Port("blocks", int, required=False, default=1, minimum=1, maximum=4, group="model"),
        "latent": Port("latent", int, required=False, default=4, minimum=1, maximum=64, group="model", doc="Channels of the latent (SDXL's has 4)."),
        "seed": Port("seed", int, required=False, minimum=0, group="model", doc="Seed of the starting weights; empty: the graph's seed."),
    }
    OUTPUTS = {"model": Port("model", HexVAEModel, doc="The untrained weights; wire it to Hex VAE Trainer, or to Save.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        widths = items(inp.widths, int, WORDS)
        if len(widths) < 2 or any(w <= 0 for w in widths):
            raise self.error("widths: two or more positive numbers, finest level first")
        spec = GridSpec(inp.grid, 256, 256, 1.0, len(widths) - 1)
        vae = VAESpec(widths, inp.blocks, inp.latent, 3, 8 if min(widths) % 8 == 0 else 1)
        torch.manual_seed(self.resolve_seed(inp.seed))
        net = vae.build(spec.build())
        return {"model": HexVAEModel({k: v.detach().clone() for k, v in net.state_dict().items()}, 0, {}, {"grid": spec.as_dict(), "vae": vae.as_dict()})}
