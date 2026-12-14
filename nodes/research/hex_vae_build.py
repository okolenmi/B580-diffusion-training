"""Hex VAE Builder: the weights of a new picture autoencoder, before any training."""

from __future__ import annotations

from typing import Any

import torch

from graph import Group, Inputs, Port
from graph.node import Node
from nodes.research.hex_trainer import numbers
from research.hex.lattice import PEAK_EFFICIENCY_DENSITY
from research.hex.spec import GridSpec, VAESpec
from research.hex.vae import HexVAEModel


class HexVAEBuilderNode(Node):
    """Makes a new, untrained autoencoder: its grid, widths, blocks and latent. Training is a separate node (Hex VAE Trainer), so the choices that describe a network and
    those that describe a run never share a node. The result can be trained at any crop size: the network is convolutional."""

    DISPLAY_NAME = "Hex VAE Builder"
    CATEGORY = "Research"
    RESEARCH = True
    GROUPS = (Group("model", "Network"),)
    INPUTS = {
        "grid": Port("grid", str, required=False, default="hex", choices=("hex", "square"), group="model", doc="`square` is the same network on the ordinary grid: the twin to compare against."),
        "density": Port("density", float, required=False, default=PEAK_EFFICIENCY_DENSITY, minimum=0.5, maximum=3.0, group="model",
                        doc="Hexagonal samples per picture pixel. The default √3/2≈0.87 holds the pixels' 0.5 cycles/px in every direction with the fewest samples "
                            "(86.6% of the pixel count); 1.75 and more hold the pixels' whole band; the lattice (and the cost) grows with it."),
        "widths": Port("widths", str, required=False, default="32 64 128 128", group="model", doc="Channels per level, finest first; four numbers halve the grid three times (8 x 8 fewer cells)."),
        "blocks": Port("blocks", int, required=False, default=1, minimum=1, maximum=4, group="model"),
        "latent": Port("latent", int, required=False, default=4, minimum=1, maximum=64, group="model", doc="Channels of the latent (SDXL's has 4)."),
        "seed": Port("seed", int, required=False, default=0, minimum=0, group="model"),
    }
    OUTPUTS = {"model": Port("model", HexVAEModel, doc="The untrained weights; wire it to Hex VAE Trainer, or to Save.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        widths = numbers(inp.widths)
        if len(widths) < 2 or any(w <= 0 for w in widths):
            raise self.error("widths: two or more positive numbers, finest level first")
        spec = GridSpec(inp.grid, 256, 256, inp.density, len(widths) - 1)
        vae = VAESpec(widths, inp.blocks, inp.latent, 3, 8 if min(widths) % 8 == 0 else 1)
        torch.manual_seed(inp.seed)
        net = vae.build(spec.build())
        return {"model": HexVAEModel({k: v.detach().clone() for k, v in net.state_dict().items()}, 0, {}, {"grid": spec.to_dict(), "vae": vae.to_dict()})}
