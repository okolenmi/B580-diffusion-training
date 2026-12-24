"""Decode Image: latents to pixels with the VAE, in tiles when the whole image does not fit."""

from __future__ import annotations

from typing import Any

import torch

from engine.handles import Images, Latents
from families.api.parts import VAEPart
from graph import Inputs, Port
from nodes.base import EngineNode


class DecodeImageNode(EngineNode):
    DISPLAY_NAME = "Decode Image"
    CATEGORY = "Generation"
    READS_SETTINGS = ("device.default", "precision.vae")
    INPUTS = {
        "vae": Port("vae", VAEPart),
        "latents": Port("latents", Latents),
    }
    OUTPUTS = {"images": Port("images", Images)}

    def make(self, inp: Inputs) -> dict[str, Any]:
        latents: Latents = inp.latents
        pixels = []
        with self.machine.vae_decoder(inp.vae) as decode, torch.no_grad(), self.context.task("Decoding", total=len(latents.recipes)) as task:
            for index in range(len(latents.recipes)):
                pixels.append(decode(latents.tensor[index:index + 1])[0].cpu())
                task.update(index + 1)
        return {"images": Images(torch.stack(pixels), latents.recipes, latents.meta)}
