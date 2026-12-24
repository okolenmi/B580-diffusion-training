"""Decoding latents to pictures with a VAE part and putting them on a node's card."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence
from typing import Any

import torch

from engine.generate.recipe import Image, ImageStore, Recipe
from families.api.conditioning import prompt_line
from nodes.base import EngineNode
from nodes.cards import card_pictures


def show_latents(node: EngineNode, vae_part, latents: torch.Tensor, prompts: Sequence[str], directory: Path, stem: str, seed: int, meta: dict[str, Any]) -> list[dict]:
    """Decode ``latents`` (B, C, H, W, on the picture grid), write them under ``directory`` and return what the node's image module shows."""
    images = []
    with node.machine.vae_decoder(vae_part) as decode, torch.no_grad():
        for prompt, z in zip(prompts, latents, strict=True):
            pixels = decode(z[None].to(node.device))[0].cpu()
            images.append(Image(Recipe(prompt=prompt_line(prompt), seed=seed, width=pixels.shape[-1], height=pixels.shape[-2]), pixels, dict(meta)))
    store = ImageStore(directory)
    for k, image in enumerate(images):
        store.save(image, stem=f"{stem}_{k}")
    return card_pictures(node, images)
