"""Decoding latents to pictures with a VAE part and putting them on a node's card."""

from __future__ import annotations

import gc
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import torch

from hardware.accelerator import Accelerator
from engine.generate.decoding import LatentDecoder
from engine.generate.recipe import Image, ImageStore, Recipe
from nodes.dataset.pictures import prompt_text
from nodes.generate.shelf_access import shelf_of


def show_latents(node, vae_part, latents: torch.Tensor, prompts: Sequence[str], directory: Path, stem: str, seed: int, meta: dict[str, Any]) -> list[dict]:
    """Decode ``latents`` (B, C, H, W, on the picture grid), write them under ``directory`` and return what the node's image module shows."""
    family, device = node.family(vae_part.family_id), node.device
    vae = family.load_vae(vae_part, device=device, dtype=node.machine.dtype(vae_part.dtype, "precision.vae", torch.float32))
    images = []
    try:
        decode = LatentDecoder(vae.decode, shelf_of(node.context, device).yield_room)
        with torch.no_grad():
            for prompt, z in zip(prompts, latents, strict=True):
                pixels = decode(z[None].to(device))[0].cpu()
                images.append(Image(Recipe(prompt=prompt_text(prompt), width=pixels.shape[-1], height=pixels.shape[-2]), pixels, dict(meta)))
    finally:
        del vae
        gc.collect()
        Accelerator(device).empty_cache()
    store = ImageStore(directory)
    for k, image in enumerate(images):
        store.save(image, stem=f"{stem}_{k}")
    if not node.context.env.has("artifacts"):
        return []
    paths = node.context.env.service("artifacts").put(node.uid, images)
    return [{"path": p, "seed": seed, "width": i.pixels.shape[-1], "height": i.pixels.shape[-2], "prompt": i.recipe.prompt} for p, i in zip(paths, images, strict=True)]
