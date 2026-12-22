"""SDXL's latent space and VAE loading."""

from __future__ import annotations

import torch

from storage.tensors import TensorFile

from ..api.parts import ModelPart
from ..general.vae.autoencoder import SDXL_DDCONFIG, AutoencoderKL
from ..general.vae.codec import LatentSpec, VAECodec

# Where each channel of the scaled latents leans in colour, from ComfyUI's latent formats; ``(latents @ RGB + BIAS + 1) / 2`` is a blurry picture without a decoder.
RGB = ((0.3651, 0.4232, 0.4341), (-0.2533, -0.0042, 0.1068), (0.1076, 0.1111, -0.0362), (-0.3165, -0.2492, -0.2188))
RGB_BIAS = (0.1084, -0.0175, -0.0011)

LATENTS = LatentSpec(channels=4, spatial_factor=8, scale=0.13025, rgb=RGB, rgb_bias=RGB_BIAS)


def load_vae(part: ModelPart, *, device="cpu", dtype: torch.dtype = torch.float32) -> VAECodec:
    """Build the codec from the ``vae`` part of a Load Model node (strict: a VAE that does not fit is an error)."""
    state = TensorFile.read(part.source.path, part.source.prefix, dtype=dtype)
    with torch.device("meta"):
        model = AutoencoderKL(4, SDXL_DDCONFIG)
    return VAECodec.load(model, state, LATENTS, device, dtype)
