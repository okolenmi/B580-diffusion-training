"""The SDXL family: one object that wires its areas together for the nodes."""

from __future__ import annotations

from diffusion.ddpm import DDPMObjective

from ..general.family import ModelFamily
from . import adapters, conditioning, denoiser, latents
from .fingerprint import FAMILY_ID, LABEL


class SDXLFamily(ModelFamily):
    id = FAMILY_ID
    label = LABEL
    layout = adapters.LAYOUT
    latent_spec = latents.LATENTS
    generation = "eps"
    objective = DDPMObjective
    load_text_encoder = staticmethod(conditioning.load_text_encoder)
    conditioning_kit = conditioning.SDXLConditioningKit
    load_denoiser = staticmethod(denoiser.load_denoiser)
    load_vae = staticmethod(latents.load_vae)


FAMILY = SDXLFamily()
