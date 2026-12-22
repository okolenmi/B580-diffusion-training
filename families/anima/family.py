"""The Anima family: one object that wires its areas together for the nodes."""

from __future__ import annotations

from ..general.family import ModelFamily
from . import adapters, conditioning, denoiser, latents, objective
from .fingerprint import FAMILY_ID, LABEL


class AnimaFamily(ModelFamily):
    id = FAMILY_ID
    label = LABEL
    layout = adapters.LAYOUT
    latent_spec = latents.LATENTS
    generation = "flow"
    objective = objective.AnimaObjective
    load_text_encoder = staticmethod(conditioning.load_text_encoder)
    conditioning_kit = conditioning.AnimaConditioningKit
    load_denoiser = staticmethod(denoiser.load_denoiser)
    load_vae = staticmethod(latents.load_vae)


FAMILY = AnimaFamily()
