"""Normalisation layers used by more than one network."""

from __future__ import annotations

from torch import nn


def group_norm(channels: int) -> nn.GroupNorm:
    """The 32-group norm of the latent-diffusion UNet's transformers and of the KL autoencoder."""
    return nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6, affine=True)
