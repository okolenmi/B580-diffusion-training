"""A family's network as the rest of the trainer drives it: where it lives, its dtype, its blocks and how its attention runs.

A family subclasses ``Denoiser`` and gives it ``predict``, the one call that knows what its conditioning holds.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, Self

import torch
from torch import Tensor, nn

from .attention_modes import MODES as ATTENTION_MODES, fused_attention_status


class Denoiser:
    """``model`` has to offer ``set_checkpointer``, ``checkpoint_blocks`` and ``set_checkpointed``."""

    def __init__(self, model: nn.Module, device="cpu", dtype: torch.dtype = torch.bfloat16):
        self.model, self.device, self.dtype = model, torch.device(device), dtype
        self.model.to(device=self.device, dtype=dtype)

    def predict(self, x_t: Tensor, timestep: Tensor, conditioning: Any) -> Tensor:
        """Noisy latents, timesteps and the family's conditioning in, the network's prediction out."""
        raise NotImplementedError

    def mid_features(self, x_t: Tensor, timestep: Tensor, conditioning: Any) -> Tensor:
        """The features from inside the network that the self-perceptual loss compares."""
        raise NotImplementedError("the self-perceptual loss reads a UNet's middle block; this model has no such tap yet")

    def parameters(self):
        return self.model.parameters()

    def module(self) -> nn.Module:
        return self.model

    def state_dict(self):
        return self.model.state_dict()

    def train(self, mode: bool = True) -> Self:
        self.model.train(mode)
        return self

    def eval(self) -> Self:
        return self.train(False)

    def to(self, device=None, dtype: torch.dtype | None = None) -> Self:
        self.model.to(device=device, dtype=dtype)
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        return self

    def set_checkpointer(self, checkpointer: Callable | None, attention_fraction: float = 1.0) -> None:
        self.model.set_checkpointer(checkpointer, attention_fraction)

    def checkpoint_blocks(self) -> list[tuple[str, nn.Module]]:
        return self.model.checkpoint_blocks()

    def set_checkpointed(self, checkpointer: Callable | None, flags) -> None:
        self.model.set_checkpointed(checkpointer, flags)

    def attention_scopes(self) -> dict[str, Callable[[], AbstractContextManager]]:
        """Named ways to run attention inside a captured graph: name -> a function returning a context manager."""
        return dict(ATTENTION_MODES)

    def attention_status(self, mode: str, device) -> str:
        """Empty when ``mode`` runs as named on ``device``, otherwise why something else runs in its place."""
        return fused_attention_status(device) if mode == "triton" else ""

    def enable_fused_geglu(self, device) -> str:
        """Run the feed-forward activation as one fused kernel. Returns "" when on, otherwise why it stays off."""
        del device  # the default does not need it
        return "this model family has no fused GEGLU"

    def runtime_facts(self) -> dict:
        """Switches outside the weights that change the numbers a forward produces."""
        return {}
