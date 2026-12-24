"""The files the grid networks are saved in: the weights with what it takes to build the network around them again."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from torch import nn

from engine.savable import Savable
from storage.record import Record

from .grid import Grid
from .spec import GridSpec, NetSpec, VAESpec


@dataclass
class GridModel(Savable):
    """A grid network's weights, the step they are from, the training settings and, in ``extra``, what rebuilds it: ``grid`` (GridSpec) and the network's
    own spec under ``SPEC_KEY``."""

    SPEC_KEY: ClassVar[str]
    SPEC: ClassVar[type[Record]]

    state: dict
    step: int
    config: dict
    extra: dict

    def parts(self):
        return self.state, {"step": self.step, "config": self.config, "extra": self.extra}

    @classmethod
    def from_parts(cls, tensors, settings):
        return cls(tensors, settings["step"], settings["config"], settings["extra"])

    def label(self) -> str:
        return f"step{self.step}"

    @property
    def grid_spec(self) -> GridSpec:
        return GridSpec.from_dict(self.extra["grid"])

    @property
    def spec(self):
        return self.SPEC.from_dict(self.extra[self.SPEC_KEY])

    def build(self, grid: Grid, checkpointing: bool = False) -> nn.Module:
        """The network on ``grid`` (the saved one or another of the same geometry) with the weights loaded."""
        net = self.spec.build(grid, checkpointing)
        net.load_state_dict(self.state)
        return net

    def network(self, checkpointing: bool = False) -> tuple[Grid, nn.Module]:
        grid = self.grid_spec.build()
        return grid, self.build(grid, checkpointing)


class HexModel(GridModel):
    """A trained denoiser's averaged weights."""

    KIND = "hex_model"
    SPEC_KEY, SPEC = "net", NetSpec


class HexVAEModel(GridModel):
    """The weights of a ``GridVAE``; ``extra`` also has ``latent_scale`` once trained (1 / the latents' standard deviation on held-out pictures: multiply latents
    by it before a denoiser sees them)."""

    KIND = "hex_vae"
    SPEC_KEY, SPEC = "vae", VAESpec
