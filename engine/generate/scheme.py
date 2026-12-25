"""How a family's network is sampled: one loop, and the two parametrisations the families use.

``EpsScheme`` is a discrete-time noise-prediction model (SDXL): sigmas from a beta table, the network sees a scaled input and an
integer timestep. ``FlowScheme`` is a rectified-flow model (Anima): ``x_s = (1 - s) * x0 + s * noise``, the network is given ``s`` and
predicts the velocity ``noise - x0``, so the clean estimate is ``x - v * s``. A family names its scheme with ``generation``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar, override

import torch
from torch import Tensor

from diffusion.flow import shift_sigma
from diffusion.noise import seeded_noise
from .recipe import Recipe
from .sampling import SAMPLERS, EpsDenoiser, FlowDenoiser, GuidedDenoiser, Network, NoiseTable, Observed, Peek, SigmaSchedule, Trace, initial_noise

ShapeOf = Callable[[Recipe], tuple[int, ...]]  # the latent shape (1, C, h, w) of one recipe's image


class GenerationScheme(ABC):
    """One way from seeds to latents. A scheme says what its sigmas are, what the path starts from and how its network is asked."""

    samplers: ClassVar[tuple[str, ...]]
    schedulers: ClassVar[tuple[str, ...]]

    def check(self, recipe: Recipe, traced: bool = False) -> None:
        """Raise ``ValueError`` for a setting this model cannot sample with (``traced``: or cannot hand every state of the path to ``trace``), before anything is loaded."""
        for what, value, offered in (("sampler", recipe.sampler, self.samplers), ("scheduler", recipe.scheduler, self.schedulers)):
            if value not in offered:
                raise ValueError(f"this model offers the {what}s {', '.join(offered)}, not {value!r}")
        if traced and not SAMPLERS[recipe.sampler].markov:
            raise ValueError(f"the {recipe.sampler} sampler carries history, so its states are not a path of one map; trace with euler")

    @abstractmethod
    def sigmas(self, steps: int, scheduler: str = "normal") -> Tensor:
        """The noise levels a run walks through, down to 0 (``steps + 1`` values)."""

    @abstractmethod
    def start(self, seed: int, shape: tuple[int, ...], first_sigma: float) -> Tensor:
        """The noise the path of ``seed`` starts from."""

    @abstractmethod
    def denoiser(self, network: Network, cfg: float, recipe: Recipe) -> GuidedDenoiser: ...

    def sample(self, recipes: tuple[Recipe, ...], shape: ShapeOf, network: Network, device: str,
               peek: Peek | None = None, trace: Trace | None = None) -> Tensor:
        """Latents (one per recipe) on the host. The first recipe's steps, sampler, scheduler and guidance apply to all. ``peek(index,
        estimate)`` sees the estimate of the clean latents after every network evaluation of the sampler, ``trace(index, state, sigma)``
        every state of the path including the noise it starts from and the finished latents (both on the device, not to be kept)."""
        first = recipes[0]
        sigmas = self.sigmas(first.steps, first.scheduler)  # they stay on the host: 0-dim host tensors combine with device tensors
        noise = torch.cat([self.start(r.seed, shape(r), float(sigmas[0])) for r in recipes]).to(device)
        cfg = 1.0 if all(r.prompt == r.negative for r in recipes) else first.cfg  # equal prompts predict equal noise: the second pass would change nothing
        denoise = self.denoiser(network, cfg, first)
        return SAMPLERS[first.sampler]().run(Observed(denoise, peek) if peek else denoise, noise, sigmas, trace).cpu()


class EpsScheme(GenerationScheme):
    samplers = tuple(SAMPLERS)
    schedulers = tuple(SigmaSchedule.NAMES)

    def __init__(self, table: NoiseTable | None = None):
        self.table = table or NoiseTable()

    def sigmas(self, steps: int, scheduler: str = "normal") -> Tensor:
        return SigmaSchedule(scheduler, self.table).sigmas(steps)

    def start(self, seed, shape, first_sigma):
        return initial_noise(seed, shape, first_sigma, self.table)

    def denoiser(self, network, cfg, recipe):
        return EpsDenoiser(network, self.table, cfg, recipe.eps_scale)


class FlowScheme(GenerationScheme):
    """Euler over the shifted flow positions: the sampler ComfyUI runs Anima with.

    ``simple`` and ``normal`` are the same here: evenly spaced positions from 1 to 0, pushed toward noise by the shift. (ComfyUI reads
    ``simple`` off a 1000-entry table of the same curve, so the two agree to within a table step.)
    """

    samplers = ("euler",)
    schedulers = ("simple", "normal")

    def __init__(self, shift: float = 3.0):
        self.shift = shift

    def check(self, recipe: Recipe, traced: bool = False) -> None:
        super().check(recipe, traced)
        if recipe.eps_scale != 1.0:
            raise ValueError("epsilon scaling is for noise-prediction models; leave it at 1 for this one")

    @override
    def sigmas(self, steps: int, scheduler: str = "normal") -> Tensor:
        return shift_sigma(torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64), self.shift).float()

    @override
    def start(self, seed, shape, first_sigma):
        return seeded_noise(seed, shape)  # the path starts at pure noise (position 1)

    @override
    def denoiser(self, network, cfg, recipe):
        return FlowDenoiser(network, cfg)


def scheme_for(family) -> GenerationScheme:
    """The scheme a family declares (``generation``); the shift of a flow model is its objective's."""
    kind = family.generation
    if kind == "eps":
        return EpsScheme()
    if kind == "flow":
        return FlowScheme(shift=family.objective().shift)
    raise ValueError(f"family {family.id!r} declares an unknown generation scheme {kind!r}")
