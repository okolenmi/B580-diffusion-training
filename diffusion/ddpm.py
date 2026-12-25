"""Discrete-time, variance-preserving diffusion (what SDXL is).

Convention (k-diffusion / ComfyUI ModelSamplingDiscrete): the noisy sample is ``x_t = x0 + sigma * eps``
and the network sees ``x_t / sqrt(sigma^2 + 1)``. ``alpha`` is sqrt(alphas_cumprod) and
``sigma = sqrt((1 - alphas_cumprod) / alphas_cumprod)``.
"""

from __future__ import annotations

from typing import override
import math
import torch
from torch import Tensor

from .timesteps import MODES as TIMESTEP_MODES, sample_timesteps


class DiscreteSchedule:
    """Scaled-linear betas. Tables are built once on CPU and mirrored per device on first use."""

    def __init__(self, steps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012, precision: torch.dtype = torch.float32):
        self.steps = steps
        self._alpha_cpu, self._sigma_cpu = self._tables(steps, beta_start, beta_end, precision)
        self._mirrors: dict[str, tuple[Tensor, Tensor]] = {}

    @property
    def sigmas(self) -> Tensor:
        """Sigma at every timestep, on the CPU."""
        return self._sigma_cpu

    @staticmethod
    def _alphas_cumprod(steps: int, beta_start: float, beta_end: float, precision: torch.dtype) -> Tensor:
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, steps, dtype=precision) ** 2
        return torch.cumprod(1.0 - betas, dim=0)

    @classmethod
    def _tables(cls, steps: int, beta_start: float, beta_end: float, precision: torch.dtype) -> tuple[Tensor, Tensor]:
        acp = cls._alphas_cumprod(steps, beta_start, beta_end, precision)
        return acp.sqrt(), ((1 - acp) / acp).sqrt()

    def alpha_sigma(self, t) -> tuple[Tensor, Tensor]:
        """(alpha, sigma) at integer timestep(s) ``t`` (int or index tensor)."""
        if isinstance(t, Tensor) and t.device.type != "cpu":
            key = str(t.device)
            if key not in self._mirrors:
                self._mirrors[key] = (self._alpha_cpu.to(t.device), self._sigma_cpu.to(t.device))
            alpha, sigma = self._mirrors[key]
            return alpha[t], sigma[t]
        return self._alpha_cpu[t], self._sigma_cpu[t]


class ZeroTerminalSNRSchedule(DiscreteSchedule):
    """Rescaled so the last step is pure noise (Lin et al. 2023, section 3.1). Sigma is infinite at
    the last step by construction, so this pairs only with v-prediction."""

    @classmethod
    def _tables(cls, steps: int, beta_start: float, beta_end: float, precision: torch.dtype) -> tuple[Tensor, Tensor]:
        sqrt_acp = cls._alphas_cumprod(steps, beta_start, beta_end, precision).sqrt()
        last, first = sqrt_acp[-1].clone(), sqrt_acp[0].clone()
        sqrt_acp = (sqrt_acp - last) * (first / (first - last))
        acp = sqrt_acp ** 2
        return acp.sqrt(), ((1 - acp) / acp).sqrt()


class Parameterization:
    """What the raw network output means. ``target`` is what to regress; ``to_x0`` inverts it (``x_t`` before the input scaling)."""

    name = ""

    def target(self, x0: Tensor, noise: Tensor, sigma: Tensor) -> Tensor:
        raise NotImplementedError

    def to_x0(self, raw: Tensor, x_t: Tensor, sigma: Tensor) -> Tensor:
        raise NotImplementedError


class EpsParameterization(Parameterization):
    name = "eps"

    @override
    def target(self, x0, noise, sigma):
        return noise

    def to_x0(self, raw, x_t, sigma):
        return x_t - sigma * raw


class VPredParameterization(Parameterization):
    name = "v"

    def target(self, x0, noise, sigma):
        return (noise - sigma * x0) / torch.sqrt(sigma ** 2 + 1.0)

    def to_x0(self, raw, x_t, sigma):
        denom = sigma ** 2 + 1.0
        return x_t / denom - raw * sigma / torch.sqrt(denom)


PARAMETERIZATIONS = {"eps": EpsParameterization, "v": VPredParameterization}


def scale_input(x_t: Tensor, sigma, dtype: torch.dtype | None = None) -> Tensor:
    """The network's input: ``x_t / sqrt(sigma^2 + 1)``, with sigma broadcast over the batch."""
    if isinstance(sigma, Tensor) and sigma.ndim > 0:
        scale = (sigma.float() ** 2 + 1.0).sqrt()
        scale = scale.view(-1, *([1] * (x_t.ndim - 1)))
    else:
        scale = math.sqrt(float(sigma) ** 2 + 1.0)
    out = x_t / scale
    return out if dtype is None else out.to(dtype)


class DDPMObjective:
    """The training objective of a discrete-time model: a scaled-linear schedule with eps or v prediction;
    ``zero_terminal_snr`` rescales the schedule (v only). The network sees ``x_t / sqrt(sigma^2 + 1)``."""

    OPTIONS = ("parameterization", "zero_terminal_snr")
    parameterizations = tuple(PARAMETERIZATIONS)
    timestep_modes = TIMESTEP_MODES
    steps = 1000

    def __init__(self, parameterization: str = "eps", zero_terminal_snr: bool = False):
        if parameterization not in PARAMETERIZATIONS:
            raise ValueError(f"unknown parameterization {parameterization!r}; choose from {self.parameterizations}")
        if zero_terminal_snr and parameterization == "eps":
            raise ValueError("a zero-terminal-SNR schedule needs v-prediction: eps cannot recover x0 where sigma is infinite")
        self.schedule = ZeroTerminalSNRSchedule(self.steps) if zero_terminal_snr else DiscreteSchedule(self.steps)
        self.parameterization = PARAMETERIZATIONS[parameterization]()

    @property
    def prediction(self) -> str:
        return self.parameterization.name

    @property
    def t_range(self) -> tuple[int, int]:
        return 0, self.steps - 1

    def sample_t(self, n: int, mode: str, low: int, high: int, generator: torch.Generator | None = None) -> Tensor:
        return sample_timesteps(n, mode, low, high, generator)

    def noisy(self, x0: Tensor, noise: Tensor, t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(network input, regression target, sigma) for integer timesteps ``t``."""
        _, sigma = self.schedule.alpha_sigma(t)
        sigma = sigma.to(x0.dtype).view(-1, *([1] * (x0.ndim - 1)))
        return scale_input(x0 + sigma * noise, sigma.flatten()), self.parameterization.target(x0, noise, sigma), sigma

    def to_x0(self, prediction: Tensor, x_in: Tensor, sigma: Tensor) -> Tensor:
        """The clean latent that ``prediction`` means for the network input ``x_in``; ``sigma`` as ``noisy`` returned it."""
        return self.parameterization.to_x0(prediction, x_in * (sigma ** 2 + 1.0).sqrt(), sigma)
