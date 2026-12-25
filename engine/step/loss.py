"""The training loss: masked per-sample MSE, weighted per sample by a function of the noise level."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import torch
from torch import Tensor

T_THIRDS = ("loss_t_low", "loss_t_mid", "loss_t_high")


def per_sample_mse(pred: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    """Mean squared error per sample; with a validity mask, only valid positions count."""
    squared = (pred.float() - target.float()).pow(2)
    if mask is None:
        return squared.flatten(1).mean(dim=1)
    m = mask.to(squared.dtype).expand_as(squared)
    return (squared * m).flatten(1).sum(dim=1) / m.flatten(1).sum(dim=1).clamp(min=1.0)


def thirds_of_range(per_sample: Tensor, t_frac: Tensor) -> dict[str, float]:
    """Mean loss over the low, middle and high third of the timestep range (a third with no samples is omitted)."""
    losses, fracs = per_sample.detach().flatten().float().cpu(), t_frac.detach().flatten().float().cpu()
    out = {}
    for i, name in enumerate(T_THIRDS):
        pick = (fracs >= i / 3) & ((fracs < (i + 1) / 3) | (i == 2))
        if bool(pick.any()):
            out[name] = float(losses[pick].mean())
    return out


def extra_weights(inputs, balance=None) -> Tensor | None:
    """The per-sample multipliers on top of the weighting: the time balance's and the noise windows' faded edges.
    None when neither exists; once one does, a tensor on every step, so a captured step keeps its shape."""
    if balance is None and inputs.weight is None:
        return None
    out = torch.ones(inputs.x_t.shape[0], device=inputs.x_t.device)
    if balance is not None and (shares := balance.weights_for(inputs.t_frac)) is not None:
        out = out * shares.to(out.device)
    return out if inputs.weight is None else out * inputs.weight.to(out.device)


class LossWeighting(ABC):
    def for_prediction(self, prediction: str) -> LossWeighting:
        """The weighting for a network that predicts ``prediction`` (an objective's name for it); ``ValueError`` when it has none."""
        del prediction  # the default does not need it
        return self

    @abstractmethod
    def weight(self, sigma: Tensor) -> Tensor:
        """One weight per sample from its noise level."""

    def apply(self, per_sample: Tensor, sigma: Tensor, extra: Tensor | None = None) -> Tensor:
        """Mean of the weighted losses; ``extra`` is one more per-sample multiplier (the time balance's)."""
        weighted = per_sample * self.weight(sigma.float().flatten().to(per_sample.device))
        return (weighted if extra is None else weighted * extra.to(weighted.device)).mean()


class Uniform(LossWeighting):
    def weight(self, sigma):
        return torch.ones_like(sigma)


class SnrWeighting(LossWeighting):
    """A weighting by signal-to-noise ratio, which is ``1 / sigma**2`` for the k-diffusion sigma of the eps and v objectives.
    A flow objective's sigma is its position between picture and noise, so these formulas do not mean anything there."""

    PREDICTIONS = ("eps", "v")
    prediction = "eps"

    def for_prediction(self, prediction: str) -> LossWeighting:
        if prediction not in self.PREDICTIONS:
            raise ValueError(f"{type(self).__name__} weighting is defined for networks that predict eps or v, not {prediction}; use uniform")
        bound = copy.copy(self)
        bound.prediction = prediction
        return bound

    @staticmethod
    def snr(sigma: Tensor) -> Tensor:
        return 1.0 / (sigma ** 2 + 1e-8)


class MinSNR(SnrWeighting):
    """``min(snr, gamma) / snr`` for eps prediction, ``min(snr, gamma) / (snr + 1)`` for v prediction."""

    def __init__(self, gamma: float = 5.0):
        self.gamma = gamma

    def weight(self, sigma):
        snr = self.snr(sigma)
        clipped = torch.clamp(snr, max=self.gamma)
        return clipped / (snr + 1.0) if self.prediction == "v" else clipped / snr


class P2(SnrWeighting):
    def __init__(self, k: float = 1.0, gamma: float = 1.0):
        self.k, self.gamma = k, gamma

    def weight(self, sigma):
        return 1.0 / (self.k + self.snr(sigma)) ** self.gamma


WEIGHTINGS: dict[str, type[LossWeighting]] = {"uniform": Uniform, "min_snr": MinSNR, "p2": P2}
