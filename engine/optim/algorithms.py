"""Update rules. Each works on a *stack* of same-shaped parameters at once: ``grad`` and every state tensor
carry a leading member axis, and a single parameter is a stack of one. The rule updates the state in place
and returns the amount to subtract from the parameters, plus a multiplicative weight decay (or None).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import Tensor


def _members(vector: Tensor | float, ndim: int) -> Tensor | float:
    """A per-member value shaped to broadcast against a stacked tensor of ``ndim`` dimensions."""
    return vector.view(-1, *([1] * (ndim - 1))) if isinstance(vector, Tensor) else vector


def _rms(stack: Tensor) -> Tensor:
    flat = stack.reshape(stack.shape[0], -1)
    return flat.norm(dim=1) / (flat.shape[1] ** 0.5 + 1e-8)


def _rows_cols(shape: Sequence[int]) -> tuple[int, int]:
    return shape[0], math.prod(shape[1:])


class Algorithm(ABC):
    name = ""

    @abstractmethod
    def state_shapes(self, shape: tuple[int, ...]) -> dict[str, tuple[int, ...]]:
        """State tensors for one parameter of ``shape`` (without the member axis)."""

    @abstractmethod
    def update(self, grad: Tensor, state: dict[str, Tensor], lr: float, params: Sequence[Tensor], step: int) -> tuple[Tensor, Tensor | float | None]:
        """(delta, decay): the parameters become ``param * decay - delta``. ``step`` is this stack's 1-based update count,
        so a parameter that first receives a gradient late is corrected by its own count, as the rule's maths asks."""

    def decay_state(self, state: dict[str, Tensor], factor: float) -> None:
        for tensor in state.values():
            tensor.zero_() if factor <= 0 else tensor.mul_(factor)

    def reset_state(self, state: dict[str, Tensor]) -> None:
        for tensor in state.values():
            tensor.zero_()


class AdamW(Algorithm):
    name = "adamw"

    def __init__(self, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 1e-2):
        self.beta1, self.beta2 = betas
        self.eps, self.weight_decay = eps, weight_decay

    def state_shapes(self, shape):
        return {"m": shape, "v": shape}

    def update(self, grad, state, lr, params, step):
        m, v = state["m"], state["v"]
        m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        correction = math.sqrt(1.0 - self.beta2 ** step) / (1.0 - self.beta1 ** step)
        delta = (m / v.sqrt().add(self.eps)).mul_(lr * correction)
        return delta, (1.0 - lr * self.weight_decay) if self.weight_decay else None


class Adafactor(Algorithm):
    """Factored second moment for matrices; ``beta1`` adds a full first moment; ``scale_parameter`` scales the
    step by each parameter's own RMS (per member, so a stack behaves like its members one by one)."""

    name = "adafactor"

    def __init__(self, eps=(1e-8, 1e-3), clip_threshold: float = 1.0, beta1: float | None = None,
                 scale_parameter: bool = False, weight_decay: float = 0.0, tiny_parameter_threshold: int | None = None):
        self.eps1, self.eps2 = eps
        self.clip_threshold, self.beta1 = clip_threshold, beta1
        self.scale_parameter, self.weight_decay = scale_parameter, weight_decay
        self.tiny_parameter_threshold = tiny_parameter_threshold

    def factored(self, shape: Sequence[int]) -> bool:
        if len(shape) < 2:
            return False
        return self.tiny_parameter_threshold is None or math.prod(shape) >= self.tiny_parameter_threshold

    def state_shapes(self, shape):
        if self.factored(shape):
            rows, cols = _rows_cols(shape)
            state = {"vr": (rows,), "vc": (cols,)}
        else:
            state = {"vs": tuple(shape)}
        if self.beta1 is not None:
            state["exp_avg"] = tuple(shape)
        return state

    def update(self, grad, state, lr, params, step):
        if step < 1:
            raise ValueError("Adafactor needs a positive update count")
        rho, k, shape = max(1e-4, 1.0 - step ** -0.8), grad.shape[0], grad.shape[1:]
        g = grad * _members(torch.clamp(self.clip_threshold / _rms(grad), max=1.0), grad.dim())
        if self.scale_parameter:
            p_rms = torch.stack([_rms(p.detach().float().unsqueeze(0))[0] for p in params])
            alpha = torch.clamp(p_rms.pow(2), min=max(self.eps1, self.eps2 ** 2)) * lr
        else:
            alpha = max(self.eps1, 1.0) * lr
        if self.factored(shape):
            rows, cols = _rows_cols(shape)
            gm = g.reshape(k, rows, cols)
            g2 = gm.pow(2)
            state["vr"].mul_(rho).add_(g2.mean(dim=2).add(self.eps1), alpha=1.0 - rho)
            state["vc"].mul_(rho).add_(g2.mean(dim=1).add(self.eps1), alpha=1.0 - rho)
            mean_root = state["vr"].mean(dim=1).add(self.eps1).sqrt()
            normalized = (gm / state["vr"].sqrt().add(self.eps1).unsqueeze(2) / state["vc"].sqrt().add(self.eps1).unsqueeze(1)
                          * mean_root.view(k, 1, 1)).reshape(grad.shape)
        else:
            state["vs"].mul_(rho).add_(g.pow(2).add(self.eps1), alpha=1.0 - rho)
            normalized = g / state["vs"].sqrt().add(self.eps1)
        if self.beta1 is not None:
            state["exp_avg"].mul_(self.beta1).add_(normalized, alpha=1.0 - self.beta1)
            normalized = state["exp_avg"].clone()
        delta = normalized * _members(alpha, grad.dim())
        decay = None
        if self.weight_decay:
            decay = 1.0 - self.weight_decay * alpha
        return delta, decay


class CAME(Algorithm):
    """Confidence-guided Adafactor: the first moment is normalized by a factored estimate of its own error."""

    name = "came"

    def __init__(self, eps=(1e-30, 1e-16), clip_threshold: float = 1.0, betas=(0.9, 0.999, 0.9999),
                 weight_decay: float = 0.0):
        self.eps1, self.eps2 = eps
        self.clip_threshold = clip_threshold
        self.beta1, self.beta2, self.beta3 = betas
        self.weight_decay = weight_decay

    def state_shapes(self, shape):
        if len(shape) >= 2:
            rows, cols = _rows_cols(shape)
            return {"r": (rows,), "c": (cols,), "ea": tuple(shape), "rr": (rows,), "rc": (cols,)}
        return {"s": tuple(shape), "ea": tuple(shape)}

    def _clip(self, normalized: Tensor) -> Tensor:
        return normalized / _members(torch.clamp(_rms(normalized) / self.clip_threshold, min=1.0), normalized.dim())

    def update(self, grad, state, lr, params, _step):
        k, shape = grad.shape[0], grad.shape[1:]
        decay = (1.0 - self.weight_decay * lr) if self.weight_decay else None
        if len(shape) < 2:
            state["s"].mul_(self.beta2).add_(grad.pow(2).add(self.eps1), alpha=1.0 - self.beta2)
            normalized = self._clip(grad / state["s"].sqrt().add(self.eps1))
            state["ea"].mul_(self.beta1).add_(normalized, alpha=1.0 - self.beta1)
            return state["ea"].clone() * lr, decay
        rows, cols = _rows_cols(shape)
        g = grad.reshape(k, rows, cols)
        g2 = g.pow(2).add(self.eps1)
        state["r"].mul_(self.beta2).add_(g2.mean(dim=2), alpha=1.0 - self.beta2)
        state["c"].mul_(self.beta2).add_(g2.mean(dim=1), alpha=1.0 - self.beta2)
        normalized = (g / state["r"].sqrt().add(self.eps1).unsqueeze(2) / state["c"].sqrt().add(self.eps1).unsqueeze(1)
                      * state["r"].mean(dim=1).add(self.eps1).sqrt().view(k, 1, 1))
        normalized = self._clip(normalized)
        ea = state["ea"].view(k, rows, cols)
        ea.mul_(self.beta1).add_(normalized, alpha=1.0 - self.beta1)
        residual = (normalized - ea).pow(2).add(self.eps2)
        state["rr"].mul_(self.beta3).add_(residual.mean(dim=2), alpha=1.0 - self.beta3)
        state["rc"].mul_(self.beta3).add_(residual.mean(dim=1), alpha=1.0 - self.beta3)
        update = (ea / state["rr"].sqrt().add(self.eps1).unsqueeze(2) / state["rc"].sqrt().add(self.eps1).unsqueeze(1)
                  * state["rr"].mean(dim=1).add(self.eps1).sqrt().view(k, 1, 1))
        return (update * lr).reshape(grad.shape), decay


class Muon(Algorithm):
    """Momentum, then every matrix update is replaced by the nearest matrix with all singular values equal (a few Newton-Schulz
    iterations), so each direction of the update moves by the same amount whatever the gradient's spectrum. Convolution kernels
    are matrices of (out, in * kernel); parameters that are not matrices (vectors, scalars) get AdamW's update.

    ``lr_scale`` decides how the orthogonal step is sized: ``match_adamw`` multiplies it by ``0.2 * sqrt(max(rows, cols))`` so its
    RMS equals AdamW's typical one and AdamW's learning rate and weight decay carry over; ``spectral`` by ``sqrt(max(1, rows / cols))``
    (the rate then lives near 0.02); ``none`` leaves unit singular values.
    """

    name = "muon"
    COEFFICIENTS = (3.4445, -4.7750, 2.0315)  # a quintic whose iterates push every singular value towards 1 (they end in about 0.7..1.2)
    SCALES = ("match_adamw", "spectral", "none")

    def __init__(self, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5, weight_decay: float = 1e-2,
                 lr_scale: str = "match_adamw", ns_dtype: str = "float32", betas=(0.9, 0.999), eps: float = 1e-8):
        if lr_scale not in self.SCALES:
            raise ValueError(f"lr_scale must be one of {self.SCALES}, not {lr_scale!r}")
        if ns_steps < 1:
            raise ValueError("Muon needs at least one orthogonalisation step")
        self.momentum, self.nesterov, self.ns_steps = momentum, nesterov, ns_steps
        self.weight_decay, self.lr_scale, self.ns_dtype = weight_decay, lr_scale, getattr(torch, ns_dtype)
        self._adam = AdamW(betas, eps, weight_decay)

    def state_shapes(self, shape):
        return {"m": tuple(shape)} if len(shape) >= 2 else self._adam.state_shapes(shape)

    def orthogonalize(self, stack: Tensor) -> Tensor:
        """Each member of a (k, rows, cols) stack with its singular values pushed to about 1. A zero member stays zero."""
        a, b, c = self.COEFFICIENTS
        tall = stack.shape[1] > stack.shape[2]
        x = (stack.transpose(1, 2) if tall else stack).to(self.ns_dtype)  # the small Gram matrix side first: rank-sized for a LoRA factor
        x = x / (x.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
        for _ in range(self.ns_steps):
            gram = x @ x.transpose(1, 2)
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        return (x.transpose(1, 2) if tall else x).float()

    def _scale(self, rows: int, cols: int) -> float:
        if self.lr_scale == "match_adamw":
            return 0.2 * math.sqrt(max(rows, cols))
        return math.sqrt(max(1.0, rows / cols)) if self.lr_scale == "spectral" else 1.0

    def update(self, grad, state, lr, params, step):
        if grad.dim() < 3:
            return self._adam.update(grad, state, lr, params, step)
        k, rows, cols = grad.shape[0], grad.shape[1], math.prod(grad.shape[2:])
        g = grad.reshape(k, rows, cols)
        buf = state["m"].view(k, rows, cols)
        buf.lerp_(g, 1.0 - self.momentum)
        direction = g.lerp(buf, self.momentum) if self.nesterov else buf
        delta = self.orthogonalize(direction).mul_(lr * self._scale(rows, cols)).reshape(grad.shape)
        return delta, (1.0 - lr * self.weight_decay) if self.weight_decay else None


ALGORITHMS: dict[str, type[Algorithm]] = {"adamw": AdamW, "adafactor": Adafactor, "came": CAME, "muon": Muon}
