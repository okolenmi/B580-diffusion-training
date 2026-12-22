"""Where the arithmetic of a weight format runs: the ``xpu-kernels`` package's fused kernels, or a plain torch reference that runs anywhere."""

from __future__ import annotations

import torch

BACKENDS = ("auto", "xpu_kernels", "torch")


class KernelBackend:
    """One implementation of a format's arithmetic."""

    name = "?"

    def problem(self) -> str | None:
        """Why this backend cannot run in this process, or None."""
        return None


def choose_backend[B: KernelBackend](format_label: str, choice: str, device: torch.device | str, *, reference: type[B], kernels: type[B]) -> B:
    """``auto`` takes the kernels on an XPU when they load and the torch reference otherwise; naming a backend that cannot run raises."""
    if choice not in BACKENDS:
        raise ValueError(f"unknown {format_label} backend {choice!r}; choose from {BACKENDS}")
    if choice == "torch" or (choice == "auto" and torch.device(device).type != "xpu"):
        return reference()
    backend = kernels()
    problem = backend.problem()
    if problem is None:
        return backend
    if choice == "xpu_kernels":
        raise RuntimeError(f"{format_label} backend xpu_kernels: {problem}")
    return reference()
