"""The run's shelf of kept denoisers, shared by the generation nodes (and, in a process that outlives its run, by the runs after it)."""

from __future__ import annotations

from typing import Any

import torch

from engine.adapter_merge import apply_merges
from hardware.accelerator import resolve_dtype
from engine.generate.shelf import DenoiserShelf


def shelf_of(context: Any, device: str) -> DenoiserShelf:
    """The shelf of this run, made on first use; a run without a runtime gets one that keeps nothing."""
    runtime = context.runtime
    residency = getattr(runtime, "residency", None)
    if runtime is None or residency is None:
        return DenoiserShelf(None, device)
    if runtime.denoisers is None:
        runtime.denoisers = runtime.warm.denoisers(residency, device) if getattr(runtime, "warm", None) is not None else DenoiserShelf(residency, device)
    return runtime.denoisers


def borrow_denoiser(node: Any, part: Any) -> tuple[DenoiserShelf, tuple, Any]:
    """``(shelf, key, denoiser)`` of a Load Model part with its adapter merges applied; the caller gives it back with ``shelf.done(key, denoiser)``."""
    family, device = node.family(part.family_id), node.device
    precision = node.machine.precision(part.dtype, "precision.denoiser")
    shelf = shelf_of(node.context, device)
    key = (part.family_id, part.source.path, part.source.prefix, precision, part.merges)

    def load() -> Any:
        with node.context.task("Loading the denoiser"):
            return family.load_denoiser(part, device="cpu", dtype=resolve_dtype(precision, torch.bfloat16))

    def prepare(loaded: Any) -> None:
        apply_merges(family, loaded, part.merges, lambda: node.context.env.service("models"), node.context.task)
        loaded.eval()

    return shelf, key, shelf.acquire(key, load, prepare)
