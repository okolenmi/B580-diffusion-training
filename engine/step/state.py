"""What flows through the phases of one micro-step."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import torch
from torch import Tensor

from .loss import thirds_of_range


@dataclass
class Inputs:
    x_t: Tensor
    t: Tensor
    sigma: Tensor
    target: Tensor
    t_frac: Tensor
    mask: Tensor | None = None
    weight: Tensor | None = None  # per-sample loss multiplier the Noiser attaches (the faded edge of a noise window)
    extra: Tensor | None = None  # every per-sample multiplier on top of the weighting: ``weight`` times the time balance's

    ON_DEVICE: ClassVar[tuple[str, ...]] = ("x_t", "t", "sigma", "target", "mask", "extra")  # what forward, loss and backward read

    def buffers(self) -> Inputs:
        """The same inputs in fresh, unset device tensors: what a captured graph reads."""
        return replace(self, **{name: torch.empty_like(value) for name in self.ON_DEVICE if (value := getattr(self, name)) is not None})

    def copy_from(self, other: Inputs) -> None:
        for name in self.ON_DEVICE:
            if (held := getattr(self, name)) is not None:
                held.copy_(getattr(other, name))


@dataclass
class StepState:
    step: int
    micro: int
    device: Any
    batch: dict | None = None
    inputs: Inputs | None = None
    conditioning: Any = None
    prediction: Tensor | None = None
    loss: Tensor | None = None
    reported: Tensor | None = None  # the loss without the time balance's weights: what the logs show, so arms with and without them compare
    penalty: Tensor | None = None  # added to the loss in backward only; the reported loss stays the plain one
    per_sample: Tensor | None = None
    timing_ms: dict[str, float] = field(default_factory=dict)
    phase: str = ""  # the phase running (or that failed)
    scale: float = 1.0  # share of the optimizer step's gradient this pass carries (a chunk of a split batch)


def add_timing(into: dict[str, float], more: Mapping[str, float]) -> None:
    for label, ms in more.items():
        into[label] = into.get(label, 0.0) + ms


@dataclass
class PassSum:
    """What the passes over one batch add up to; a batch takes several when it is split into chunks or timestep regions."""

    loss: Any = 0.0  # each pass's plain loss times its share of the step
    per_sample: list[Tensor] = field(default_factory=list)
    fractions: list[Tensor] = field(default_factory=list)  # each sample's place in the timestep range
    timing_ms: dict[str, float] = field(default_factory=dict)
    tokens: int = 0  # the longest conditioning among the passes

    def add(self, state: StepState) -> None:
        self.tokens = max(self.tokens, getattr(state.conditioning, "tokens", 0))
        self.loss = self.loss + (state.loss if state.reported is None else state.reported).detach() * state.scale
        self.per_sample.append(state.per_sample.detach())
        self.fractions.append(state.inputs.t_frac.detach().flatten().float().cpu())
        add_timing(self.timing_ms, state.timing_ms)

    def merge(self, other: PassSum, share: float = 1.0) -> None:
        """Fold in another sum, its loss counted ``share`` times."""
        self.loss = self.loss + other.loss * share
        self.per_sample += other.per_sample
        self.fractions += other.fractions
        self.tokens = max(self.tokens, other.tokens)
        add_timing(self.timing_ms, other.timing_ms)

    def losses(self) -> Tensor:
        return torch.cat([p.flatten() for p in self.per_sample])

    def places(self) -> Tensor:
        return torch.cat(self.fractions)

    def thirds(self) -> dict[str, float]:
        return thirds_of_range(self.losses(), self.places())


def split_regions(batch: dict) -> list[dict]:
    """The batch as one chunk per timestep region it holds (its samples lie region after region); whole when it holds none."""
    region = batch.get("region")
    sizes = [int(n) for n in torch.bincount(region).tolist() if n] if region is not None else [batch["x_t"].shape[0]]
    return split_batch(batch, sizes)


def split_batch(batch: dict, sizes: list[int]) -> list[dict]:
    """The batch as consecutive chunks of ``sizes`` samples; whatever is not per-sample is shared by every chunk."""
    count = sum(sizes)
    if len(sizes) == 1:
        return [batch]
    chunks: list[dict] = [dict(batch) for _ in sizes]
    start = 0
    for chunk, size in zip(chunks, sizes, strict=True):
        for key, value in batch.items():
            if isinstance(value, Tensor) and value.ndim >= 1 and value.shape[0] == count or isinstance(value, list) and len(value) == count:
                chunk[key] = value[start:start + size]
        start += size
    return chunks
