"""Values that travel between training nodes."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from typing import Any

from families.api.parts import AdapterMerge, AdapterWeights

from .optim.handle import ParamGroup
from .runtime.residents import DeviceResident, module_bytes


@dataclass
class TrainableDenoiser(DeviceResident):
    """A denoiser with adapters injected: what trains, what saves, what the trainer's forward runs."""

    family: Any
    part: Any  # the DenoiserPart it was loaded from
    denoiser: Any
    adapted: Any  # AdaptedPart
    device: str
    rank: int
    alpha: float
    kind: str
    selection: Any = None
    gate_window: Any = None
    info: dict = field(default_factory=dict)
    checkpointer: Any = None  # what recomputes activations in backward; None when checkpointing is off
    checkpoint_share: float = 1.0  # share of the transformer blocks that use it
    deterministic: bool = False  # no layer draws random numbers in the forward (dropout off), so a step can be captured

    def set_checkpoint_share(self, share: float) -> None:
        if self.checkpointer is None:
            raise ValueError("this denoiser was built without checkpointing")
        self.denoiser.set_checkpointer(self.checkpointer, share)
        self.checkpoint_share = share

    def checkpoint_blocks(self) -> list[tuple[str, Any]]:
        return self.denoiser.checkpoint_blocks()

    def set_checkpoint_flags(self, flags) -> None:
        if self.checkpointer is None:
            raise ValueError("this denoiser was built without checkpointing")
        self.denoiser.set_checkpointed(self.checkpointer, flags)
        self.checkpoint_share = sum(1 for f in flags if f) / max(len(flags), 1)

    @property
    def gate(self):
        return self.adapted.gate

    def param_groups(self) -> list[ParamGroup]:
        return [ParamGroup(g["params"], g["lr_mult"], g["name"]) for g in self.adapted.param_groups()]

    def adapter_weights(self, step: int, format: str = "auto", **notes: str) -> AdapterWeights:
        """The adapter as it is now, copied to the host, in the naming ``format`` (auto: the family's choice for this kind). ``notes``
        go into the header beside what identifies the run."""
        strength = (self.info or {}).get("strength")
        header = {"family": self.family.id, "kind": self.kind, "rank": self.rank, "alpha": self.alpha, "step": step,
                  "base": os.path.basename(self.part.source.path), "stages": self.part.history(),
                  **({"strength": json.dumps(strength, sort_keys=True)} if strength else {}), **notes}
        return self.family.writing_scheme(self.kind, format).weights(self.adapted, header)

    def stage_after(self, step: int) -> tuple[Any, AdapterWeights]:
        """The denoiser part this model started from with what was trained added as one more change, and the trained adapter alone."""
        weights = self.adapter_weights(step)
        merge = AdapterMerge(f"trained@step{step:06d}", 1.0, weights.header["scheme"], weights)
        return replace(self.part, merges=(*self.part.merges, merge)), weights

    def footprint_bytes(self) -> int:
        return module_bytes(self.denoiser.module())

    def offload(self) -> None:
        self.denoiser.to("cpu")

    def reload(self, device: str | None = None) -> None:
        self.denoiser.to(device or self.device)

    def release(self) -> None:
        self.denoiser = self.adapted = None


@dataclass(frozen=True)
class PromptEncoding:
    """A positive and a negative prompt, encoded: the size-independent text part of each, and the kit that joins it with an image size."""

    family: Any
    kit: Any
    positive: Any
    negative: Any
    prompt: str
    negative_prompt: str

    def condition(self, size: tuple[int, int], batch: int, negative: bool = False):
        """The conditioning of ``batch`` images of ``size`` (height, width) for one of the two prompts."""
        one = self.kit.assemble(self.negative if negative else self.positive, size)
        return self.kit.stack([one] * batch)


@dataclass(frozen=True)
class Latents:
    """Sampled latents, one per recipe, on the host."""

    tensor: Any  # (B, C, H/8, W/8) float32
    recipes: tuple[Any, ...]
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Images:
    """Decoded images, one per recipe, on the host."""

    pixels: Any  # (B, 3, H, W) uint8
    recipes: tuple[Any, ...]
    meta: dict = field(default_factory=dict)
