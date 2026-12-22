"""Bake a saved LoRA into the weights of a network, so training starts from the merged model."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .schemes import ALPHA, KeyScheme


@dataclass(frozen=True)
class MergeReport:
    merged: int
    unused: tuple[str, ...]  # file keys no layer of the network claimed


def merge_adapter(module: nn.Module, scheme: KeyScheme, state: Mapping[str, Tensor], strength: float = 1.0) -> MergeReport:
    """``W += strength * alpha / rank * (up @ down)`` for every Linear or Conv2d whose path ``scheme`` finds in ``state``
    (the file's own alpha; rank when it has none). The sum is made in float32 and rounded once to the weight's dtype.
    A DoRA layer is refused: its magnitude rescales the weight, which this sum does not do."""
    found = scheme.layers(state)
    used: set[str] = set()
    merged = 0
    with torch.no_grad():
        for path, layer in module.named_modules():
            if not isinstance(layer, (nn.Linear, nn.Conv2d)):
                continue
            base = scheme.base(path)
            tensors = found.get(base, {})
            down, up = tensors.get("lora_A"), tensors.get("lora_B")
            if down is None or up is None:
                continue
            if "magnitude" in tensors:
                raise ValueError(f"{path} holds DoRA weights, which cannot be merged into a network")
            rank = down.shape[0]
            alpha = tensors.get(ALPHA)
            scaling = strength * (float(alpha.reshape(-1)[0]) if alpha is not None else float(rank)) / rank
            weight = layer.weight
            delta = (up.reshape(up.shape[0], rank).float() @ down.reshape(rank, -1).float()).to(weight.device).view_as(weight)
            weight.copy_((weight.float() + delta * scaling).to(weight.dtype))
            used.update(base + scheme.suffixes[factor] for factor in tensors)
            merged += 1
    return MergeReport(merged, tuple(sorted(set(state) - used)))
