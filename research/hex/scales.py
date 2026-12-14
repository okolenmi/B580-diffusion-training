"""How much of each optimizer update a weight takes, for a run that must treat parts of a network differently (old weights next to new ones)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class UpdateScales:
    """``masks[name]`` has the shape of the parameter ``name`` and holds, per weight, the share of every update that it takes: 1 = the optimizer's own step, 0 = frozen, 0.5 = half
    a step. A parameter without an entry is trained normally. The weights themselves stay in the model; this is the rule a trainer applies after each optimizer step."""

    def __init__(self, masks: dict[str, Tensor]):
        for name, mask in masks.items():
            if float(mask.min()) < 0.0 or float(mask.max()) > 1.0:
                raise ValueError(f"the update scale of {name} must lie between 0 and 1")
        self.masks = masks

    def bind(self, model: nn.Module, device: torch.device) -> list[tuple[nn.Parameter, Tensor]]:
        """The ``(parameter, mask)`` pairs of ``model``, the masks on ``device``; a name or shape the model does not have is an error (the rules were made for another network)."""
        params = dict(model.named_parameters())
        pairs = []
        for name, mask in self.masks.items():
            if name not in params:
                raise ValueError(f"the update scales name a weight the network does not have: {name}")
            if params[name].shape != mask.shape:
                raise ValueError(f"the update scale of {name} has shape {tuple(mask.shape)}, the weight {tuple(params[name].shape)}: the rules belong to another network")
            pairs.append((params[name], mask.to(device)))
        return pairs

    @property
    def frozen_share(self) -> float:
        """Share of the weights named here that take no update at all (for the status line)."""
        total = sum(m.numel() for m in self.masks.values())
        return sum(int((m == 0).sum()) for m in self.masks.values()) / total if total else 0.0
