"""What the engine-facing nodes share: the device and dtypes the graph's settings ask for, and the family behind a part."""

from __future__ import annotations

from typing import Any

import torch

from hardware.accelerator import part_dtype, resolve_device
from graph import ExecutionContext, Node
from .family_lookup import family_of


class Machine:
    """The graph settings that decide where and in what precision a node works."""

    def __init__(self, context: ExecutionContext) -> None:
        self.context = context

    @property
    def device(self) -> str:
        return resolve_device(self.context.settings.get("device.default"))

    def precision(self, own: str, key: str) -> str:
        """What a Load Model part asked for wins over the graph setting ``key``; either may be ``auto``."""
        return own if own != "auto" else self.context.settings.get(key)

    def dtype(self, own: str, key: str, default: torch.dtype) -> torch.dtype:
        return part_dtype(own, self.context.settings.get(key), default)

    def family(self, family_id: str) -> Any:
        return family_of(self.context, family_id)


class EngineNode(Node, base=True):
    """A node that loads or runs model parts: it reads the device, dtypes and family through ``self.machine`` and ``self.family(...)``."""

    @property
    def machine(self) -> Machine:
        return Machine(self.context)

    @property
    def device(self) -> str:
        return self.machine.device

    def family(self, family_id: str) -> Any:
        return self.machine.family(family_id)
