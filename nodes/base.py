"""What the engine-facing nodes share: the device and dtypes the graph's settings ask for, the family behind a part, and its VAE and encoders."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from engine.generate.decoding import LatentDecoder
from families.api.parts import ModelPart, VAEPart
from hardware.accelerator import Accelerator, part_dtype, resolve_device
from graph import ExecutionContext, Node
from .family_lookup import family_of
from .shelf import shelf_of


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

    @property
    def residency(self) -> Any:
        """What accounts for the models held on the device; None in a run without a runtime."""
        return getattr(self.context.runtime, "residency", None)

    def load_vae(self, part: VAEPart, device: str | None = None) -> Any:
        """The codec of a ``vae`` part on ``device`` (the graph's without one), in the precision the part or the graph asks for."""
        return self.family(part.family_id).load_vae(part, device=device or self.device, dtype=self.dtype(part.dtype, "precision.vae", torch.float32))

    def drop_vae(self, codec: Any, device: str | None = None) -> None:
        codec.release()
        Accelerator(device or self.device).release()

    @contextmanager
    def vae(self, part: VAEPart, device: str | None = None) -> Iterator[Any]:
        """The codec, held for the block and then gone from the device."""
        with self.context.task("Loading the VAE"):
            codec = self.load_vae(part, device)
        try:
            yield codec
        finally:
            self.drop_vae(codec, device)

    @contextmanager
    def vae_decoder(self, part: VAEPart) -> Iterator[LatentDecoder]:
        """A decoder of latents for the block, which asks the kept denoisers for room when a picture does not fit."""
        with self.vae(part) as codec:
            yield LatentDecoder(codec.decode, shelf_of(self.context, self.device).yield_room)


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

    def encoder_parts(self, parts: Iterable[ModelPart]) -> tuple[str, dict[str, ModelPart], dict[str, torch.dtype]]:
        """The family, the parts and the dtypes, each by role, of the text encoders wired to this node."""
        by_role = {p.role: p for p in parts}
        families = {p.family_id for p in by_role.values()}
        if len(families) != 1:
            raise self.error(f"the encoders come from different families ({sorted(families)})")
        dtypes = {role: self.machine.dtype(p.dtype, "precision.encoders", torch.float16) for role, p in by_role.items()}
        return families.pop(), by_role, dtypes
