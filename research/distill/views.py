"""The hex pass: every state of the teacher's paths read through a Hex VAE as six latents.

A state is decoded to a picture by the teacher's own VAE (``decode``: scaled latents -> uint8 pictures), turned into six hex latents by ``SixViews`` and
stored. The pass is separate from the teacher pass so that a better Hex VAE later means running only this again over the same trajectories.
``scaling`` says what is decoded: ``"state"`` the state as it is, ``"network"`` the state divided by ``sqrt(sigma^2 + 1)`` (what the teacher's network
is given, unit-sized at every noise level, where the raw state of a noisy step is far outside what a picture decoder ever saw).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from research.hex.sixview import SixViews

from .shards import ShardStore

KIND = "hex-views"
SCALINGS = ("network", "state")
Show = Callable[[Tensor, Tensor], None]  # (pictures of one path, their six-view reconstructions), uint8 (S+1, 3, H, W)


def fingerprint(source: ShardStore, views: SixViews, scaling: str, model: str) -> dict[str, Any]:
    """The trajectories (their own fingerprint), the Hex VAE (its weights' digest, the picture size) and how states were decoded."""
    return {"trajectories": source.fingerprint, "vae": model, "size": list(views.size), "scaling": scaling}


def weights_digest(state: dict[str, Tensor]) -> str:
    """A short identity of a model's weights, which differs as soon as the VAE has trained on."""
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode() + str(tuple(state[name].shape)).encode())
        digest.update(state[name].detach().cpu().float().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


class HexViewPass:
    """Turns the shards of ``source`` that ``store`` lacks into ``(trajectories, steps + 1, 6, C, 2, r, j)`` bfloat16 latents. ``group`` states are decoded and encoded at once."""

    def __init__(self, source: ShardStore, store: ShardStore, views: SixViews, decode: Callable[[Tensor], Tensor], scaling: str = "network", group: int = 7,
                 progress: Callable[[int, int], None] | None = None, show: Show | None = None):
        if scaling not in SCALINGS:
            raise ValueError(f"scaling is one of {SCALINGS}, not {scaling!r}")
        self.source, self.store, self.views, self.decode = source, store, views, decode
        self.scaling, self.group, self.progress, self.show = scaling, max(1, group), progress, show

    def pending(self) -> list[int]:
        done = self.store.done()
        return [i for i in sorted(self.source.done()) if i not in done]

    def run(self) -> int:
        todo = self.pending()
        for n, index in enumerate(todo):
            self._shard(index, shown=self.show is not None and n == 0)
            if self.progress:
                self.progress(n + 1, len(todo))
        return len(todo)

    def _shard(self, index: int, shown: bool) -> None:
        tensors, record = self.source.read(index)
        states, sigmas = tensors["states"], record["sigmas"]
        scale = torch.tensor([1.0 / math.sqrt(s * s + 1.0) if self.scaling == "network" else 1.0 for s in sigmas]).view(-1, 1, 1, 1)
        out = []
        for t, path in enumerate(states):
            latents, pictures = self._path((path.float() * scale), keep=shown and t == 0)
            out.append(latents)
            if pictures is not None and self.show is not None:
                self.show(pictures, self._rebuilt(latents))
        self.store.write(index, {"views": torch.stack(out)}, {**record, "scaling": self.scaling})

    def _path(self, states: Tensor, keep: bool) -> tuple[Tensor, Tensor | None]:
        parts, pictures = [], []
        for chunk in states.split(self.group):
            shots = torch.cat([self.decode(one[None]) for one in chunk]).float() / 127.5 - 1.0
            parts.append(self.views.encode(shots).to(torch.bfloat16).cpu())
            if keep:
                pictures.append(((shots + 1.0) * 127.5).round().to(torch.uint8).cpu())
        return torch.cat(parts), (torch.cat(pictures) if keep else None)

    def _rebuilt(self, latents: Tensor) -> Tensor:
        parts = [self.views.decode(chunk.float()).clamp(-1, 1) for chunk in latents.split(self.group)]
        return ((torch.cat(parts) + 1.0) * 127.5).round().to(torch.uint8).cpu()
