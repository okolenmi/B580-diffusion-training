"""Adapter files: which keys a saved adapter uses, how one is written and how it is read back into injected layers.

A scheme refuses what it cannot write correctly instead of producing a file that loads as "no effect".
Every scheme stores ``alpha`` as the effective value (scaling * rank, region weight and policy included), so a file
always means ``alpha / rank`` on load.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from storage.tensors import TensorFile

from ...api.parts import AdapterWeights
from .inject import AdaptedPart
from .layers import FACTORS

ALPHA = "alpha"


@dataclass(frozen=True)
class LoadReport:
    matched: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]


@dataclass(frozen=True)
class KeyScheme:
    """How a file names an adapter's tensors, the only thing the file formats differ in: a layer's key starts with ``prefix`` and the
    module path (dots written as underscores with ``flat_paths``) and ends with the suffix of the factor (``lora_A``, ``lora_B``,
    ``magnitude``) or of ``alpha``."""

    name: str
    suffixes: Mapping[str, str]
    prefix: str = ""
    flat_paths: bool = False

    def base(self, path: str) -> str:
        """What the keys of the layer at ``path`` start with."""
        return self.prefix + (path.replace(".", "_") if self.flat_paths else path)

    def can_write(self, kind: str) -> bool:
        return all(factor in self.suffixes for factor in FACTORS[kind])

    def layers(self, state: Mapping[str, Tensor]) -> dict[str, dict[str, Tensor]]:
        """The tensors of ``state`` that carry this scheme's names, by layer base and factor."""
        out: dict[str, dict[str, Tensor]] = {}
        for key, tensor in state.items():
            for factor, suffix in self.suffixes.items():
                if key.endswith(suffix):
                    out.setdefault(key[:-len(suffix)], {})[factor] = tensor
                    break
        return out

    def export(self, part: AdaptedPart) -> dict[str, Tensor]:
        """A copy of the adapter as it is now, on the host."""
        if not self.can_write(part.kind):
            raise ValueError(f"the {self.name} format cannot hold {part.kind} adapters; use the native format")
        out: dict[str, Tensor] = {}
        for path, layer in part.layers.items():
            base = self.base(path)
            for factor, tensor in layer.adapter_state().items():
                out[base + self.suffixes[factor]] = tensor.detach().to("cpu", copy=True).contiguous()
            out[base + self.suffixes[ALPHA]] = torch.tensor([layer.scaling * layer.rank], dtype=torch.float32)
        return out

    def weights(self, part: AdaptedPart, header: Mapping[str, object]) -> AdapterWeights:
        """``export`` with the header a file of it carries: ``header`` and the name of this scheme."""
        return AdapterWeights(self.export(part), {**{k: str(v) for k, v in header.items()}, "scheme": self.name})

    def load(self, part: AdaptedPart, state: Mapping[str, Tensor]) -> LoadReport:
        """Fills every layer whose two factors the file has; an alpha in the file replaces the layer's own scaling."""
        found = self.layers(state)
        used: set[str] = set()
        missing: list[str] = []
        for path, layer in part.layers.items():
            base = self.base(path)
            tensors = found.get(base, {})
            if any(factor not in tensors for factor in FACTORS["lora"]):
                missing.append(path)
                continue
            wanted = [factor for factor in layer.adapter_state() if factor in tensors]
            layer.load_adapter_state({factor: tensors[factor] for factor in wanted})
            used.update(base + self.suffixes[factor] for factor in wanted)
            if ALPHA in tensors:
                layer.policy, layer.alpha, layer.training_weight = "classic", float(tensors[ALPHA].reshape(-1)[0]), 1.0
                used.add(base + self.suffixes[ALPHA])
        return LoadReport(len(part.layers) - len(missing), tuple(missing), tuple(sorted(set(state) - used)))

    def load_checked(self, part: AdaptedPart, state: Mapping[str, Tensor]) -> LoadReport:
        """``load``, refusing a file that matched no layer at all (wrong family or key scheme)."""
        report = self.load(part, state)
        if report.matched == 0:
            raise ValueError(f"no layer matched the {self.name} keys in this file ({len(state)} keys); wrong format or model?")
        return report


# kohya: the names ComfyUI reads, LoRA only. native: this project's own, which also hold a DoRA magnitude.
SCHEMES: Mapping[str, KeyScheme] = {
    "kohya": KeyScheme("kohya", {"lora_A": ".lora_down.weight", "lora_B": ".lora_up.weight", ALPHA: ".alpha"}, "lora_unet_", flat_paths=True),
    "native": KeyScheme("native", {"lora_A": ".lora_A", "lora_B": ".lora_B", "magnitude": ".magnitude", ALPHA: ".alpha"}),
}


def save_adapter(path: str, weights: AdapterWeights) -> None:
    """A full disk or a crash leaves the earlier file (or none), never half a file; a failed write says how much room the disk has."""
    try:
        TensorFile.write(path, weights.state, {k: str(v) for k, v in weights.header.items()})
    except OSError as error:
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
        raise OSError(f"could not write {path} ({error}); {free / 2**30:.1f} GB are free on that disk") from error


def read_adapter(path: str) -> AdapterWeights:
    return AdapterWeights(TensorFile.read(path), TensorFile.metadata(path))
