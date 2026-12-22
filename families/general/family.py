"""What every model family shares: everything that does not depend on what its networks look like.

A family subclasses ``ModelFamily`` and declares its parts (``id``, ``label``, ``layout``, ``latent_spec``, ``generation``,
``objective``, ``conditioning_kit``, ``load_text_encoder``, ``load_denoiser``, ``load_vae``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from ..api.adapters import AdapterLayout, TrainableSelection, plan_adapter
from ..api.parts import AdapterWeights
from .adapters.inject import AdaptedPart, descriptors_from_model, inject
from .adapters.merge import MergeReport, merge_adapter
from .adapters.schemes import SCHEMES, KeyScheme, LoadReport, read_adapter, save_adapter
from .quantize import int8, nf4


class ModelFamily:
    id: str
    layout: AdapterLayout
    schemes: Mapping[str, KeyScheme] = SCHEMES

    save_adapter = staticmethod(save_adapter)
    read_adapter = staticmethod(read_adapter)
    quantize_frozen = staticmethod(int8.quantize_frozen)
    quantize_frozen_nf4 = staticmethod(nf4.quantize_frozen)

    def inject_denoiser(self, denoiser: Any, selection: TrainableSelection, *, rank: int, alpha: float, kind: str = "lora",
                        policy: str = "classic", dropout: float = 0.0, compute: str = "float32",
                        factor_device: str | None = None) -> AdaptedPart:
        """Freezes the denoiser's network and wraps the modules ``selection`` picks in adapter layers."""
        plan = plan_adapter(self.layout, descriptors_from_model(denoiser.model), selection, rank, alpha)
        return inject(denoiser.model, plan, kind=kind, policy=policy, dropout=dropout, compute=compute, factor_device=factor_device)

    def scheme(self, name: str) -> KeyScheme:
        if name not in self.schemes:
            raise ValueError(f"{self.id} has no {name!r} format; choose from {', '.join(sorted(self.schemes))}")
        return self.schemes[name]

    def writing_scheme(self, kind: str, name: str = "auto") -> KeyScheme:
        """The naming to write ``kind`` adapters with: ``name``, or (auto) kohya where it can hold them and the native one otherwise."""
        if name == "auto":
            name = "kohya" if self.scheme("kohya").can_write(kind) else "native"
        scheme = self.scheme(name)
        if not scheme.can_write(kind):
            raise ValueError(f"the {scheme.name} format cannot hold {kind} weights; pick another format")
        return scheme

    def load_adapter(self, adapted: AdaptedPart, weights: AdapterWeights, name: str = "auto") -> LoadReport:
        """Loads ``weights`` into injected layers, named as ``name`` or (auto) as their header states. A file matching no layer is refused."""
        return self.scheme(weights.scheme if name == "auto" else name).load_checked(adapted, weights.state)

    def attach_adapter(self, denoiser: Any, weights: AdapterWeights, *, rank: int | None = None, kind: str = "lora",
                       compute: str = "float32") -> tuple[AdaptedPart, LoadReport]:
        """A fresh adapter of the shape ``weights``' header states, holding them. ``rank`` and ``kind``: used where the header has none."""
        header = weights.header
        rank = int(header.get("rank") or rank or 0)
        if not rank:
            raise ValueError("the adapter's header does not state its rank")
        adapted = self.inject_denoiser(denoiser, TrainableSelection(), rank=rank, alpha=float(header.get("alpha") or rank),
                                       kind=header.get("kind") or kind, compute=compute)
        return adapted, self.load_adapter(adapted, weights)

    def merge_adapter(self, module: nn.Module, weights: AdapterWeights, name: str, strength: float = 1.0) -> MergeReport:
        return merge_adapter(module, self.scheme(name), weights.state, strength)
