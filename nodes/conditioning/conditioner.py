"""Conditioner: text encoders plus a cache of their output, wired to the trainer."""

from __future__ import annotations

from typing import Any

import torch

from data.conditioning_cache import DEFAULT_CACHE_MB, ConditioningCache
from data.ids import weights_identity
from data.prompts import PromptTable, SplitTable
from engine.conditioner import Conditioner
from hardware.accelerator import Accelerator, resolve_dtype
from engine.runtime.encoders import OnDemandKit
from engine.runtime.residents import ModulesResident
from families.api.header import read_header
from families.api.parts import ModelPart
from graph import DynamicShape, Group, Inputs, Port, Resolution
from nodes.base import EngineNode
from graph.settings import AUTO
from storage.digest import Digest


class ConditionerNode(EngineNode):
    DISPLAY_NAME = "Conditioner"
    CATEGORY = "Conditioning"
    READS_SETTINGS = ("device.default", "precision.encoders", "precision.autocast", "conditioning.cache_mb")
    GROUPS = (Group("encoders", "Encoders", collapsed=True),)
    INPUTS = {
        "encoders": Port("encoders", ModelPart, multi=True, doc="The text-encoder parts of the model family (wire each)."),
        "release_encoders": Port("release_encoders", bool, required=False, default=True, group="encoders",
                                 doc="Keep the encoders on the host and bring them to the device only to encode."),
    }
    OUTPUTS = {"conditioner": Port("conditioner", Conditioner)}
    DYNAMIC = DynamicShape(wired=("encoders",))

    @classmethod
    def resolve(cls, params: dict, env=None, wired: dict | None = None) -> Resolution:  # noqa: ARG003 -- the hook's signature
        """One captions input for every wired encoder: each may read its own captions (tags for CLIP-L, a description for CLIP-G)."""
        inputs = dict(cls.INPUTS)
        for role in dict.fromkeys((wired or {}).get("encoders", [])):
            name = f"captions_{role}"
            label = role.upper().replace("_", "-") if role.startswith("clip") else "Text encoder"
            inputs[name] = Port(name, PromptTable, required=False, label=f"{label} captions",
                                doc=f"What {label} reads for each training picture. Left empty it reads nothing; to have two encoders read "
                                    f"the same captions, wire them into both.")
        return Resolution("ready", inputs, dict(cls.OUTPUTS))

    def make(self, inp: Inputs) -> dict[str, Any]:
        family_id, parts, dtype = self.encoder_parts(inp.encoders)
        family, device = self.family(family_id), self.device
        autocast = self.context.settings.get("precision.autocast")
        out = resolve_dtype(autocast, torch.bfloat16) if autocast != "off" else torch.float32
        self.encoder = family.load_text_encoder(parts, device="cpu", dtype=dtype, out_dtype=out)
        accelerator = Accelerator(device)
        residency = self.machine.residency
        resident = ModulesResident(self.encoder.modules(), self.encoder.to, device)
        if residency is not None:
            residency.ensure_started()
            residency.claim(f"encoders {self.uid}", resident, pinned=True, purpose="text encoders; on the host except while prompts are encoded")
        kit = family.conditioning_kit(self.encoder)
        captions = self._captions(inp, parts, kit, family_id)
        self.kit = OnDemandKit(kit, resident, accelerator, residency)
        size = self.context.settings.get("conditioning.cache_mb")
        cache = ConditioningCache(self.kit, max_bytes=(DEFAULT_CACHE_MB if size in (None, AUTO) else int(size)) << 20)
        self.kit.hold = not inp.release_encoders
        return {"conditioner": Conditioner(cache, device, out, captions=captions, encoders=self.kit, release=inp.release_encoders,
                                           identity=lambda: self._identity(parts, dtype, out))}

    def _captions(self, inp: Inputs, parts: dict[str, ModelPart], kit, family_id: str) -> PromptTable | None:
        own = {role: inp.get(f"captions_{role}") for role in parts}
        wired = [table for table in own.values() if table is not None]
        if not wired:
            return None
        if all(table is wired[0] for table in own.values()):
            return wired[0]
        if set(parts) != set(kit.split_roles):
            raise self.error(f"the text encoders of {family_id} cannot each read their own captions")
        return SplitTable({role: table if table is not None else wired[0].empty_like() for role, table in own.items()})

    @staticmethod
    def _identity(parts: dict[str, ModelPart], dtype: dict[str, torch.dtype], out: torch.dtype) -> str:
        """What the stored encodings depend on: the encoder weights, how they are run, and the kit that arranges them."""
        return Digest().add_text("".join(weights_identity(read_header(p.source.path), p.source.prefix,
                                                          {"dtype": str(dtype[role]), "out": str(out), "role": role})
                                         for role, p in sorted(parts.items()))).hex(16)
