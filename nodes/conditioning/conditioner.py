"""Conditioner: text encoders plus a cache of their output, wired to the trainer."""

from __future__ import annotations

from typing import Any

import torch

from data.conditioning_cache import ConditioningCache
from data.conditioning_store import ConditioningStore
from data.ids import weights_identity
from data.prompts import PromptTable, SplitTable
from engine.conditioner import Conditioner
from hardware.accelerator import Accelerator, resolve_dtype
from engine.runtime.encoders import OnDemandKit
from engine.runtime.residents import ModulesResident
from families.api.header import read_header
from families.api.parts import ModelPart
from graph import DynamicShape, EventIn, Group, Inputs, Port, Resolution
from nodes.base import EngineNode
from graph.settings import AUTO
from graph.events import PromptsChanged
from storage.digest import Digest

DEFAULT_CACHE_MB = 4096


class ConditionerNode(EngineNode):
    DISPLAY_NAME = "Conditioner"
    CATEGORY = "Conditioning"
    READS_SETTINGS = ("device.default", "precision.encoders", "precision.autocast", "conditioning.cache_mb", "conditioning.prewarm")
    GROUPS = (Group("cache", "Cache", collapsed=True),)
    INPUTS = {
        "encoders": Port("encoders", ModelPart, multi=True, doc="The text-encoder parts of the model family (wire each)."),
        "prompts": Port("prompts", PromptTable, required=False,
                        doc="When wired, every prompt of the coming epoch is encoded as soon as the epoch's prompts are known."),
        "release_encoders": Port("release_encoders", bool, required=False, default=True, group="cache",
                                 doc="Keep the encoders on the host and bring them to the device only to encode (wire prompts so the whole set is encoded up front)."),
        "persist": Port("persist", bool, required=False, default=False, group="cache",
                        doc="Keep the encodings of stable prompts (captions of the set and the few variants of dropout) on disk next to the "
                            "dataset of the wired prompts, so a later run neither loads the encoders nor encodes. Fleeting prompts (shuffles, pools) are never written."),
        "max_disk_mb": Port("max_disk_mb", int, required=False, default=4096, minimum=16, unit="MB", group="cache",
                            visible_when=("persist", True), doc="The store stops writing here; the run carries on from memory."),
        "cache_mb": Port("cache_mb", int, required=False, minimum=64, unit="MB", group="cache",
                         doc="Host memory for encoded prompts; empty follows the conditioning.cache_mb setting (auto: 4096)."),
    }
    OUTPUTS = {"conditioner": Port("conditioner", Conditioner)}
    DYNAMIC = DynamicShape(wired=("encoders",))
    EVENTS_IN = {"prompts_changed": EventIn(PromptsChanged, handler="on_prompts_changed")}

    @classmethod
    def resolve(cls, params: dict, env=None, wired: dict | None = None) -> Resolution:  # noqa: ARG003 -- the hook's signature
        """One prompts input per wired encoder: each text encoder may read its own prompts (tags for CLIP-L, a description for CLIP-G)."""
        inputs = dict(cls.INPUTS)
        for role in dict.fromkeys((wired or {}).get("encoders", [])):
            name = f"prompts_{role}"
            label = role.upper().replace("_", "-")
            inputs[name] = Port(name, PromptTable, required=False, label=f"{label} prompts",
                                doc=f"What {label} reads. Give every wired encoder its own, or wire the single `prompts` for all of them.")
        return Resolution("ready", inputs, dict(cls.OUTPUTS))

    def make(self, inp: Inputs) -> dict[str, Any]:
        parts = {p.role: p for p in inp.encoders}
        families = {p.family_id for p in parts.values()}
        if len(families) != 1:
            raise self.error(f"the encoders come from different families ({sorted(families)})")
        family_id = families.pop()
        family, device = self.family(family_id), self.device
        dtype = {role: self.machine.dtype(p.dtype, "precision.encoders", torch.float16) for role, p in parts.items()}
        autocast = self.context.settings.get("precision.autocast")
        out = resolve_dtype(autocast, torch.bfloat16) if autocast != "off" else torch.float32
        self.encoder = family.load_text_encoder(parts, device="cpu", dtype=dtype, out_dtype=out)
        accelerator = Accelerator(device)
        residency = getattr(self.context.runtime, "residency", None)
        resident = ModulesResident(self.encoder.modules(), self.encoder.to, device)
        if residency is not None:
            residency.ensure_started()
            residency.claim(f"encoders {self.uid}", resident, pinned=True, purpose="text encoders; on the host except while prompts are encoded")
        kit = family.conditioning_kit(self.encoder)
        prompts = self._prompts(inp, parts, kit, family_id)
        self.kit = OnDemandKit(kit, resident, accelerator, residency)
        store = None
        if inp.persist:
            if prompts is None or not prompts.dataset:
                raise self.error("persist needs prompts wired from a dataset: the encodings are stored in that dataset's folder")
            store = ConditioningStore(self.context.env.service("datasets").caches(prompts.dataset) / "conditioning",
                                      self._identity(parts, dtype, out), self.kit, max_bytes=inp.max_disk_mb << 20)
        cache = ConditioningCache(self.kit, max_bytes=self._cache_mb(inp) << 20, store=store)
        self.conditioner = Conditioner(cache, device, out)
        self.prompts, self.release = prompts, inp.release_encoders
        self.kit.hold = not self.release
        return {"conditioner": self.conditioner}

    def _prompts(self, inp: Inputs, parts: dict[str, ModelPart], kit, family_id: str) -> PromptTable | None:
        own = {role: inp.get(f"prompts_{role}") for role in parts if inp.get(f"prompts_{role}") is not None}
        if not own:
            return inp.prompts
        if inp.prompts is not None:
            raise self.error("wire either the single prompts or one prompts input per encoder, not both")
        if set(own) != set(parts):
            raise self.error(f"every encoder needs its prompts; missing for {sorted(set(parts) - set(own))}")
        towers = getattr(kit, "split_parts", {})
        if set(towers) != set(parts):
            raise self.error(f"the {family_id} encoders cannot read separate prompts (it has {sorted(towers) or 'no'} such encoders)")
        if len({len(t) for t in own.values()}) != 1:
            raise self.error("the prompts of the encoders must start from the same images")
        return SplitTable({towers[role]: table for role, table in own.items()})

    def _cache_mb(self, inp: Inputs) -> int:
        if inp.cache_mb:
            return inp.cache_mb
        setting = self.context.settings.get("conditioning.cache_mb")
        return DEFAULT_CACHE_MB if setting in (None, AUTO) else int(setting)

    @staticmethod
    def _identity(parts: dict[str, ModelPart], dtype: dict[str, torch.dtype], out: torch.dtype) -> str:
        """What the stored encodings depend on: the encoder weights, how they are run, and the kit that arranges them."""
        return Digest().add_text("".join(weights_identity(read_header(p.source.path), p.source.prefix,
                                                          {"dtype": str(dtype[role]), "out": str(out), "role": role})
                                         for role, p in sorted(parts.items()))).hex(16)

    def on_prompts_changed(self, event: PromptsChanged, ctx) -> None:
        if self.prompts is None:
            return
        universe = self.prompts.universe() | self.conditioner.extra
        if not self.context.settings.get("conditioning.prewarm"):
            self.conditioner.cache.retain(universe)
            return
        self.kit.hold = not self.release or not self.conditioner.cache.fits(len(universe))
        with self.kit.session(between_steps=True), self.context.task("Encoding prompts", total=len(universe)):
            self.conditioner.on_prompts_changed(event, universe)
        cache = self.conditioner.cache
        if cache.store is not None:
            self.context.report("conditioning_cache", {"node": self.uid, "prompts": len(universe), "from_disk": cache.loaded,
                                                       "on_disk_mb": round(cache.store.nbytes / 2**20, 1), "disk_full": cache.store.full})
