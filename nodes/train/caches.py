"""Nodes of the trainer's memory parts (``engine/caches.py``): Trainer Budget, Cache Manager and the caches it runs."""

from __future__ import annotations

from typing import Any

from engine.caches import CacheManager, CachePart, CaptionCache, TrainerBudget
from graph import Inputs, Node, Port


class TrainerBudgetNode(Node):
    """Wired into the trainer's budget socket. It limits that trainer alone; the graph's memory settings cap the whole run."""

    DISPLAY_NAME = "Trainer Budget"
    CATEGORY = "Training"
    INPUTS = {
        "ram_mb": Port("ram_mb", int, required=False, minimum=64, unit="MB", label="Cache RAM",
                       doc="Host memory the trainer's caches may hold together; empty: no limit of its own."),
        "vram_mb": Port("vram_mb", int, required=False, minimum=256, unit="MB", label="VRAM limit",
                        doc="The card memory limit while this trainer works, never above the graph's VRAM budget; empty: the graph's."),
    }
    OUTPUTS = {"budget": Port("budget", TrainerBudget)}

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"budget": TrainerBudget(inp.ram_mb, inp.vram_mb)}


class CacheManagerNode(Node):
    """Wired into the trainer's caches socket: gives each cache wired into it its share of the trainer's host memory."""

    DISPLAY_NAME = "Cache Manager"
    CATEGORY = "Training"
    INPUTS = {"caches": Port("caches", CachePart, multi=True, doc="The caches to run (Caption Cache).")}
    OUTPUTS = {"manager": Port("manager", CacheManager)}

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"manager": CacheManager(inp.caches)}


class CaptionCacheNode(Node):
    """The encoded captions of a training run, wired into a Cache Manager."""

    DISPLAY_NAME = "Caption Cache"
    CATEGORY = "Training"
    INPUTS = {
        "size_mb": Port("size_mb", int, required=False, minimum=64, unit="MB", label="Size",
                        doc="Host memory for encoded captions; empty: adaptive, its share of the Trainer Budget or of what is free less a reserve."),
        "ahead": Port("ahead", bool, required=False, default=True, label="Encode ahead",
                      doc="Encode captions before the steps that read them: a whole epoch when it fits, otherwise the next batches "
                          "that do. Off: each when first needed."),
        "persist": Port("persist", bool, required=False, default=False, label="Keep on disk",
                        doc="Keep the encodings of stable captions on disk beside the dataset, so a later run does not encode them again."),
        "max_disk_mb": Port("max_disk_mb", int, required=False, default=4096, minimum=16, unit="MB", label="Disk limit", visible_when=("persist", True),
                            doc="The store stops writing here; the run carries on from memory."),
    }
    OUTPUTS = {"cache": Port("cache", CachePart)}

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"cache": CaptionCache(inp.size_mb, inp.ahead, inp.persist, inp.max_disk_mb)}
