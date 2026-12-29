"""The trainer's incorporated memory parts: its budget, the caches it runs and the manager that divides room between them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from data.conditioning_store import ConditioningStore
from hardware.host_memory import available_mb, process_held_mb
from .step.precompute import CaptionPrecompute

RESERVE_MB = 2048.0  # host memory left to everything else when a cache sizes itself from what is free
MIN_ADAPTIVE_MB = 64.0


@dataclass
class TrainerBudget:
    """What one trainer may use: ``ram_mb`` of host memory for its caches, ``vram_mb`` of the card. None: no limit of its own."""

    INCORPORATED = True
    ram_mb: float | None = None
    vram_mb: float | None = None


@dataclass(frozen=True)
class CacheRun:
    """What a cache may work with, given by the trainer that runs it."""

    conditioner: object
    batches: object
    dataset_caches: Callable[[str], Path]  # the cache folder of a dataset
    task: Callable[..., AbstractContextManager]
    note: Callable[..., None]


class CachePart(ABC):
    """One cache of a training run. ``size_mb`` fixes its host memory; None takes a share of what the manager has left."""

    INCORPORATED = True
    size_mb: float | None = None

    @abstractmethod
    def open(self, run: CacheRun, max_bytes: int) -> Callable[[dict], None]:
        """Set the cache up within ``max_bytes``; returns what the trainer calls with each batch as it arrives."""


@dataclass
class CaptionCache(CachePart):
    """The encoded captions. With ``ahead`` they are encoded before the steps that read them; ``persist`` keeps the stable ones
    beside the dataset, up to ``max_disk_mb``."""

    size_mb: float | None = None
    ahead: bool = True
    persist: bool = False
    max_disk_mb: int = 4096

    def open(self, run: CacheRun, max_bytes: int) -> Callable[[dict], None]:
        conditioner = run.conditioner
        cache = conditioner.cache
        cache.limit(max_bytes)
        cache.store = None
        if self.persist:
            if conditioner.captions is None or not conditioner.captions.dataset:
                raise ValueError("persist needs captions from a dataset: the encodings are stored in that dataset's folder")
            cache.store = ConditioningStore(run.dataset_caches(conditioner.captions.dataset) / "conditioning", conditioner.identity(), cache.kit,
                                            max_bytes=self.max_disk_mb << 20)
        return CaptionPrecompute(conditioner, run.batches, ahead=self.ahead, task=run.task, note=run.note)


def host_room_mb(ceiling_mb: float | None = None) -> float | None:
    """What adaptive caches may take: what the host has free less a reserve, and no more than the run's own RAM ceiling leaves.
    None: the host cannot tell."""
    free, held = available_mb(), process_held_mb()
    rooms = [] if free is None else [free - RESERVE_MB]
    if ceiling_mb is not None and held is not None:
        rooms.append(ceiling_mb - held)
    return max(min(rooms), 0.0) if rooms else None


class CacheManager:
    """Runs a trainer's caches within one amount of host memory. It belongs to one trainer: two sharing a limited cache would
    push out each other's entries at every step."""

    INCORPORATED = True

    def __init__(self, caches: Sequence[CachePart]):
        if not caches:
            raise ValueError("a cache manager needs at least one cache")
        self.caches = list(caches)

    def allot(self, budget_mb: float | None, room_mb: float | None) -> list[float]:
        """MB for each cache. Fixed sizes come first and must fit the trainer's ``budget_mb``; adaptive caches share what is left
        of the budget or of the host's ``room_mb``, whichever is smaller. A host short of room still gives each the minimum (a
        small cache works, with more encoding); only a stated budget can be too small."""
        fixed = sum(c.size_mb for c in self.caches if c.size_mb is not None)
        adaptive = sum(1 for c in self.caches if c.size_mb is None)
        if budget_mb is not None and fixed > budget_mb:
            raise ValueError(f"the caches ask for {fixed:.0f} MB, more than the {budget_mb:.0f} MB the trainer may use")
        if not adaptive:
            return [c.size_mb for c in self.caches]
        least = MIN_ADAPTIVE_MB * adaptive
        if budget_mb is not None and budget_mb - fixed < least:
            raise ValueError(f"{budget_mb - fixed:.0f} MB of the budget are left for {adaptive} adaptive cache(s); each needs {MIN_ADAPTIVE_MB:.0f} MB")
        left = [] if budget_mb is None else [budget_mb - fixed]
        if room_mb is not None:
            left.append(max(room_mb - fixed, least))
        if not left:
            raise ValueError("free host memory cannot be read here: give the caches a size or the trainer a RAM budget")
        return [min(left) / adaptive if c.size_mb is None else c.size_mb for c in self.caches]

    def open(self, run: CacheRun, budget_mb: float | None = None, room_mb: float | None = None) -> Callable[[dict], None]:
        sizes = self.allot(budget_mb, room_mb)
        run.note("caches", sizes_mb=[round(mb) for mb in sizes])
        opened = [cache.open(run, int(mb * 2**20)) for cache, mb in zip(self.caches, sizes, strict=True)]

        def arriving(batch: dict) -> None:
            for cache in opened:
                cache(batch)

        return arriving
