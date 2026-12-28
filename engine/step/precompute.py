"""The trainer's encoding of captions ahead of the steps that read them."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager


class CaptionPrecompute:
    """Called with every batch as it arrives: the first of an epoch drops what the epoch no longer reads and, with ``ahead``,
    encodes all it does read."""

    def __init__(self, conditioner, *, ahead: bool, task: Callable[..., AbstractContextManager], note: Callable[..., None]):
        self._conditioner, self._ahead, self._task, self._note = conditioner, ahead, task, note
        self._epoch: int | None = None

    def __call__(self, batch: dict) -> None:
        if batch["epoch"] == self._epoch:
            return
        self._epoch = batch["epoch"]
        universe = self._conditioner.retain_epoch(self._epoch)
        if not self._ahead:
            return
        with self._task("Encoding prompts", total=len(universe)):
            self._conditioner.precompute(universe)
        cache = self._conditioner.cache
        if cache.store is not None:
            self._note("conditioning_cache", prompts=len(universe), from_disk=cache.loaded,
                       on_disk_mb=round(cache.store.nbytes / 2**20, 1), disk_full=cache.store.full)
