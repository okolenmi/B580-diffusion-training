"""The trainer's encoding of captions ahead of the steps that read them."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager


class CaptionPrecompute:
    """Called with every batch as it arrives. The first of an epoch drops what the epoch no longer reads; with ``ahead``, captions are
    encoded before they are needed: all of the epoch at once when the cache holds them, otherwise as many as it holds of the batches
    to come, again each time the stream reaches one that is missing."""

    def __init__(self, conditioner, batches, *, ahead: bool, task: Callable[..., AbstractContextManager], note: Callable[..., None]):
        self._conditioner, self._batches, self._ahead = conditioner, batches, ahead
        self._task, self._note = task, note
        self._epoch: int | None = None
        self._all = False  # the whole epoch is in the cache

    def __call__(self, batch: dict) -> None:
        cache = self._conditioner.cache
        if batch["epoch"] != self._epoch:
            self._epoch = batch["epoch"]
            universe = self._conditioner.retain_epoch(self._epoch)
            self._all = cache.fits(len(universe))
            if self._ahead and self._all:
                self._encode(universe)
        if not self._ahead or self._all:
            return
        if not all(cache.has(prompt) for prompt in self._conditioner.texts(batch["samples"], self._epoch)):
            window = self._window(batch)
            cache.retain(window)
            self._encode(window)

    def _window(self, batch: dict) -> set[str]:
        """The prompts the cache holds, taken from the batches still to come in the order they will be served."""
        samples = self._batches.upcoming(self._epoch, batch["index"])
        room = self._conditioner.cache.capacity() - len(self._conditioner.extra)
        window: set[str] = set()
        for prompt in self._conditioner.texts(samples, self._epoch):
            if len(window) >= max(room, len(batch["samples"])):
                break
            window.add(prompt)
        return window | self._conditioner.extra

    def _encode(self, prompts: set[str]) -> None:
        with self._task("Encoding prompts", total=len(prompts)):
            self._conditioner.precompute(prompts)
        cache = self._conditioner.cache
        if cache.store is not None:
            self._note("conditioning_cache", prompts=len(prompts), from_disk=cache.loaded,
                       on_disk_mb=round(cache.store.nbytes / 2**20, 1), disk_full=cache.store.full)
