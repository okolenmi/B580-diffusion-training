"""Text encoders that sit on the host and visit the device only to encode."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from collections.abc import Iterator

from hardware.accelerator import Accelerator
from hardware.errors import is_out_of_memory
from .memory import ResidencyManager
from .residents import ModulesResident


class OnDemandKit:
    """A conditioning kit whose encoders are on the device only inside a ``session``.

    The cache makes encoding rare (once per prompt), so the encoders spend almost the whole run on the host and
    their memory goes to training. ``hold`` keeps them on the device instead, for runs whose prompts do not fit
    the cache and would otherwise move them every step.
    """

    WORK_MB = 512  # what encoding itself needs beside the weights: activations and the allocator's rounding

    def __init__(self, kit: Any, resident: ModulesResident, accelerator: Accelerator, residency: ResidencyManager | None = None):
        self._kit, self._resident, self._accelerator, self._residency = kit, resident, accelerator, residency
        self.hold = False
        self._depth = 0
        self._on_device = False
        self._moved: list[str] = []
        self._borrow = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._kit, name)

    @contextmanager
    def session(self, between_steps: bool = False) -> Iterator[None]:
        """Encodes inside share one visit; the encoders move to the device at the first encode, so a session whose
        prompts all come from a cache never loads them. ``between_steps`` says no step is in flight, so the model may
        step aside for the visit when the encoders fit no other way (it returns when they leave)."""
        if self._depth == 0:
            self._borrow = between_steps and not self.hold
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if self._depth == 0 and not self.hold:
                self.release()

    def _ensure_on_device(self) -> None:
        if not self._on_device:
            if self._residency is not None:
                self._moved = self._residency.make_room(self._resident.size_bytes() / 2**20 + self.WORK_MB, "load the text encoders", borrow=self._borrow)
            try:
                self._resident.reload()
            except Exception as err:
                if self._residency is not None:
                    self._residency.note_failure("load the text encoders", err)
                raise
            self._on_device = True

    def release(self) -> None:
        if self._on_device:
            self._resident.offload()
            self._on_device = False
            self._accelerator.empty_cache()
            moved, self._moved = self._moved, []
            if moved and self._residency is not None:
                try:
                    self._residency.restore(moved)  # what left to make room comes back when the room is free again
                except Exception as err:
                    self._residency.note_failure("return what left for the text encoders", err)
                    raise

    def encode_text(self, prompts):
        with self.session():
            self._ensure_on_device()
            try:
                return self._kit.encode_text(prompts)
            except Exception as err:
                if self._residency is not None and is_out_of_memory(err):
                    self._residency.note_failure("encode prompts", err)
                raise
