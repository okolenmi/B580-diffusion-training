"""Denoisers a generation run keeps on the device after sampling, for as long as the VRAM budget allows.

The sampler leaves its denoiser on the card: a second sampler with the same model reuses it, and the decode starts without a
reload. Nothing is moved unless the budget needs the room (a load that does not fit, a decode that runs out of memory); then
the denoiser goes to the host first and comes back when a sampler wants it again.

A process that outlives its run (``WarmStore``) hands the same shelf to the next run. What that run does not use is dropped, not
moved to the host: a denoiser nobody asked for in the latest run belongs to an earlier workflow, and the new one gets the room.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hardware.accelerator import Accelerator
from engine.runtime.card import MB
from engine.runtime.memory import ResidencyManager
from engine.runtime.residents import ModulesResident


PURPOSE = "the denoiser of a Sampler, kept for the next sampler and the decode; moves to the host when the budget needs the room"


@dataclass
class _Held:
    name: str
    denoiser: Any
    resident: ModulesResident
    run: int  # the run that last asked for it


class DenoiserShelf:
    """Without a residency manager (a runtime-less run) nothing is kept: each denoiser is dropped when its sampler is done."""

    def __init__(self, residency: ResidencyManager | None, device: str, run: int = 1) -> None:
        self._residency = residency
        self._device = device
        self._held: dict[Any, _Held] = {}
        self._run = run  # counts the runs of a long-lived process; entries older than this one are stale
        self._named = 0

    def attach(self, residency: ResidencyManager, device: str, run: int) -> None:
        """A later run takes the shelf over: its own residency manager claims what is held, so the ledger and the budget see it."""
        self._residency, self._device, self._run = residency, device, run
        for held in self._held.values():
            residency.claim(held.name, held.resident, rank=0, purpose=PURPOSE)

    def mark_run(self, run: int) -> None:
        self._run = run

    def settle(self) -> int:
        """The run is over: denoisers it did not use go. Returns how many are still held."""
        for key in [k for k, held in self._held.items() if held.run < self._run]:
            self._drop(key)
        return len(self._held)

    def clear(self) -> None:
        for key in list(self._held):
            self._drop(key)

    def megabytes(self) -> float:
        """What the held denoisers take wherever they are."""
        return sum(held.resident.size_bytes() for held in self._held.values()) / MB

    def acquire(self, key: Any, load: Callable[[], Any], prepare: Callable[[Any], None]) -> Any:
        """The denoiser for ``key``, on the device. ``load`` reads it onto the host, ``prepare`` (baking adapters in, eval mode) runs
        once it is on the device. A denoiser held before is reused, brought back from the host when it was moved off."""
        held = self._held.get(key)
        if held is not None:
            held.run = self._run
            if held.resident.footprint_bytes() == 0:
                self._make_room(held.resident.size_bytes() / MB, "bringing the denoiser back")
                self._residency.restore([held.name])
            return held.denoiser
        for stale in [k for k, h in self._held.items() if h.run < self._run]:
            self._drop(stale)
        denoiser = load()
        resident = ModulesResident([denoiser.module()], denoiser.to, self._device)
        self._make_room(resident.size_bytes() / MB, "loading the denoiser")
        denoiser.to(self._device)
        prepare(denoiser)
        if self._residency is not None:
            self._named += 1
            name = f"sampler denoiser {self._named}"
            self._residency.claim(name, resident, rank=0, purpose=PURPOSE)
            self._held[key] = _Held(name, denoiser, resident, self._run)
        return denoiser

    def done(self, key: Any, denoiser: Any) -> None:
        """Its sampler finished (or failed): a denoiser the shelf does not keep goes now."""
        if key in self._held:
            return
        del denoiser
        gc.collect()
        Accelerator(self._device).empty_cache()

    def yield_room(self) -> bool:
        """Move every held denoiser to the host (a decode ran out of memory); False when nothing was on the device."""
        moved = False
        for held in self._held.values():
            if held.resident.footprint_bytes():
                held.resident.offload()
                moved = True
        if moved:
            self._residency.give_back("denoisers moved to the host for the decode")
        return moved

    def _drop(self, key: Any) -> None:
        held = self._held.pop(key)
        if self._residency is not None:
            self._residency.unclaim(held.name)
        held.resident.release()
        del held
        gc.collect()
        Accelerator(self._device).empty_cache()

    def _make_room(self, mb: float, why: str) -> None:
        if self._residency is not None:
            self._residency.ensure_started()
            self._residency.make_room(mb, why)
