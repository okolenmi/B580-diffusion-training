"""What a process that outlives its run keeps for the next one.

The run-wide runtime (residency manager, policy, determinism) is made again for every run, so a run starts from its own settings
exactly as in a fresh process; only what is slow to load is carried over, and it is claimed by the new run's manager like anything
it loaded itself. Today that is the generation nodes' shelf of denoisers.
"""

from __future__ import annotations

from typing import Any

from .shelf import DenoiserShelf


class WarmStore:
    def __init__(self) -> None:
        self._shelf: DenoiserShelf | None = None
        self._run = 0

    def begin_run(self) -> None:
        self._run += 1

    def denoisers(self, residency: Any, device: str) -> DenoiserShelf:
        """The shelf for the run that asks: the one kept from before, now claimed by this run's residency manager."""
        if self._shelf is None:
            self._shelf = DenoiserShelf(residency, device, self._run)
        else:
            self._shelf.attach(residency, device, self._run)
        return self._shelf

    def settle(self) -> int:
        """A run ended well: what it did not use goes (a shelf this run never reached counts as unused). Returns how many things are still held."""
        if self._shelf is None:
            return 0
        self._shelf.mark_run(self._run)
        return self._shelf.settle()

    def megabytes(self) -> float:
        return 0.0 if self._shelf is None else self._shelf.megabytes()

    def clear(self) -> None:
        if self._shelf is not None:
            self._shelf.clear()
