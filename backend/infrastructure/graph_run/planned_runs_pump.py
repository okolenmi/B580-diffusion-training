"""PlannedRunsPump -- asks every few seconds whether a planned run can start now.

Memory comes back when a run ends, but also when another program lets go of the card, so the check is a timer and not
an event: one indexed query when nothing is planned."""

from __future__ import annotations

from collections.abc import Callable

from background.worker import PeriodicWorker


class PlannedRunsPump:
    def __init__(self, promote: Callable[[], int], *, interval_s: float = 3.0) -> None:
        self._promote = promote
        self._worker = PeriodicWorker(self.tick, interval_s, "planned-runs")

    def start(self) -> None:
        self._worker.start()

    def stop(self) -> None:
        self._worker.stop()

    def tick(self) -> int:
        """One check, for the timer and for tests; a failure is logged by the timer, which tries again at the next tick."""
        return self._promote()
