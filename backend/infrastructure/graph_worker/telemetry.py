"""The child's fixed-interval memory frames, written to the event file while a run is going."""

from __future__ import annotations

import threading
from types import TracebackType
from typing import Literal

from .ram_guard import HostRamGuard

#: Seconds between memory telemetry frames (MEM-05 #4). One second
#: matches the monitor frames' own cadence (the writer's header's
#: "about one a second") and keeps even a multi-hour run's event file
#: to a few records a minute.
MEMORY_TELEMETRY_INTERVAL_S = 1.0


def _engine_high_water_mb() -> float:
    """What the engine saw before it reset its peak counters (it resets them after every step, so a sample of the
    counters alone misses the preparation phase and whatever peaked between two samples)."""
    try:
        from engine.devices import high_water_mb
    except Exception:  # noqa: BLE001 - a child without the engine on its path reports the counters only
        return 0.0
    return high_water_mb()


class MemoryTelemetry:
    """The child's fixed-interval memory producer (MEM-05 #4).

    A daemon thread, because the run must never wait for it: it writes
    a frame every ``interval_s`` until stopped, then writes one final
    frame -- the last numbers before the outcome, so the peak the
    watcher files is the run's true high-water mark rather than the
    last interval's (a run that ends between intervals would
    otherwise report a stale peak).

    A frame the device cannot answer (CPU: ``memory_stats()`` is None)
    is skipped, not zeroed -- unknown is never a zero (task rule 2).
    """

    def __init__(self, device, writer, memory, backstop, cancel,
                 interval_s: float = MEMORY_TELEMETRY_INTERVAL_S, guard: HostRamGuard | None = None) -> None:
        if interval_s <= 0:
            raise ValueError(
                f"interval_s must be positive, got {interval_s!r}"
            )
        self._device = device
        self._writer = writer
        self._memory = memory
        self._backstop = backstop
        self._cancel = cancel
        self._halt = threading.Event()  # its own: the run's `cancel` must stay a stop request, because the process may serve a next run
        self._guard = guard
        self._interval_s = interval_s
        self._thread = threading.Thread(
            target=self._loop,
            name="backend-graph-memory-telemetry",
            daemon=True,
        )

    def _frame(self) -> None:
        stats = self._device.memory_stats()
        if stats is None:
            return
        self._writer.memory(
            reserved_mb=stats["reserved_mb"],
            allocated_mb=stats["allocated_mb"],
            # The high-water mark of what the process *held* -- reserved
            # includes the allocator's cache, which is what admission's
            # remembered demand has to assume stays held.
            peak_mb=max(stats["peak_allocated_mb"], stats["peak_reserved_mb"], _engine_high_water_mb()),
            budget_mb=self._memory.budget_mb,
            backstop=self._backstop,
        )

    def _loop(self) -> None:
        # wait(timeout) returns True the instant the telemetry is halted, so a
        # stop costs no extra frame here -- stop() writes the final
        # one itself. A stop request ends the frames too: the run is winding down.
        while not self._halt.wait(self._interval_s) and not self._cancel.is_set():
            # Before the device frame: a CPU run has no device frames, and the ceiling is about the host.
            if self._guard is not None:
                self._guard.check()
            self._frame()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        # The final frame first: the run's last numbers, so the peak
        # the watcher files is the true high-water mark. Then cancel
        # (the loop exits at once) and join -- a daemon thread that
        # outlived the process would be a thread writing to a closed
        # file.
        self._frame()
        self._halt.set()
        self._thread.join()

    def __enter__(self) -> MemoryTelemetry:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        self.stop()
        # False, explicitly: a telemetry stop must never swallow an
        # exception the run is trying to raise.
        return False
