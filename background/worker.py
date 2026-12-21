"""One way to run a job on a timer in a thread of its own."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from types import TracebackType
from typing import Any

logger = logging.getLogger(__name__)


class PeriodicWorker:
    """Calls ``tick`` every ``interval_s`` seconds on a daemon thread, so a run never waits for it, until ``stop``.

    A tick that raises is logged and the next one still happens: a timer that dies with its first bad reading is worse than one missed reading. ``stop_when`` ends the
    loop from outside (a run that was asked to stop); ``stop`` waits at most ``join_timeout`` seconds for a tick in progress. It may be called before ``start`` and twice.
    The owner of a thread that must write something before the first or after the last tick does that around ``start`` and ``stop``.
    """

    def __init__(self, tick: Callable[[], Any], interval_s: float, name: str, *, stop_when: Callable[[], bool] | None = None, join_timeout: float = 5.0) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be positive, got {interval_s!r}")
        self._tick, self._interval_s, self._stop_when, self._join_timeout = tick, interval_s, stop_when, join_timeout
        self._halt = threading.Event()  # its own, so that ``stop_when`` can stay a request the next job of the process does not inherit
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=self._join_timeout)

    def __enter__(self) -> PeriodicWorker:
        self.start()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None) -> None:
        self.stop()

    def _loop(self) -> None:
        while not self._halt.wait(self._interval_s) and not (self._stop_when is not None and self._stop_when()):
            try:
                self._tick()
            except Exception:  # noqa: BLE001 -- see the class: one bad tick must not end the timer
                logger.exception("%s: a tick failed", self._thread.name)
