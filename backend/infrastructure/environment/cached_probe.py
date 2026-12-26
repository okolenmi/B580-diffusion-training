"""A cache in front of a device probe, so a web request never triggers a torch import of its own."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ...application.limits import DEVICE_REFRESH_MIN_SECONDS, READINESS_CACHE_SECONDS
from ...application.ports.environment import DeviceProbe, DeviceReport, DeviceSurvey

_BUSY = ("a training run is using the graphics card, so it was not asked -- starting a probe here would take memory from the run. "
         "This is a deliberate choice, not a missing card.")


@dataclass(slots=True)
class CachedDeviceProbe(DeviceProbe):
    """Single-flight and cached, so one torch import answers many requests.

    A probe imports torch and initialises the accelerator, and the routes that ask are plain GETs that any web page the user has open can
    trigger: unbounded, they would compete for VRAM with whatever is using the card. The lock is what stops simultaneous requests becoming
    simultaneous processes; the time limit is what stops the next one becoming another.

    While a run is active (``is_busy``) no probe is started, and the answer says so instead of looking like a missing card.

    Time is monotonic, not the injected ``Clock``: a limit must not be moved by a wall-clock jump. ``now`` is injectable for tests.
    """

    inner: DeviceProbe
    ttl: float = READINESS_CACHE_SECONDS
    refresh_floor: float = DEVICE_REFRESH_MIN_SECONDS
    is_busy: Callable[[], bool] = lambda: False
    now: Callable[[], float] = time.monotonic

    _condition: threading.Condition = field(default_factory=threading.Condition, repr=False)
    #: (taken_at, survey)
    _cache: tuple[float, DeviceSurvey] | None = field(default=None, repr=False)
    _probing: bool = field(default=False, repr=False)
    #: When a refresh was last granted: the floor bounds how often the user may insist, not how old the answer is.
    _last_refresh_at: float | None = field(default=None, repr=False)
    #: Counted so a test can assert a probe did or did not happen.
    probes_run: int = field(default=0, repr=False)

    def _fresh(self) -> DeviceSurvey | None:
        if self._cache is None or self.now() - self._cache[0] >= self.ttl:
            return None
        return self._cache[1]

    def survey(self) -> DeviceSurvey:
        with self._condition:
            while (cached := self._fresh()) is None and self._probing:
                self._condition.wait(timeout=self.ttl + 5.0)
            if cached is not None:
                return cached
            if self.is_busy():
                return DeviceSurvey(DeviceReport(present=False, reason=_BUSY), reason=_BUSY)
            self._probing = True
        result = None
        try:
            result = self.inner.survey()
            return result
        finally:
            with self._condition:
                self._probing = False
                self.probes_run += 1
                if result is not None:
                    self._cache = (self.now(), result)
                self._condition.notify_all()

    def invalidate(self) -> bool:
        """Drop the cache and probe now, unless a refresh was granted less than ``refresh_floor`` ago. Returns whether it did."""
        with self._condition:
            now = self.now()
            if self._last_refresh_at is not None and now - self._last_refresh_at < self.refresh_floor:
                return False
            self._last_refresh_at = now
            self._cache = None
        self.survey()
        return True
