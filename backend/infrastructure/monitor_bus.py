"""SharedMonitorBus: one monitor bus per server process, shared by the graph runtime and the SSE endpoint.

No module-level instance: the composition root creates one, and tests make their own.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import defaultdict, deque
from collections.abc import Sequence

from ..application.limits import MONITOR_BACKLOG, MONITOR_HISTORY
from ..application.ports.monitor_bus import MonitorBus as MonitorBusPort
from ..application.ports.monitor_bus import MonitorFrame
from ..application.subscriber_buffer import SubscriberBuffer
from ..json_safe import sanitize

logger = logging.getLogger(__name__)

# Ranks in a subscriber's buffer: a chart survives a gap between step reports, so they go first; everything else says that something changed.
_STEP_REPORT = 0
_CHANGE = 1

_CONNECTED = json.dumps({"type": "connected"})


class SharedMonitorBus(MonitorBusPort):
    def __init__(self) -> None:
        #: Per id, the reports as ``(JSON text, rank)``.
        self._history: dict[str, deque[tuple[str, int]]] = defaultdict(lambda: deque(maxlen=MONITOR_HISTORY))
        self._subscribers: dict[str, list[SubscriberBuffer[MonitorFrame]]] = defaultdict(list)
        # Keeps "in the history" and "handed to subscribers" one step, so a new subscriber gets every report exactly once.
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        #: Exception types already logged, so a stream broken in a loop says it once, not once per report.
        self._warned: set[type] = set()

    def report(self, monitor_id: str, data: dict) -> None:
        """Safe from any thread; does not raise into the training step. A report that will not serialize is dropped, not replaced: a
        substitute would be a number nobody measured."""
        data = sanitize(data)  # a diverged loss would otherwise be a bare NaN, which no browser parses
        try:
            payload = json.dumps(data)
        except (TypeError, ValueError) as exc:
            if type(exc) not in self._warned:
                self._warned.add(type(exc))
                logger.warning("monitor bus: dropping an unserializable report (%s: %s); more of this kind will be dropped silently",
                               type(exc).__name__, exc)
            return
        rank = _STEP_REPORT if "step" in data else _CHANGE
        with self._lock:
            self._history[monitor_id].append((payload, rank))
            self._publish(monitor_id, payload, rank)

    def clear(self, monitor_id: str) -> None:
        """A monitor id outlives any one run: without this the old run's history is replayed ahead of the new one's, on the same axis."""
        with self._lock:
            self._history.pop(monitor_id, None)
            self._publish(monitor_id, json.dumps({"type": "clear"}), _CHANGE)

    def subscribe(self, monitor_ids: Sequence[str]) -> SubscriberBuffer[MonitorFrame]:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        with self._lock:
            replay = [((monitor_id, payload), rank)
                      for monitor_id in monitor_ids
                      for payload, rank in ((_CONNECTED, _CHANGE), *self._history.get(monitor_id, ()))]
            # The backlog comes on top of the replay, which has to fit whole.
            buffer: SubscriberBuffer[MonitorFrame] = SubscriberBuffer(len(replay) + MONITOR_BACKLOG)
            for frame, rank in replay:
                buffer.put(frame, rank)
            for monitor_id in monitor_ids:
                self._subscribers[monitor_id].append(buffer)
        return buffer

    def unsubscribe(self, buffer: SubscriberBuffer[MonitorFrame]) -> None:
        with self._lock:
            for monitor_id, subscribers in list(self._subscribers.items()):
                if buffer in subscribers:
                    subscribers.remove(buffer)
                if not subscribers:
                    del self._subscribers[monitor_id]

    def _publish(self, monitor_id: str, payload: str, rank: int) -> None:
        """Under the lock. Without a loop nothing has subscribed yet, and the history keeps the report for later."""
        if self._loop is None:
            return
        for buffer in self._subscribers.get(monitor_id, ()):
            self._loop.call_soon_threadsafe(buffer.put, (monitor_id, payload), rank)
