"""SubscribeMonitor: follow monitor streams for as long as a client listens."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from ..ports.monitor_bus import MonitorBus, MonitorFrame
from ..subscriber_buffer import SubscriberBuffer


class SubscribeMonitor:
    def __init__(self, *, bus: MonitorBus) -> None:
        self._bus = bus

    @contextmanager
    def open(self, monitor_ids: Sequence[str]) -> Iterator[SubscriberBuffer[MonitorFrame]]:
        """The buffer of these streams for the duration of the block; always unsubscribed after it."""
        buffer = self._bus.subscribe(monitor_ids)
        try:
            yield buffer
        finally:
            self._bus.unsubscribe(buffer)
