"""MonitorBus port: live monitor-node telemetry, one stream per id, with replay.

``report`` and ``clear`` are called from any thread (a trainer's step loop) and never need the event loop; ``subscribe`` is called from a
running one and hands out a buffer with the stored history already in it, so a dashboard opened mid-run restores its chart.

Each id in a buffer starts with ``{"type": "connected"}`` ("drop what you hold for this id"), and its history follows at once: a page that
rebuilds on the first must get the second before it draws again.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..subscriber_buffer import SubscriberBuffer

#: A monitor id and one report as JSON object text.
MonitorFrame = tuple[str, str]


class MonitorBus(ABC):
    """Per-``monitor_id`` pub/sub with bounded history and replay."""

    @abstractmethod
    def report(self, monitor_id: str, data: dict) -> None:
        """Keep ``data`` in the id's history and hand it to the subscribers."""
        raise NotImplementedError

    @abstractmethod
    def clear(self, monitor_id: str) -> None:
        """Drop ``monitor_id``'s history and tell its subscribers to reset (``{"type": "clear"}``)."""
        raise NotImplementedError

    @abstractmethod
    def subscribe(self, monitor_ids: Sequence[str]) -> SubscriberBuffer[MonitorFrame]:
        """One buffer fed by all these ids, each id's opener and history first. Only from a running event loop."""
        raise NotImplementedError

    @abstractmethod
    def unsubscribe(self, buffer: SubscriberBuffer[MonitorFrame]) -> None:
        """Stop feeding ``buffer``; safe to repeat."""
        raise NotImplementedError
