"""EventPublisher -- "publish what this aggregate decided".

Entities buffer their domain events until a writer drains them exactly once; only the writer that won the status
compare-and-swap may do so (``lifecycle_writer``).
"""

from __future__ import annotations

from typing import Protocol

from .ports.event_bus import EventBus
from ..domain.events import DomainEvent


class EventSource(Protocol):
    """Anything that buffers domain events until a writer drains them."""

    def collect_events(self) -> list[DomainEvent]: ...


class EventPublisher:
    def __init__(self, *, events: EventBus) -> None:
        self._events = events

    def emit(self, event: DomainEvent) -> None:
        """Publish one event that is not buffered on an aggregate.

        Telemetry is the case: progress events are produced by the
        supervisor, not by an entity transition, so there is no buffer to
        drain.
        """
        self._events.publish(event)

    def publish(self, source: EventSource) -> int:
        """Drain and publish; returns how many events went out."""
        count = 0
        for event in source.collect_events():
            self._events.publish(event)
            count += 1
        return count
