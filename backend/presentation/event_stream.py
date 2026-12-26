"""The domain-event stream behind ``GET /api/v1/events`` (docs/contracts/event-stream.md).

Bus handlers run on the publisher's thread, so each event is hopped onto the server's loop before it reaches the client's buffer.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from datetime import UTC, datetime

from fastapi import Request
from fastapi.responses import StreamingResponse

from ..application.event_delivery import is_lifecycle
from ..application.limits import SSE_QUEUE_MAX
from ..application.ports.event_bus import EventBus, EventCursor, Sequenced
from ..application.subscriber_buffer import SubscriberBuffer
from ..domain.events import DomainEvent
from ..json_safe import sanitize, strict_dumps
from . import sse

logger = logging.getLogger(__name__)


def serialize_event(event: DomainEvent, seq: int | None = None) -> str:
    """JSON payload of one event: ``seq``, ``type``, ``occurred_at`` and its fields; a non-finite float is ``null`` and named in
    ``nonfinite``."""
    payload: dict = {} if seq is None else {"seq": seq}
    payload.update({"type": event.event_type, "occurred_at": event.occurred_at.isoformat()})
    payload.update({key: value for key, value in asdict(event).items() if key != "occurred_at"})
    return strict_dumps(sanitize(payload))


def _last_event_id(request: Request) -> EventCursor | None:
    """The cursor ``EventSource`` sends on reconnecting; ``None`` if there is none or it is not one of ours."""
    raw = request.headers.get("last-event-id")
    if raw is None:
        return None
    cursor = EventCursor.parse(raw)
    if cursor is None:
        logger.info("ignoring unusable Last-Event-ID %r", raw)
    return cursor


async def event_stream(bus: EventBus, request: Request) -> StreamingResponse:
    """One client's stream: what it missed, then live.

    Subscribe first, then replay: the other order loses an event published in between. In this order it arrives twice, and the live path
    skips what the replay already covered.
    """
    loop = asyncio.get_running_loop()
    buffer: SubscriberBuffer[tuple[int, str]] = SubscriberBuffer(SSE_QUEUE_MAX)
    last_seen = _last_event_id(request)

    def on_event(sequenced: Sequenced) -> None:
        item = (sequenced.seq, serialize_event(sequenced.event, sequenced.seq))
        loop.call_soon_threadsafe(buffer.put, item, int(is_lifecycle(sequenced.event_type)))

    subscription = bus.subscribe(on_event)
    replay = bus.replay_since(last_seen)
    # How far the client will have read after the replay. A cursor of another process says nothing about this stream.
    known = last_seen.seq if last_seen is not None and last_seen.epoch == bus.epoch else 0
    replayed_through = max((item.seq for item in replay.events), default=known)

    def framed(seq: int, payload: str) -> str:
        return sse.frame(payload, EventCursor(bus.epoch, seq).wire())

    async def generate() -> AsyncIterator[str]:
        try:
            yield sse.frame(strict_dumps({
                "type": "stream_opened",
                "occurred_at": datetime.now(UTC).isoformat(),
                # "Refetch the source of truth": nothing usable was sent, or the ring cannot cover the gap.
                "resync_required": last_seen is None or not replay.complete,
                "replayed_through": replayed_through or None,
            }))
            for missed in replay.events:
                yield framed(missed.seq, serialize_event(missed.event, missed.seq))
            async for chunk in sse.frames(buffer, lambda item: "" if item[0] <= replayed_through else framed(*item)):
                yield chunk
        finally:
            subscription.close()
            if buffer.dropped:
                logger.info("SSE client gone; dropped %d event(s) it was too slow for", buffer.dropped.total())

    return sse.response(generate())
