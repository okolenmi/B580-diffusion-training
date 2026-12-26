"""Server-Sent Events over HTTP: the framing, the headers and the loop that empties a subscriber's buffer.

Both live streams are built on it: domain events (``event_stream``) and monitor telemetry (``api/monitor``).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

from fastapi.responses import StreamingResponse

from ..application.limits import SSE_HEARTBEAT_SECONDS
from ..application.subscriber_buffer import SubscriberBuffer

#: A comment line: keeps proxies from closing an idle stream and lets the server notice a client that has gone.
PING = ": ping\n\n"
#: Frames sent at once at most. What is already queued goes out together, so a replay is not one send per frame.
BURST = 128
_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # a proxy holding the stream back would leave a dashboard empty
}


def frame(payload: str, event_id: str | None = None) -> str:
    """One SSE frame around a JSON payload; ``event_id`` is what ``EventSource`` sends back as ``Last-Event-ID``."""
    return f"data: {payload}\n\n" if event_id is None else f"id: {event_id}\ndata: {payload}\n\n"


async def frames[T](buffer: SubscriberBuffer[T], render: Callable[[T], str]) -> AsyncIterator[str]:
    """The buffer's items as they arrive, each rendered to a frame ("" skips it), and a ping while nothing does. Ends only by
    cancellation, when the client disconnects."""
    while True:
        try:
            async with asyncio.timeout(SSE_HEARTBEAT_SECONDS):
                batch = await buffer.take(BURST)
        except TimeoutError:
            yield PING
            continue
        if text := "".join(map(render, batch)):
            yield text


def response(body: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(body, media_type="text/event-stream", headers=_HEADERS)
