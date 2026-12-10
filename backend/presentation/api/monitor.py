"""Monitor stream endpoint -- SSE of live monitor-node telemetry.

Frame contract mirrors the legacy ``/api/nodegraph/monitor/{id}/stream``
byte for byte (pinned in ``03-migration-strategy.md`` section 4): a
``{"type": "connected"}`` opener, then the bus's pre-rendered frames
(history replay first, then live reports, plus ``{"type": "clear"}``
broadcasts). The page reads ``monitor_id`` from its own URL; nothing
server-side keys on it beyond the bus lookup.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from ...application.services import ApplicationServices
from ..deps import get_services

router = APIRouter(tags=["monitor"])

# Same header set as the legacy endpoint and the events stream: tell
# every intermediary not to buffer, because a mid-run dashboard opened
# behind a stale buffer sees nothing until it expires.
_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _payload(frame: str) -> str:
    """One bus frame (``data: {json}\\n\\n``) as its JSON payload text."""
    return frame.removeprefix("data:").strip()


@router.get("/api/v1/monitor/stream")
async def monitor_stream_many(
    ids: list[str] = Query(..., min_length=1),
    services: ApplicationServices = Depends(get_services),
) -> StreamingResponse:
    """All requested monitor buses over ONE connection, frames enveloped as ``{"bus": id, "frame": {...}}``.

    A page holds several streams at once (monitor sections, run following); browsers cap connections per
    host, so one SSE per bus starves ordinary requests. Each bus still gets its own ``connected`` opener
    and history replay, enveloped like its frames.
    """

    async def frames():
        merged: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        async with AsyncExitStack() as stack:
            pumps = []
            for monitor_id in dict.fromkeys(ids):
                stream = await stack.enter_async_context(services.monitor.subscribe.open(monitor_id))

                async def pump(monitor_id: str = monitor_id, stream=stream) -> None:
                    await merged.put((monitor_id, '{"type": "connected"}'))
                    async for frame in stream:
                        await merged.put((monitor_id, _payload(frame)))

                pumps.append(asyncio.create_task(pump()))
            try:
                while True:
                    monitor_id, payload = await merged.get()
                    chunk = [f"data: {json.dumps({'bus': monitor_id, 'frame': json.loads(payload)})}\n\n"]
                    # Drain what is already queued (a replay burst) into one send: per-frame sends to a
                    # client that has just gone away flood the log with socket.send exceptions.
                    while len(chunk) < 128:
                        try:
                            monitor_id, payload = merged.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        chunk.append(f"data: {json.dumps({'bus': monitor_id, 'frame': json.loads(payload)})}\n\n")
                    yield "".join(chunk)
            finally:
                for pump_task in pumps:
                    pump_task.cancel()

    return StreamingResponse(frames(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.get("/api/v1/monitor/{monitor_id}/stream")
async def monitor_stream(
    monitor_id: str,
    request: Request,
    services: ApplicationServices = Depends(get_services),
) -> StreamingResponse:
    """``text/event-stream`` of one ``monitor_id``'s raw step reports.

    ``subscribe`` replays history before returning, so the first frames
    after the opener restore a chart that has been running all along.
    """

    async def frames():
        async with services.monitor.subscribe.open(monitor_id) as stream:
            yield 'data: {"type": "connected"}\n\n'
            async for frame in stream:
                # Blocks until a frame or cancellation; a client
                # disconnect cancels this task, which runs the finally.
                yield frame

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
