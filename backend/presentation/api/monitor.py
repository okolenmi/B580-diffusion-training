"""Monitor stream endpoints: SSE of live monitor-node telemetry.

A stream carries what the monitor bus hands a subscriber: ``{"type": "connected"}``, the id's stored history, then live reports and
``{"type": "clear"}``. The multiplexed
route carries several ids over one connection, each frame enveloped as ``{"bus": id, "frame": {...}}``: browsers cap connections per host,
so one stream per id would starve ordinary requests.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from ...application.services import ApplicationServices
from .. import sse
from ..deps import get_services

router = APIRouter(tags=["monitor"])


def _enveloped(monitor_id: str, payload: str) -> str:
    return f'{{"bus": {json.dumps(monitor_id)}, "frame": {payload}}}'


async def _follow(
    services: ApplicationServices, monitor_ids: Sequence[str], wrap: Callable[[str, str], str]
) -> AsyncIterator[str]:
    with services.monitor.subscribe.open(monitor_ids) as buffer:
        async for chunk in sse.frames(buffer, lambda item: sse.frame(wrap(*item))):
            yield chunk


@router.get("/api/v1/monitor/stream")
async def monitor_stream_many(
    ids: list[str] = Query(..., min_length=1),
    services: ApplicationServices = Depends(get_services),
) -> StreamingResponse:
    """All requested monitor streams over one connection, frames enveloped by id."""
    return sse.response(_follow(services, list(dict.fromkeys(ids)), _enveloped))


@router.get("/api/v1/monitor/{monitor_id}/stream")
async def monitor_stream(
    monitor_id: str,
    services: ApplicationServices = Depends(get_services),
) -> StreamingResponse:
    """``text/event-stream`` of one ``monitor_id``'s reports."""
    return sse.response(_follow(services, [monitor_id], lambda _id, payload: payload))
