"""Monitor stream tests -- the SSE contract for one monitor_id (M6).

Verifies the pinned frame sequence from
``archive/old-documentation/design/backend/03-migration-strategy.md`` section 4 end to end
against the real composition root: opener, history replay, live
reports, clear broadcast, clean shutdown on disconnect -- plus the
guarantee that page routes never shadow the API's error envelope.

Run directly: python backend/tests/test_api_monitor.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.limits import MONITOR_BACKLOG
from backend.bootstrap import Container, build_container
from backend.config import Settings
from backend.presentation.app import create_app
from backend.tests.support import asgi_request, check, finish, sse_request


def _build(tmp: str) -> tuple[Container, object]:
    settings = Settings(project_root=Path(tmp), db_path=Path(tmp) / "backend.db")
    container = build_container(settings)
    return container, create_app(container.services)


def test_monitor_stream() -> None:
    print("\n== GET /api/v1/monitor/{id}/stream (SSE end-to-end) ==")
    with tempfile.TemporaryDirectory() as tmp:
        container, app = _build(tmp)
        bus = container.monitor_bus
        # History exists before anyone connects: a dashboard opened mid-run must get the run so far, not just future frames.
        bus.report("mon-e2e", {"step": 1, "loss": 0.5})
        stage = {"n": 0}  # 0 wait for the opener -> 1 live report sent -> 2 clear sent

        first: list[bytes] = []

        def react(body: bytes) -> bool:
            first.append(body)
            if stage["n"] == 0 and b'"connected"' in body:
                stage["n"] = 1
                bus.report("mon-e2e", {"step": 2, "loss": 0.4})  # the opener is out, so the subscription exists
            elif stage["n"] == 1 and b'"loss": 0.4' in body:
                stage["n"] = 2
                bus.clear("mon-e2e")
            return stage["n"] == 2 and b'"clear"' in body

        start, body = sse_request(app, "/api/v1/monitor/mon-e2e/stream", react)
        headers = {k.decode().lower(): v.decode() for k, v in start.get("headers", [])}

        check(start.get("status") == 200, f"status 200 (got {start.get('status')})")
        check(headers.get("content-type", "").startswith("text/event-stream"), f"content-type {headers.get('content-type')!r}")
        check(headers.get("cache-control") == "no-cache", "no-cache headers")
        check(headers.get("x-accel-buffering") == "no", "intermediary buffering disabled")
        check(body.startswith(b'data: {"type": "connected"}'), "opener frame first")
        check(b'"step": 1' in body, "pre-connect history replayed")
        check(body.index(b'"step": 1') > body.index(b'"connected"'), "replay follows the opener")
        check(b'"step": 1' in first[0], "and in the same send, so a page never shows the emptied state between them")
        check(b'"step": 2' in body, "live report arrived")
        check(b'"type": "clear"' in body, "clear frame broadcast")
        # Returning from sse_request at all is the last check: the stream shut down on disconnect without a deadlock.


def test_api_miss_keeps_error_envelope() -> None:
    print("\n== pages never shadow the API error envelope ==")
    with tempfile.TemporaryDirectory() as tmp:
        _, app = _build(tmp)
        # No static_dir wired: page paths must still answer with the
        # JSON envelope, never static 404 HTML.
        status, _, body = asgi_request(app, "/")
        check(
            status == 404 and isinstance(body, dict) and "error" in body,
            f"/ answers 404 in the error envelope (got {status} {body!r})",
        )
        status, _, body = asgi_request(app, "/api/v1/nope")
        check(
            status == 404 and isinstance(body, dict) and "error" in body,
            f"unknown API route stays in the envelope (got {status} {body!r})",
        )


def test_subscriber_backlog_is_bounded() -> None:
    # A subscriber that stops consuming must not grow the process's memory: step reports are dropped oldest-first, changes are kept.
    print("\n== monitor bus: a stalled subscriber's backlog stays bounded ==")
    with tempfile.TemporaryDirectory() as tmp:
        container, _ = _build(tmp)
        bus = container.monitor_bus

        async def scenario() -> None:
            buffer = bus.subscribe(["mon-bound", "mon-other"])
            bus.clear("mon-other")
            for step in range(1, 1500):
                bus.report("mon-bound", {"step": step, "loss": 0.5})
            await asyncio.sleep(0)  # let the loop-drained callbacks land
            check(len(buffer) == MONITOR_BACKLOG + 2, f"the backlog is capped, for all the ids together, on top of the two openers replayed (got {len(buffer)} frames)")
            frames = await buffer.take(len(buffer))
            check(("mon-other", '{"type": "clear"}') in frames, "the change survived the overflow")
            check('"step": 1499' in frames[-1][1], "the newest report is still in there")
            check(not any('"step": 1,' in text for _, text in frames), "and the oldest ones are what got dropped")
            bus.unsubscribe(buffer)
            bus.report("mon-bound", {"step": 1500})
            await asyncio.sleep(0)
            check(len(buffer) == 0, "nothing arrives once unsubscribed")

        asyncio.run(scenario())


def test_monitor_stream_many() -> None:
    print("\n== GET /api/v1/monitor/stream?ids=... (multiplexed buses, one connection) ==")
    with tempfile.TemporaryDirectory() as tmp:
        container, app = _build(tmp)
        bus = container.monitor_bus
        bus.report("mon-a", {"step": 1, "loss": 0.5})
        bus.report("mon-b", {"step": 3, "loss": 0.9})
        sent = {"live": False}

        def react(body: bytes) -> bool:
            if not sent["live"] and b'"bus": "mon-a"' in body and b'"bus": "mon-b"' in body:
                sent["live"] = True
                bus.report("mon-b", {"step": 4, "loss": 0.8})  # both histories are in: a live report arrives enveloped under its own id
            return b'"step": 4' in body

        _, body = sse_request(app, "/api/v1/monitor/stream", react, query=b"ids=mon-a&ids=mon-b")
        check(b'"bus": "mon-a"' in body and b'"step": 1' in body, "mon-a history enveloped under its bus id")
        check(b'"bus": "mon-b"' in body and b'"step": 3' in body, "mon-b history enveloped under its bus id")
        check(b'"bus": "mon-b"' in body and body.index(b'"step": 4') > body.index(b'"step": 3'), "live mon-b report follows its history")
        check(body.count(b'"connected"') == 2, "one connected opener per bus")
        kinds = [(frame["bus"], frame["frame"].get("type", "report")) for frame in map(json.loads, body.decode().removeprefix("data: ").split("\n\ndata: "))]
        check(kinds[:4] == [("mon-a", "connected"), ("mon-a", "report"), ("mon-b", "connected"), ("mon-b", "report")],
              f"each opener is followed by its own history, so a page rebuilds one bus at a time (got {kinds[:4]})")


def main() -> None:
    test_monitor_stream()
    test_monitor_stream_many()
    test_api_miss_keeps_error_envelope()
    test_subscriber_backlog_is_bounded()
    finish()


if __name__ == "__main__":
    main()
