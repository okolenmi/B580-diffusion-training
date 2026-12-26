"""End-to-end tests -- the whole stack over raw ASGI (temp database,
real wiring from ``bootstrap.build_container``, fakes only where a
temp directory is not required).

Run directly: python backend/tests/test_api.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.bootstrap import Container, build_container
from backend.config import Settings
from backend.presentation.app import create_app
from backend.domain.events import GraphExecutionFinished
from backend.tests.support import (
    sse_request,
    asgi_request,
    check,
    finish,
)


def _build(tmp: str) -> tuple[Container, object]:
    settings = Settings(project_root=Path(tmp), db_path=Path(tmp) / "backend.db")
    container = build_container(settings)
    return container, create_app(container.services)


def test_health() -> None:
    print("\n== GET /api/v1/health ==")
    with tempfile.TemporaryDirectory() as tmp:
        _, app = _build(tmp)
        status, _, body = asgi_request(app, "/api/v1/health")
        check(status == 200, f"status 200 (got {status})")
        check(
            isinstance(body, dict)
            and body.get("status") == "ok"
            and str(body.get("version", "")).startswith("0."),
            f"health payload {body!r}",
        )
        check(body["interpreter"] == sys.executable and body["python"] and body["started_at"], "health names the interpreter the server really runs in")


def test_sse_stream() -> None:
    print("\n== GET /api/v1/events (SSE end-to-end) ==")
    with tempfile.TemporaryDirectory() as tmp:
        container, app = _build(tmp)

        published = []

        def until(body: bytes) -> bool:
            if b"stream_opened" in body and not published:  # the first frame is out, so the bus subscription exists
                published.append(True)
                container.services.event_bus.publish(GraphExecutionFinished(execution_id=1, nodes=5))
            return b"graph_execution_finished" in body

        start, body = sse_request(app, "/api/v1/events", until)
        headers = {k.decode().lower(): v.decode() for k, v in start.get("headers", [])}

        check(start.get("status") == 200, f"stream status 200 (got {start.get('status')})")
        check(
            headers.get("content-type", "").startswith("text/event-stream"),
            f"content-type {headers.get('content-type')!r}",
        )
        check(
            headers.get("cache-control") == "no-cache",
            "stream tells proxies not to cache",
        )
        check(b"stream_opened" in body, "first frame is stream_opened")
        check(
            b"graph_execution_finished" in body and b'"execution_id": 1' in body,
            "published event arrived as a data frame",
        )


def test_request_guard() -> None:
    # docs 07 F-06: no auth is a documented decision, but DNS rebinding
    # and cross-site writes are not something "bound to loopback" already
    # prevents -- a browser will happily send both.
    print("\n== Host / Origin guard (rebinding + cross-site writes) ==")
    with tempfile.TemporaryDirectory() as tmp:
        _, app = _build(tmp)

        status, _, body = asgi_request(
            app, "/api/v1/health", extra_headers={"host": "evil.example"}
        )
        check(
            status == 403 and body["error"]["code"] == "forbidden_host",
            f"a foreign Host is refused (got {status} {body!r})",
        )
        status, _, body = asgi_request(
            app, "/api/v1/health", extra_headers={"host": "127.0.0.1:8766"}
        )
        check(status == 200, f"our own host with a port is fine (got {status})")
        status, _, body = asgi_request(app, "/api/v1/health")
        check(status == 200, f"localhost is fine (got {status})")

        # Cross-site write: refused, whatever the body was going to be.
        status, _, body = asgi_request(
            app, "/api/v1/graphs/library/missing", method="DELETE",
            extra_headers={"origin": "http://evil.example"},
        )
        check(
            status == 403 and body["error"]["code"] == "forbidden_origin",
            f"a cross-site POST is refused (got {status} {body!r})",
        )

        # Same-origin write: allowed (this is what the frontend does).
        status, _, body = asgi_request(
            app, "/api/v1/graphs/library/missing", method="DELETE",
            extra_headers={"origin": "http://localhost"},
        )
        check(
            status == 404 and body["error"]["code"] == "graph_not_found",
            f"a same-origin write reaches the handler (got {status} {body!r})",
        )

        # Reads stay open: a cross-origin GET changes nothing.
        status, _, body = asgi_request(
            app, "/api/v1/health", extra_headers={"origin": "http://evil.example"}
        )
        check(status == 200, f"cross-origin reads are allowed (got {status})")

        # No Origin at all is not a browser cross-site request.
        status, _, body = asgi_request(
            app, "/api/v1/graphs/library/missing", method="DELETE",
        )
        check(
            status == 404,
            f"a request without Origin is not blocked (got {status})",
        )


def main() -> None:
    test_health()
    test_request_guard()
    test_sse_stream()
    finish()


if __name__ == "__main__":
    main()
