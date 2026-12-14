"""Frontend serving tests -- page routes + /ui asset mount (M6--M8).

Pins register_frontend's contract: pages serve when ``static_dir`` is
given, every asset the shipped pages reference resolves, the mount
can never shadow the API's error envelope (02-api-reference.md section 1),
and page/asset responses carry ``Cache-Control: no-cache`` so a plain
reload never serves stale JS (port of server/main.py's fix).

Run directly: python backend/tests/test_pages.py
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.bootstrap import build_container
from backend.config import Settings
from backend.presentation.app import create_app
from backend.tests.support import asgi_request, check, finish

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"

_PAGE_REF = re.compile(r"""(?:src|href)="(/ui/[^"#?]+)\"""")
_IMPORT = re.compile(r"""(?:from|import)\s*\(?\s*["'](\.{1,2}/[^"']+)["']""")


def page_assets() -> list[str]:
    """Every /ui asset a shipped page names, found in the HTML itself so a new page or script is covered without editing this file."""
    return sorted({ref for page in FRONTEND.glob("*.html") for ref in _PAGE_REF.findall(page.read_text(encoding="utf-8"))})


def missing_imports(entries: list[str]) -> list[str]:
    """Relative imports, followed from the page scripts, that name a file which is not there."""
    seen: set[Path] = set()
    missing: list[str] = []
    todo = [FRONTEND / entry.removeprefix("/ui/") for entry in entries if entry.endswith(".js")]
    while todo:
        path = todo.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for ref in _IMPORT.findall(path.read_text(encoding="utf-8")):
            target = (path.parent / ref).resolve()
            if target.is_file():
                todo.append(target)
            else:
                missing.append(f"{path.relative_to(FRONTEND)} -> {ref}")
    return missing


#: FastAPI's own documentation routes. They are GET routes on the app
#: with no HTML behind them, and they are part of FastAPI's public surface
#: rather than this app's, so they are named rather than pattern-matched.
_BUILTIN_PATHS = frozenset({"/docs", "/redoc", "/openapi.json",
                            "/docs/oauth2-redirect"})


def _page_routes(app) -> dict[str, str]:
    """``{route path: html stem}`` for the page routes ``register_frontend`` added.

    Derived from the live app so a route cannot be added, or removed, without
    this noticing -- which is the whole point, since the bug it exists for
    was a route outliving the file it served.
    """
    found: dict[str, str] = {}
    for route in app.routes:
        path = getattr(route, "path", "")
        # ``include_in_schema is False`` is the marker register_frontend
        # puts on exactly the page routes: API routes carry True, and the
        # static Mount has no such attribute. Skipping everything else also
        # keeps /ui from being read as a page called "ui".
        if getattr(route, "include_in_schema", None) is not False:
            continue
        if path in _BUILTIN_PATHS or path.startswith("/api"):
            continue
        segments = [s for s in path.strip("/").split("/") if s and "{" not in s]
        found[path] = segments[-1] if segments else "index"
    return found


def _container(tmp: str):
    settings = Settings(project_root=Path(tmp), db_path=Path(tmp) / "backend.db")
    return build_container(settings)


def test_pages_and_assets() -> None:
    print("\n== pages + assets (create_app with static_dir) ==")
    check(FRONTEND.is_dir(), f"frontend directory exists ({FRONTEND})")
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(_container(tmp).services, static_dir=FRONTEND)

        status, headers, body = asgi_request(app, "/")
        check(
            status == 200 and isinstance(body, str) and "<title>" in body,
            f"/ serves the app shell (got {status})",
        )
        check(
            headers.get("content-type", "").startswith("text/html"),
            f"/ content-type html (got {headers.get('content-type')!r})",
        )

        status, _, body = asgi_request(app, "/monitor/mon-test")
        check(
            status == 200 and isinstance(body, str) and "mon-loss-chart" in body,
            f"/monitor/{id} serves the monitor page (got {status})",
        )

        status, _, body = asgi_request(app, "/graph")
        check(
            status == 200 and isinstance(body, str) and "g2-canvas" in body,
            f"/graph serves the editor page (got {status})",
        )

        status, _, body = asgi_request(app, "/datasets")
        check(
            status == 200 and isinstance(body, str) and "ds-title" in body,
            f"/datasets serves the dataset manager page (got {status})",
        )

        status, _, body = asgi_request(app, "/datasets/test2")
        check(
            status == 200 and isinstance(body, str) and "ds-title" in body,
            f"/datasets/{{name}} serves the same detail page (got {status})",
        )

        status, _, body = asgi_request(app, "/help")
        check(
            status == 200 and isinstance(body, str) and "<title>Help</title>" in body,
            f"/help serves the help page (got {status})",
        )

        status, _, body = asgi_request(app, "/settings")
        check(
            status == 200 and isinstance(body, str) and "<title>Settings</title>" in body,
            f"/settings serves the settings page (got {status})",
        )

        assets = page_assets()
        check(len(assets) >= 20, f"the pages name their assets ({len(assets)} found)")
        unserved = [a for a in assets if asgi_request(app, a)[0] != 200]
        check(not unserved, f"every asset a page names is served (not served: {unserved})")
        broken = missing_imports(assets)
        check(not broken, f"every module those scripts import exists (missing: {broken})")

        # The mount must not swallow API misses: same envelope as ever.
        status, _, body = asgi_request(app, "/api/v1/nope")
        check(
            status == 404 and isinstance(body, dict) and "error" in body,
            f"API miss keeps the JSON envelope with static mounted (got {body!r})",
        )


def test_every_page_route_has_a_file_behind_it() -> None:
    """No route may point at an HTML file that is not there (FileResponse would raise at send time and answer 500), and every HTML file has a route."""
    print("\n== every page route has a file, and every file has a route ==")
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(_container(tmp).services, static_dir=FRONTEND)

        # Static checks first, and they gate the requests below. A route
        # whose file is missing makes FileResponse raise *at send time*, so
        # requesting it crashes the file instead of failing a check -- which
        # is how the original 500 stayed invisible. Reported as a failed
        # check, the bug is legible; a traceback out of the test file is
        # not.
        #
        # A route's page is named by its last *non-parameter* segment, so
        # `/monitor/{monitor_id}` and `/datasets/{name}` both resolve to the
        # HTML for the segment before the id.
        page_routes = _page_routes(app)
        orphans = sorted(
            f"{path} -> {name}"
            for path, name in page_routes.items()
            if not (FRONTEND / f"{name}.html").is_file()
        )
        check(
            not orphans,
            f"every page route has an HTML file behind it (orphans: {orphans})",
        )

        on_disk = {p.stem for p in FRONTEND.glob("*.html")}
        unrouted = sorted(on_disk - set(page_routes.values()))
        check(
            not unrouted,
            f"every HTML file is reachable by some route (unrouted: {unrouted})",
        )

        if orphans:
            check(False, "page requests skipped: a route has no file, so "
                         "requesting it raises rather than answering")
            return

        served = ["/", "/graph", "/datasets", "/help", "/settings",
                  "/monitor/mon-test", "/datasets/anything"]
        for path in served:
            status, _, body = asgi_request(app, path)
            check(
                status == 200 and isinstance(body, str),
                f"{path} serves (got {status})",
            )

        # The retired route answers 404, not 500: a stale bookmark is a
        # missing page, and a 500 would read as a broken server.
        status, _, body = asgi_request(app, "/run/12")
        check(
            status == 404 and isinstance(body, dict) and "error" in body,
            f"/run/{{id}} is a plain 404 now its page is gone "
            f"(got {status} {body!r})",
        )


def test_no_static_dir_means_api_only() -> None:
    print("\n== without static_dir, / answers the API envelope ==")
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(_container(tmp).services)
        status, _, body = asgi_request(app, "/")
        check(
            status == 404 and isinstance(body, dict) and "error" in body,
            f"/ is a 404 envelope when no frontend is wired (got {status} {body!r})",
        )
        status, _, body = asgi_request(app, "/monitor/x")
        check(
            status == 404 and isinstance(body, dict) and "error" in body,
            f"monitor page 404s the same way (got {status})",
        )


def test_static_cache_headers() -> None:
    print("\n== pages + assets revalidate (Cache-Control: no-cache) ==")
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(_container(tmp).services, static_dir=FRONTEND)

        for path in ("/", "/graph", "/datasets",
                     "/help", "/settings", "/monitor/mon-test",
                     "/ui/css/style.css", "/ui/js/graph/app.js"):
            status, headers, _ = asgi_request(app, path)
            check(
                status == 200 and headers.get("cache-control") == "no-cache",
                f"{path} sends Cache-Control: no-cache "
                f"(got {status}, {headers.get('cache-control')!r})",
            )

        # /api keeps default semantics -- the monitor SSE stream lives there
        # and must not inherit asset caching headers.
        status, headers, _ = asgi_request(app, "/api/v1/health")
        check(
            status == 200 and "cache-control" not in headers,
            f"/api/v1/health has no Cache-Control override (got "
            f"{status}, {headers.get('cache-control')!r})",
        )


def main() -> None:
    test_pages_and_assets()
    test_no_static_dir_means_api_only()
    test_static_cache_headers()
    test_every_page_route_has_a_file_behind_it()
    finish()


main()
