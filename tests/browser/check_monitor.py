"""The standalone /monitor page: the window controls (last N, freeze, slider) over a stream of step reports, and a new run clearing the page.
The stream is replaced by a fake ``EventSource`` the check feeds by hand, so no run is needed; the server only serves the page.

    python -m tests.browser.check_monitor
"""

from __future__ import annotations

from tests.support import check
from .server import TestServer
from .session import Chromium

FAKE_STREAM = """
window.__stream = null;
window.EventSource = class {
  constructor() { window.__stream = this; setTimeout(() => this.onopen && this.onopen(), 0); }
  close() {}
};
window.__feed = (frame) => window.__stream.onmessage({ data: JSON.stringify(frame) });
window.__feedSteps = (first, last) => { for (let s = first; s <= last; s++) window.__feed({ step: s, loss: 1 / (1 + s), t: 1000 + s }); };
"""


def window_text(page) -> str:
    return page.text("#mon-window")


def feed(page, first: int, last: int) -> None:
    page.page.evaluate("([a, b]) => window.__feedSteps(a, b)", [first, last])


def window_controls(server, browser):
    page = browser.new_page()
    page.page.add_init_script(FAKE_STREAM)
    page.goto("/monitor/browser-check")
    slider, freeze = page.page.locator("#mon-slider"), page.page.locator("#mon-freeze")
    check(window_text(page) == "steps —" and slider.is_disabled(), "an empty page reads 'steps' with a dead slider")

    feed(page, 1, 300)
    check(window_text(page) == "steps 1–300", f"All shows every step ({window_text(page)})")
    check(slider.is_disabled(), "the slider is off while the window is All")

    page.page.click("#mon-count-100")
    check(window_text(page) == "steps 201–300" and slider.input_value() == "200", f"100 follows the newest hundred ({window_text(page)}, slider {slider.input_value()})")
    feed(page, 301, 310)
    check(window_text(page) == "steps 211–310", f"the window moves with new steps ({window_text(page)})")

    freeze.click()
    check(freeze.inner_text() == "Resume", "Freeze turns into Resume")
    feed(page, 311, 330)
    check(window_text(page) == "steps 211–310 / 330", f"a held window keeps its place and says newer steps exist ({window_text(page)})")
    page.page.click("#mon-count-250")
    check(window_text(page) == "steps 61–310 / 330", f"widening a held window keeps its end ({window_text(page)})")

    page.page.click("#mon-count-100")
    slider.fill("0")
    check(window_text(page).startswith("steps 1–"), f"the slider pans back through history ({window_text(page)})")
    slider.fill(slider.get_attribute("max"))
    check(freeze.inner_text() == "Freeze" and window_text(page) == "steps 231–330", f"the slider's far end returns to following ({window_text(page)}, {freeze.inner_text()})")


def new_run_starts_over(server, browser):
    page = browser.new_page()
    page.page.add_init_script(FAKE_STREAM)
    page.goto("/monitor/browser-check")
    feed(page, 1, 120)
    page.page.click("#mon-count-50")
    page.page.click("#mon-freeze")
    page.page.evaluate("() => window.__feed({ type: 'clear' })")
    check(window_text(page) == "steps —" and page.text("#mon-freeze") == "Freeze", f"a clear empties the window and follows again ({window_text(page)}, {page.text('#mon-freeze')})")
    feed(page, 1, 80)
    check(window_text(page) == "steps 31–80", f"the chosen count survives the new run ({window_text(page)})")


def main() -> None:
    with TestServer() as server, Chromium(server.url) as browser:
        for part in (window_controls, new_run_starts_over):
            print(f"\n{part.__name__}")
            try:
                part(server, browser)
            except Exception as error:  # noqa: BLE001
                check(False, f"{part.__name__} stopped: {type(error).__name__}: {str(error)[:300]}")
        problems = browser.problems()
        print()
        check(not problems, "no script errors on the page" + (f": {problems[:4]}" if problems else ""))


if __name__ == "__main__":
    from tests.support import finish
    main()
    finish()
