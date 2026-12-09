"""The XYPlot of the pictures views (lib/xy_plot.js) in a real browser, on cells that are plain boxes: headers that stay in view, a plot that follows the newest row
until the person scrolls away, rows that are drawn once, and a prompt header that is one line with its whole text on hover.

    python -m tests.browser.check_xy
"""

from __future__ import annotations

from tests.support import check
from .server import TestServer
from .session import Chromium

MOUNT = """async () => {
  const { XYPlot } = await import("/ui/js/lib/xy_plot.js");
  const css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = "/ui/css/board.css";
  document.head.append(css);
  await new Promise((done) => { css.onload = done; });
  const host = document.createElement("div");
  host.id = "xy-host";
  host.className = "bd-compare";
  host.style.cssText = "width:420px;height:300px;--xy-max:300px;margin:20px";
  document.body.prepend(host);
  const cell = (item) => { const d = document.createElement("div"); d.className = "box"; d.style.cssText = "height:120px;background:#68c"; d.dataset.id = item; return d; };
  const plot = new XYPlot({ cell });
  host.append(plot.el);
  window.plot = plot;
  window.model = (rows) => ({
    columns: [{ key: "a", label: "a very long prompt about a red fox sitting in a snowy field at dawn · seed 1", title: "FULL: a very long prompt about a red fox" },
              { key: "b", label: "a cat · seed 1" }, { key: "c", label: "a dog · seed 1" }],
    rows: Array.from({ length: rows }, (_, i) => ({ key: String(i * 250), label: `step ${i * 250}`, cells: [`a${i}`, `b${i}`, `c${i}`] })),
  });
  plot.update(window.model(3));
}"""


def plot_behaviour(browser):
    page = browser.new_page()
    page.goto("/", settle_ms=500)
    tab = page.page
    tab.evaluate(MOUNT)
    scroll = "document.querySelector('#xy-host .xy-plot')"
    first = tab.evaluate("document.querySelector('.box').dataset.id")
    head = tab.evaluate("(() => { const h = document.querySelector('.xy-head-x'); return [h.title, h.getBoundingClientRect().height, getComputedStyle(h).whiteSpace]; })()")
    check(head[0].startswith("FULL") and head[1] < 30 and head[2] == "nowrap", f"a prompt header is one line and carries the whole prompt on hover ({head})")

    tab.evaluate("window.plot.update(window.model(8))")
    tab.wait_for_timeout(200)
    at_end = tab.evaluate(f"(() => {{ const s = {scroll}; return s.scrollTop + s.clientHeight >= s.scrollHeight - 4; }})()")
    check(at_end, "rows arriving move the plot to the newest")
    check(tab.evaluate("document.querySelector('.box').dataset.id") == first and tab.evaluate("document.querySelectorAll('.box').length") == 24, "older rows are kept, not drawn again")

    tab.evaluate(f"(() => {{ const s = {scroll}; s.scrollTop = 0; s.dispatchEvent(new Event('scroll')); }})()")
    tab.wait_for_timeout(100)
    tab.evaluate("window.plot.update(window.model(9))")
    tab.wait_for_timeout(200)
    check(tab.evaluate(f"{scroll}.scrollTop") < 5, "a plot scrolled away from the end stays where the person left it")
    tab.evaluate(f"(() => {{ const s = {scroll}; s.scrollTop = s.scrollHeight; s.dispatchEvent(new Event('scroll')); }})()")
    tab.wait_for_timeout(100)
    tab.evaluate("window.plot.update(window.model(10))")
    tab.wait_for_timeout(200)
    check(tab.evaluate(f"(() => {{ const s = {scroll}; return s.scrollTop + s.clientHeight >= s.scrollHeight - 4; }})()"), "and follows again once it is back at the end")

    tab.evaluate(f"(() => {{ const s = {scroll}; s.scrollTop = 400; s.scrollLeft = 150; }})()")
    tab.wait_for_timeout(100)
    seen = tab.evaluate(f"""(() => {{ const s = {scroll}, box = s.getBoundingClientRect();
      const x = document.querySelector('.xy-head-x').getBoundingClientRect(), y = document.querySelector('.xy-head-y').getBoundingClientRect();
      return [Math.abs(x.top - box.top) < 2, Math.abs(y.left - box.left) < 2]; }})()""")
    check(seen == [True, True], f"both headers stay in view while the plot is scrolled ({seen})")

    gone = tab.evaluate("""(async () => {
      const css = document.createElement("link"); css.rel = "stylesheet"; css.href = "/ui/css/graph.css"; document.head.append(css);
      await new Promise((done) => { css.onload = done; });
      const card = document.createElement("div"); card.className = "g2-preview";
      const note = document.createElement("div"); note.className = "bd-empty"; note.hidden = true; card.append(note); document.body.append(card);
      return getComputedStyle(note).display;
    })()""")
    check(gone == "none", f"the empty note of a card stays hidden once there are pictures ({gone})")

    tab.evaluate("window.plot.setHeaders({ x: false, y: true })")
    moved = tab.evaluate(f"(() => {{ const s = {scroll}, box = s.getBoundingClientRect(); return document.querySelector('.xy-head-x').getBoundingClientRect().top < box.top - 50; }})()")
    check(moved, "a plot made without active headers scrolls its prompts away")


def main() -> None:
    with TestServer() as server, Chromium(server.url) as browser:
        try:
            plot_behaviour(browser)
        except Exception as error:  # noqa: BLE001
            check(False, f"plot_behaviour stopped: {type(error).__name__}: {str(error)[:300]}")
        problems = [p for p in browser.problems() if not any(code in p for code in ("409", "422", "400 (Bad"))]
        check(not problems, "no script errors" + (f": {problems[:4]}" if problems else ""))


if __name__ == "__main__":
    from tests.support import finish
    main()
    finish()
