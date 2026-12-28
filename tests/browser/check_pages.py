"""The pages around the editor (TESTING 96, 102.2, 102.3): start page, Settings, Help, the dataset picture grid, and the console that opens on an error.
A real server and Chromium; the card is the fake one of the tiny profile, so only what does not depend on real hardware is judged here.

    python -m tests.browser.check_pages
"""

from __future__ import annotations

from tests.support import check
from . import fixtures
from .actions import open_app_graph, create_app
from .check_runs import executions, idle, stop_all
from .server import TestServer
from .session import Chromium

ROUTES = ("/", "/settings", "/help", "/datasets", "/apps", "/graph")


def every_page_loads(server, browser):
    page = browser.new_page()
    for route in ROUTES:
        before = len(page.problems)
        page.goto(route, settle_ms=900)
        check(len(page.problems) == before and len(page.text("body")) > 80, f"{route} loads without script or server errors ({page.problems[before:][:2]})")


def start_page(server, browser):
    page = browser.new_page()
    page.goto("/", settle_ms=1500)
    check(all(word in page.text("body") for word in ("SERVER", "GRAPHICS CARD", "PYTORCH", "NODE LIBRARY")), "four tiles are drawn")
    check("All modules loaded" in page.text("body"), "the node library tile says all modules loaded")
    check("1 of 5 done" in page.text("body") and "No runs yet" in page.text("body"), "Getting started counts what is missing (only the dataset exists); no runs are listed yet")
    check("12,000 MB in total" in page.text("body"), "the card memory panel shows the card's total")
    dataset = DATASET[0]
    (server.comfy / "models" / "checkpoints" / "stub.safetensors").write_bytes(b"x" * 64)
    page.goto("/", settle_ms=1500)
    check("2 of 5 done" in page.text("body"), f"a checkpoint and a dataset tick two steps ({[l for l in page.text('body').splitlines() if ' of 5' in l]})")
    server.api("POST", "/api/v1/graphs/run", {"graph": fixtures.lora_graph(server.home, dataset, steps=4, save_every=100, out="start-run"), "mode": "auto"})
    idle(server)
    page.goto("/", settle_ms=1500)
    body = page.text("body")
    check("No runs yet" not in body and "Recent runs" in body, "a finished run is listed under Recent runs")
    check("FINISHED" in body.upper(), "and carries its status")


def start_page_layout(server, browser):
    """The start page keeps a figure on one line and a button off the text it belongs to, at desktop and at phone width."""
    page = browser.new_page()
    page.goto("/", settle_ms=1500)
    wrapped = page.page.evaluate("[...document.querySelectorAll('.kv-tight .kv-value')].filter(e => e.getBoundingClientRect().height > 24).length")
    check(wrapped == 0, f"the card memory figures stay on one line ({wrapped} wrapped)")
    phone = browser.new_page(viewport={"width": 390, "height": 844})
    phone.goto("/", settle_ms=1500)
    row = phone.page.evaluate("""() => {
        const title = document.querySelector('.todo-item .todo-title').getBoundingClientRect();
        const button = document.querySelector('.todo-item > .btn').getBoundingClientRect();
        return {width: title.width, below: button.top >= title.bottom - 1};
    }""")
    check(row["width"] > 150 and row["below"], f"on a phone the Getting started title keeps its width and the button sits under it ({row})")


def settings_page(server, browser):
    page = browser.new_page()
    page.goto("/settings", settle_ms=1500)
    check("same environment" in page.text("body"), "Python environment: the server's own interpreter reads 'same environment'")
    page.page.locator("details summary").first.click()
    page.page.fill('input[aria-label="ComfyUI folder"]', str(server.home / "no" / "such" / "folder"))
    page.page.locator("button:visible", has_text="Save").first.click()
    page.page.wait_for_timeout(1200)
    bad = page.page.locator("input.is-bad")
    check(bad.count() == 1 and bad.first.get_attribute("aria-label") == "ComfyUI folder" and page.page.locator(".field-error:not([hidden])").count() == 1,
          "a refused folder is marked on its own field, and only that one")
    page.page.locator("button:visible:not([disabled])", has_text="Revert").first.click()
    wipe = page.page.locator("button", has_text="Delete run history")
    runs = [e for e in executions(server)]
    check(not wipe.is_disabled() or not runs, "Delete run history is available with finished runs")
    if runs:
        wipe.click()
        check("Really delete" in page.text("body"), "the first click only asks 'Really delete N runs?'")
        page.page.locator("button", has_text="Really delete").click()
        check(page.says("Deleted", 6000) and not executions(server), "the second click deletes the history")
    dataset = DATASET[0]
    server.api("POST", "/api/v1/graphs/run", {"graph": fixtures.lora_graph(server.home, dataset, steps=150, save_every=1000, out="long"), "mode": "auto"})
    server.wait_for("a running run", lambda: any(e.get("status") == "running" for e in executions(server)), 60)
    page.goto("/settings", settle_ms=1500)
    check(page.page.locator("button", has_text="Delete run history").is_disabled() and "still active" in page.text("body"), "Delete run history is disabled while a run is active")
    stop_all(server)


def help_page(server, browser):
    page = browser.new_page()
    page.goto("/help", settle_ms=1200)
    before = page.page.locator("#help-root *").count()
    page.page.fill("#help-search", "memory")
    page.page.wait_for_timeout(500)
    marks = page.page.locator("mark.help-hit").count()
    check(marks > 3 and "found" in page.text("#help-count"), f"searching 'memory' marks the matches in place ({marks} marks, '{page.text('#help-count')}')")
    check(page.page.locator("#help-root *").count() >= before, "nothing is removed from the page while searching")
    page.page.press("#help-search", "Enter")
    first = page.page.evaluate("() => document.querySelector('.is-current-hit')?.id || document.querySelector('.is-current-hit')?.textContent.slice(0, 30)")
    page.page.press("#help-search", "Enter")
    second = page.page.evaluate("() => document.querySelector('.is-current-hit')?.id || document.querySelector('.is-current-hit')?.textContent.slice(0, 30)")
    check(first and second and first != second, f"Enter jumps from one match to the next ({first!r} -> {second!r})")
    page.page.fill("#help-search", "tokenize")
    page.page.wait_for_timeout(400)
    check(page.page.locator("mark.help-hit").count() >= 1, "'tokenize' finds its entry")
    page.page.fill("#help-search", "")
    page.page.wait_for_timeout(300)
    check(page.page.locator("mark.help-hit").count() == 0, "clearing the search removes the marks")
    page.goto("/help#nodes-red", settle_ms=1200)
    open_entry = page.page.evaluate("() => { const e = document.getElementById('nodes-red'); if (!e) return null; const r = e.getBoundingClientRect(); return {open: e.open ?? true, top: r.top, inView: r.top >= 0 && r.top < innerHeight}; }")
    check(open_entry and open_entry["open"] and open_entry["inView"], f"/help#nodes-red opens that entry and brings it into view ({open_entry})")
    for section, label in (("datasets", "Datasets"), ("graph", "The graph editor"), ("memory", "Memory")):
        delta = page.page.evaluate("(id) => { const r = document.getElementById(id).getBoundingClientRect(); return r.top + Math.min(r.height / 2, 150) - innerHeight * 0.4; }", section)
        page.page.mouse.move(700, 400)
        page.page.mouse.wheel(0, delta)  # a real wheel turn: the menu follows the reader, not a script's scroll
        page.page.wait_for_timeout(800)
        current = page.page.evaluate("() => [...document.querySelectorAll('#help-nav .is-current')].map(n => n.textContent.trim())")
        check(len(current) == 1 and label in current[0], f"the sidebar marks '{label}' while it is in the middle of the screen ({current})")
    page.page.click('#help-nav a[href="#graph"]')
    page.page.wait_for_timeout(900)
    top = page.page.evaluate("() => document.getElementById('graph').getBoundingClientRect().top")
    check(0 <= top < 200, f"a click on an entry puts its title at the top ({top:.0f}px)")


def datasets_grid(server, browser, dataset):
    page = browser.new_page()
    page.goto("/datasets", settle_ms=1000)
    page.page.click(f'a.ds-card[href$="{dataset}"]')
    page.page.wait_for_selector(".tile", timeout=10000)
    page.page.wait_for_timeout(500)
    tiles = page.page.locator(".tile")
    check(tiles.count() == 6, f"the dataset opens with its six pictures ({tiles.count()})")
    tiles.nth(0).click(position={"x": 40, "y": 40})
    check(page.page.locator(".tile.on").count() == 1 and page.page.locator(".tile.ticked").count() == 0, "a plain click outlines one picture and ticks nothing")
    tiles.nth(1).locator(".tile-check").click()
    on = page.page.locator(".tile.on")
    check(on.count() == 1 and page.page.locator(".tile.ticked").count() == 1 and "1" in (page.page.get_attribute(".tile.on", "data-id") or "1"), "a plain click then another picture's corner box ticks only the second")
    page.page.locator(".tile-check").first.click()  # reset to one ticked
    tiles.nth(2).click(position={"x": 40, "y": 40})
    tiles.nth(3).click(position={"x": 40, "y": 40}, modifiers=["Control"])
    check(page.page.locator(".tile.on").count() == 2 and page.page.locator(".tile.ticked").count() == 2, "a plain click then Ctrl-click gives both, ticked")


def datasets_balance(server, browser):
    """The Balanced layout when a folder of one shape comes before another: no part of the width stays empty above the loaded edge,
    while scrolling and when everything is loaded, and the picture count and order do not depend on how far it has loaded."""
    name = fixtures.shaped_dataset(server.home, "runs", [(60, 90)] * 150 + [(120, 70)] * 150 + [(90, 90)] * 60)
    page = browser.new_page()
    page.page.set_viewport_size({"width": 1400, "height": 900})
    page.goto("/datasets", settle_ms=1000)
    page.page.click(f'a.ds-card[href$="{name}"]')
    page.page.wait_for_selector(".tile", timeout=10000)
    page.page.wait_for_timeout(800)
    gaps = """(whole) => {
      const grid = document.querySelector('.mosaic'); const width = grid.clientWidth;
      const boxes = [...grid.querySelectorAll('.tile')].map((t) => ({ x: t.offsetLeft, y: t.offsetTop, w: t.offsetWidth, h: t.offsetHeight }));
      const bottom = Math.max(...boxes.map((b) => b.y + b.h));
      let worst = 1;  // a band of 12 px is looked at, so the 6 px gap between two pictures is not taken for a hole
      const ends = new Map();
      for (const b of boxes) ends.set(b.x, Math.max(ends.get(b.x) ?? 0, b.y + b.h));
      const limit = whole ? Math.min(...ends.values()) : bottom - 450;  // below it the bottom edge is ragged; while loading it is up to a tall picture ragged
      for (let y = 0; y < limit; y += 40) {
        const spans = boxes.filter((b) => b.y < y + 12 && y < b.y + b.h).sort((a, b) => a.x - b.x);
        let covered = 0, edge = 0;
        for (const b of spans) { covered += Math.max(0, b.x + b.w - Math.max(edge, b.x)); edge = Math.max(edge, b.x + b.w); }
        worst = Math.min(worst, covered / width);
      }
      return { tiles: boxes.length, worst: Math.round(worst * 100) / 100, bottom };
    }"""
    first = page.page.evaluate(gaps)
    check(first["worst"] > 0.9, f"the first page leaves no empty stretch of the width above its lower edge (worst row {first['worst']:.0%} covered, {first['tiles']} pictures)")
    scroller = page.page.locator(".mosaic-scroll")
    for _ in range(40):
        scroller.evaluate("(el) => { el.scrollTop = el.scrollHeight; }")
        page.page.wait_for_timeout(250)
        if page.page.locator(".tile").count() >= 360:
            break
    page.page.wait_for_timeout(500)
    last = page.page.evaluate(gaps, True)
    check(last["tiles"] == 360 and last["worst"] > 0.9, f"all 360 pictures end up placed with no empty stretch (worst row {last['worst']:.0%}, {last['tiles']} pictures)")
    columns = page.page.evaluate("() => { const e = new Map(); for (const t of document.querySelectorAll('.tile')) e.set(t.offsetLeft, Math.max(e.get(t.offsetLeft) ?? 0, t.offsetTop + t.offsetHeight)); return [...e.values()]; }")
    check(max(columns) - min(columns) < 0.06 * max(columns), f"the columns end at about the same height ({min(columns)}..{max(columns)} px)")


def noise_ranges(server, browser, dataset):
    """A noise range is set from the slider of a selected picture, shows on its tile, and the dataset overview counts it."""
    page = browser.new_page()
    page.goto("/datasets", settle_ms=1000)
    page.page.click(f'a.ds-card[href$="{dataset}"]')
    page.page.wait_for_selector(".tile", timeout=10000)
    page.page.wait_for_timeout(500)
    page.page.locator(".tile").nth(0).click(position={"x": 40, "y": 40})
    page.page.click(".ip-fold:visible > summary")
    page.page.wait_for_selector(".rc input", timeout=5000)
    check(page.visible(".rc-read") and "Whole scale" in page.text(".rc-read"), "a picture without a range reads the whole scale")
    page.page.evaluate("""() => {
        const high = document.querySelectorAll('.rc input')[1];
        high.value = 70; high.dispatchEvent(new Event('input')); high.dispatchEvent(new Event('change'));
    }""")
    page.page.wait_for_selector(".tile-range:not([hidden])", timeout=5000)
    check("0–70% clean" in page.text(".rc-read"), f"the slider reads the range ({page.text('.rc-read')})")
    page.page.click('.selbar button:has-text("Clear")')
    page.page.wait_for_selector(".nc-chart", timeout=5000)
    check(page.page.locator(".nc-bar").count() == 20 and "1 image with a range" in page.text(".ins-body"), "with nothing selected the panel draws the coverage of the noise scale")
    check("clean" in page.text(".ins-body") and "taught by only" in page.text(".ins-body") or "Nothing trains" in page.text(".ins-body") or "Every part" in page.text(".ins-body"),
          "it says whether any part of the scale is thin")


def dataset_health(server, browser):
    """Files and caches, from the dataset's menu: a moved picture is reported, found again in the folder typed, and the check then has nothing."""
    name = fixtures.shaped_dataset(server.home, "health", [(90, 90)] * 4)
    pictures = server.home / "images-health"
    moved = server.home / "moved-health"
    moved.mkdir()
    (pictures / "p00002.png").rename(moved / "other-name.png")
    page = browser.new_page()
    page.page.set_viewport_size({"width": 1400, "height": 1000})
    page.goto("/datasets", settle_ms=1000)
    page.page.click(f'a.ds-card[href$="{name}"]')
    page.page.wait_for_selector(".tile", timeout=10000)
    page.page.click('button[aria-label="More actions"]')
    page.page.click('.menu-item:has-text("Files and caches")')
    page.page.click('dialog[open] button:has-text("Check"):not(:has-text("thoroughly"))')
    page.page.wait_for_selector(".ov-health", timeout=10000)
    check("Picture files not found · 1" in page.text(".ds-files") and "p00002.png" in page.text(".ov-health"), "a moved picture is listed with its old path")
    page.page.locator(".ov-health").first.scroll_into_view_if_needed()
    page.page.screenshot(path=str(server.home / "dataset-health.png"))
    page.page.fill(".ov-health input", str(moved))
    page.page.click('.ov-health button:has-text("Find moved files")')
    check(page.wait_text(".ds-files", "Nothing is broken.", 15000), "it is found in the folder typed, and the section says nothing is broken")


def console_on_error(server, browser, dataset):
    broken = fixtures.lora_graph(server.home, dataset, out="broken")
    broken["edges"] = []
    server.api("PUT", "/api/v1/graphs/library/broken", broken)
    page = browser.new_page()
    create_app(page, "broken", start="A copy of broken (15 nodes)")
    open_app_graph(page, "broken")
    page.page.wait_for_timeout(1200)
    check(page.visible("#fconsole-fab") and not page.visible("#fconsole"), "the console starts docked")
    page.page.click("#btn-run")
    check(page.wait_text("#fconsole", "Graph invalid") and page.visible("#fconsole"), "a docked console opens by itself on the error line")
    page.page.click("#fconsole-min")
    page.page.wait_for_timeout(300)
    check(page.visible("#fconsole-fab"), "and can be docked again")
    page.page.click("#fconsole-fab")
    page.page.wait_for_timeout(300)
    page.page.click("#btn-run")
    page.page.wait_for_timeout(1500)
    check(page.visible("#fconsole"), "an open console stays as it is on the next error")


def console_is_kept(server, browser):
    """The console is the server's journal: a line stays after a reload, shows on other pages, and a run that failed says why without anyone being on its page."""
    page = browser.new_page()
    for old in page.page.context.pages:  # a browser keeps six connections per host and every open page holds some for its streams: earlier pages would starve the polling of this one
        if old is not page.page:
            old.close()
    page.goto("/settings", settle_ms=1200)
    server.api("POST", "/api/v1/journal", {"level": "warn", "text": "Disk almost full (kept-line)"})
    page.page.wait_for_function("() => document.querySelector('#fconsole-fab')?.dataset.unread === '1'", timeout=10000)
    check(True, "a warning that arrives while the console is docked is counted on its button")
    page.page.click("#fconsole-fab")
    check(page.wait_text("#fconsole", "kept-line"), "and is in the console when it is opened")
    other = browser.new_page()
    other.goto("/datasets", settle_ms=1500)
    other.page.click("#fconsole-fab")
    check(other.wait_text("#fconsole", "kept-line"), "another page, opened later, shows the same line (nothing was lost to the reload)")
    graph = fixtures.image_graph(server.home, steps=3, width=68, out="doomed")  # a size the sampler refuses when the run is under way
    server.api("POST", "/api/v1/graphs/run", {"graph": graph, "mode": "auto"})
    idle(server)
    told = other.wait_text("#fconsole", "multiple of 8", 60000)
    check(told, "a failed run is told in the console with its reason, on a page that did not start it" + ("" if told else f" (the journal holds {[e['text'] for e in server.api('GET', '/api/v1/journal?after=0')['entries']][-6:]}, the page shows {other.text('#console-output')[-300:]!r})"))
    other.page.select_option("#fconsole-filter", "errors")
    shown = other.page.locator("#console-output .console-line").all_inner_texts()
    check(shown and not any("kept-line" in t or "server started" in t for t in shown) and any("multiple of 8" in t for t in shown), f"the filter keeps only errors ({shown})")
    other.page.click("#fconsole-clear")
    check("Nothing to show" in other.text("#console-output"), "Clear hides what is shown")
    other.page.route("**/api/v1/journal", lambda route: route.abort() if route.request.method == "POST" else route.continue_())
    other.page.evaluate("import('/ui/js/lib/journal_client.js').then((m) => m.journal.write('error', 'only-on-this-page'))")  # a line the journal cannot take stays on its page
    told = other.wait_text("#console-output", "only-on-this-page", 10000)
    check(told, "a line the journal could not take still shows on its page" + ("" if told else f" (page shows {other.text('#console-output')[-200:]!r})"))
    other.page.unroute("**/api/v1/journal")
    other.page.click("#fconsole-clear")
    check("only-on-this-page" not in other.text("#console-output"), "and Clear removes it too")
    del other.problems[:]  # the failed requests above were meant
    other.goto("/", settle_ms=1500)
    if other.visible("#fconsole-fab"):
        other.page.click("#fconsole-fab")
    check("Nothing to show" in other.text("#console-output"), "and stays cleared after a reload")


DATASET: list[str] = []


def live_text(server, browser):
    """A node's rewritten text (status line, log): a selection survives the updates that arrive while it is held, the text catches up when it is let go, and Copy gives the newest."""
    page = browser.new_page()
    page.goto("/", settle_ms=600)
    result = page.page.evaluate("""async () => {
      const { liveText } = await import("/ui/js/board/live_text.js");
      const copied = [];
      Object.defineProperty(navigator, "clipboard", { value: { writeText: async (t) => { copied.push(t); } }, configurable: true });
      const live = liveText("bd-text", "step 1 of 9");
      document.body.append(live.el);
      const out = {};
      live.set("step 2 of 9");
      out.plain = live.text.textContent;
      const range = document.createRange();
      range.selectNodeContents(live.text);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      live.set("step 3 of 9");
      out.held = live.text.textContent;
      out.selected = String(getSelection());
      live.set("step 4 of 9");
      live.el.querySelector(".bd-copy").click();
      await new Promise((r) => setTimeout(r, 50));
      out.copied = copied.slice();
      selection.removeAllRanges();
      await new Promise((r) => setTimeout(r, 50));
      out.released = live.text.textContent;
      live.destroy();
      live.el.remove();
      return out;
    }""")
    check(result["plain"] == "step 2 of 9", "an update with nothing selected is shown")
    check(result["held"] == "step 2 of 9" and result["selected"] == "step 2 of 9", f"an update while some of it is selected leaves the text and the selection alone ({result['held']!r})")
    check(result["copied"] == ["step 4 of 9"], f"Copy puts the newest text on the clipboard, also the one still waiting ({result['copied']})")
    check(result["released"] == "step 4 of 9", f"letting the selection go shows the newest text ({result['released']!r})")


def monitor_switched_off(server, browser):
    """The Watch monitor on a node whose only display was switched off (nothing in the picker could bring it back): it takes one line, opens from its name with the checkbox to
    switch the display on, and the console row it gets is a label, the text inside the box, and a Copy button that is visible."""
    page = browser.new_page()
    page.goto("/", settle_ms=600)
    r = page.page.evaluate("""async () => {
      const { Monitor } = await import("/ui/js/graph/monitor.js");
      await Promise.all(["board", "graph"].map((name) => new Promise((done) => {
        const link = Object.assign(document.createElement("link"), { rel: "stylesheet", href: `/ui/css/${name}.css` });
        link.onload = link.onerror = done;
        document.head.append(link);
      })));
      localStorage.setItem("graph2.monitor.modules", JSON.stringify({ SaveNode: { status: false } }));
      document.body.innerHTML = '<div id="host" style="width:900px;padding:20px"></div>';
      const doc = { nodes: new Map([["n1", { uid: "n1", class_name: "SaveNode", title: "Save" }]]), on() {} };
      const shapes = { info: () => ({ display_name: "Save", modules: [{ name: "status", kind: "line", title: "File", group: "files" }] }) };
      const monitor = new Monitor(document.getElementById("host"), doc, shapes);
      const section = document.querySelector(".mon-section");
      const out = { hidden: section.hidden, line: document.querySelector(".mon-waiting").innerText, noSentence: !document.body.innerText.includes("No display is switched on") };
      document.querySelector(".mon-waiting-open").click();
      out.opened = !section.hidden;
      const pick = section.querySelector(".mon-pick input");
      out.pick = !!pick && pick.getBoundingClientRect().width > 0;
      pick.click();
      await new Promise((r) => setTimeout(r, 100));
      const row = section.querySelector(".mon-cell.is-inline");
      const live = section.querySelector(".bd-copyable");
      live.firstChild.textContent = "x ".repeat(300);
      const body = row.querySelector(".mon-cell-body").getBoundingClientRect();
      const title = row.querySelector(".mon-cell-title").getBoundingClientRect();
      const text = live.firstChild.getBoundingClientRect();
      const copy = section.querySelector(".bd-copy").getBoundingClientRect();
      out.row = { title: [title.left, title.top], text: [text.left, text.top, text.right], body: [body.left, body.right], copy: [copy.left, copy.right, copy.width], bodyH: body.height, textH: text.height };
      pick.click();
      await new Promise((r) => setTimeout(r, 100));
      out.stays = !section.hidden;
      return out;
    }""")
    check(r["hidden"] and "Switched off: Save" in r["line"], f"a node with its display switched off takes one line ({r['line']!r})")
    check(r["noSentence"], "and no sentence about it in the page")
    check(r["opened"] and r["pick"], "its name opens it, with the checkbox to switch the display on")
    row = r["row"]
    check(abs(row["title"][1] - row["text"][1]) <= 4 and row["title"][0] < row["text"][0], f"the label and the first line of the text are level, the label first ({row['title']}, {row['text'][:2]})")
    check(row["text"][2] <= row["copy"][0] + 1 and row["copy"][1] <= row["body"][1] and row["copy"][2] > 20, f"the text ends before the Copy button and everything is inside the box ({row['text'][2]}, {row['copy']}, {row['body']})")
    check(r["stays"], "switching the display off again from the picker leaves the node and its picker in place")


def main() -> None:
    with TestServer() as server, Chromium(server.url) as browser:
        DATASET.append(fixtures.toy_dataset(server.home))
        for part in (every_page_loads, start_page, start_page_layout, settings_page, help_page, lambda s, b: datasets_grid(s, b, DATASET[0]), datasets_balance, dataset_health, lambda s, b: noise_ranges(s, b, DATASET[0]), lambda s, b: console_on_error(s, b, DATASET[0]), console_is_kept, live_text, monitor_switched_off):
            name = getattr(part, "__name__", "part")
            print(f"\n{name if name != '<lambda>' else 'datasets_grid / noise_ranges / console_on_error'}")
            try:
                part(server, browser)
            except Exception as error:  # noqa: BLE001
                check(False, f"{name} stopped: {type(error).__name__}: {str(error)[:300]}")
            stop_all(server)
        problems = [p for p in browser.problems() if not any(code in p for code in ("409", "422", "400 (Bad"))]
        print()
        check(not problems, "no script errors or server errors on any page" + (f": {problems[:4]}" if problems else ""))


if __name__ == "__main__":
    from tests.support import finish
    main()
    finish()
