"""Pictures on nodes, node size and the live preview inside Preview Image (TESTING 107), on the tiny image starter in the graph editor of an app. A real server and
Chromium; no model is needed.

    python -m tests.browser.check_editor
"""

from __future__ import annotations

import os

from PIL import Image

from tests.support import check
from . import fixtures
from .actions import create_app, open_app_graph
from .check_runs import idle, stop_all
from .server import TestServer
from .session import Chromium

SEEN = """() => { window.__seen = {texts: [], images: new Set(), live: 0};
  new MutationObserver(() => {
    const card = [...document.querySelectorAll('.g2-node')].find((n) => n.querySelector('.g2-preview'));
    const chip = card && card.querySelector('.bd-live:not([hidden])');
    if (chip) { window.__seen.live++; if (!window.__seen.texts.includes(chip.textContent)) window.__seen.texts.push(chip.textContent); }
    const img = card && card.querySelector('.g2-preview img'); if (img && window.__seen.live) window.__seen.images.add(img);
  }).observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true}); }"""


def app_in_editor(server, browser, name: str, graph: dict, init_script: str | None = None):
    server.api("PUT", f"/api/v1/graphs/library/{name}", graph)
    page = browser.new_page()
    if init_script:
        page.page.add_init_script(init_script)
    create_app(page, name, start=f"A copy of {name} ({len(graph['nodes'])} nodes)")
    open_app_graph(page, name)
    page.page.wait_for_selector("#g2-canvas .g2-node")
    page.page.wait_for_timeout(500)
    return page


def run_in_editor(server, page) -> None:
    page.page.click("#btn-run")
    server.wait_for("the run to start", lambda: any(e.get("status") in ("running", "finished") for e in __import__("tests.browser.check_runs", fromlist=["x"]).executions(server)), 60)
    idle(server)


def box(page, selector: str) -> dict:
    return page.page.evaluate("(s) => { const r = document.querySelector(s).getBoundingClientRect(); return {w: r.width, h: r.height, x: r.x, y: r.y}; }", selector)


def drag_corner(page, grip, dx: int, dy: int) -> None:
    box_ = grip.bounding_box()
    x, y = box_["x"] + box_["width"] / 2, box_["y"] + box_["height"] / 2
    page.page.mouse.move(x, y)
    page.page.mouse.down()
    page.page.mouse.move(x + dx, y + dy, steps=8)
    page.page.mouse.up()
    page.page.wait_for_timeout(300)


def preview_card(page):
    return page.page.locator(".g2-node", has=page.page.locator(".g2-preview")).first


def picture_and_size(server, browser):
    page = app_in_editor(server, browser, "pic", fixtures.image_graph(server.home, steps=3, out="pic-out"))
    run_in_editor(server, page)
    page.page.wait_for_function("() => { const i = document.querySelector('.g2-node .g2-preview img'); return !!i && i.naturalWidth > 0; }", timeout=20000)
    check(True, "Preview Image draws the picture on the canvas itself")
    node = preview_card(page)
    before = node.bounding_box()
    grip = node.locator(".g2-grip")
    node.hover()
    drag_corner(page, grip, 120, 90)
    after = node.bounding_box()
    check(after["width"] > before["width"] + 60 and after["height"] > before["height"] + 40, f"dragging the corner widens and heightens a card with a picture ({before['width']:.0f}x{before['height']:.0f} -> {after['width']:.0f}x{after['height']:.0f})")
    other = page.page.locator(".g2-node", has=page.page.locator(".g2-head", has_text="Sampler")).first
    sampler_uid = other.get_attribute("data-uid")
    o_before = other.bounding_box()
    other.hover()
    drag_corner(page, other.locator(".g2-grip"), 100, 100)
    o_after = other.bounding_box()
    check(o_after["width"] > o_before["width"] + 50 and abs(o_after["height"] - o_before["height"]) < 3, f"another node changes its width only ({o_before['width']:.0f}x{o_before['height']:.0f} -> {o_after['width']:.0f}x{o_after['height']:.0f})")
    page.page.click("#app-save")
    page.page.wait_for_function("() => !document.querySelector('#app-bar-title').innerText.includes('unsaved')")
    layout = stored_layout(server, "pic")
    picture_uid = next(uid for uid, lay in layout.items() if "h" in lay)
    check("w" in layout[picture_uid] and layout[sampler_uid].get("w", 0) > 300 and "h" not in layout[sampler_uid],
          f"the sizes are saved with the graph: a height only for the picture card ({layout[picture_uid]}, sampler {layout['n_dddddd']})")
    page.goto("/graph?app=pic", settle_ms=1500)
    page.page.wait_for_selector(".g2-node .g2-preview")
    sampler = page.page.locator(".g2-node", has=page.page.locator(".g2-head", has_text="Sampler")).first.bounding_box()
    shown = preview_card(page).bounding_box()
    ratio = shown["width"] / sampler["width"]
    expected = layout[picture_uid]["w"] / layout[sampler_uid]["w"]
    check(abs(ratio - expected) < 0.05 * expected, f"after a reload the cards are drawn at their saved sizes (width ratio {ratio:.2f}, saved {expected:.2f})")
    preview_card(page).hover()
    w0 = preview_card(page).bounding_box()["width"]
    preview_card(page).locator(".g2-grip").dblclick()
    page.page.wait_for_timeout(300)
    check(preview_card(page).bounding_box()["width"] < w0 - 20, "the card is drawn at its default size again")
    page.page.click("#app-save")
    page.page.wait_for_function("() => !document.querySelector('#app-bar-title').innerText.includes('unsaved')")
    check(not {"w", "h"} & set(stored_layout(server, "pic")[picture_uid]), "a double click on the corner gives back the default size (nothing is stored)")


def stored_layout(server, name: str) -> dict:
    doc = server.api("GET", f"/api/v1/apps/{name}")["doc"]
    return {n["uid"]: {k: v for k, v in n.get("layout", {}).items() if k in ("w", "h")} for n in doc["graph"]["nodes"]}


def text_fields(server, browser):
    """Prompt and Negative are boxes with a small coloured name tab, and stay inside their node at any width the node can be given."""
    page = app_in_editor(server, browser, "tx", fixtures.image_graph(server.home, steps=3, out="tx-out"))
    node = page.page.locator(".g2-node", has=page.page.locator(".g2-head", has_text="prompt")).first
    measure = """() => { const n = [...document.querySelectorAll('.g2-node')].find(e => e.querySelector('.g2-head').textContent.includes('prompt')), r = n.getBoundingClientRect();
      return {width: r.width, boxes: [...n.querySelectorAll('.g2-textbox')].map(t => { const q = t.getBoundingClientRect(), a = t.querySelector('textarea').getBoundingClientRect();
        return {tone: t.dataset.tone, title: t.querySelector('.g2-textbox-title').textContent, left: q.left - r.left, right: r.right - q.right, area: a.right - q.right}; })}; }"""
    first = page.page.evaluate(measure)
    check([(b["title"], b["tone"]) for b in first["boxes"]] == [("Prompt", "green"), ("Negative", "red")], f"Prompt and Negative are boxes with a green and a red name tab ({first['boxes']})")
    drag_corner(page, node.locator(".g2-grip"), -600, 0)
    small = page.page.evaluate(measure)
    check(small["width"] < first["width"] and all(b["left"] >= 0 and b["right"] >= 0 and b["area"] <= 1 for b in small["boxes"]), f"narrowed as far as it goes, both text areas are still inside the node ({small})")


def vae_on_addon(server, browser):
    """An addon's own section appears the moment its gate changes, and an addon's input takes a wire like a node's."""
    page = app_in_editor(server, browser, "vae", fixtures.image_graph(server.home, steps=3, out="vae-out"))
    p = page.page
    sampler = p.locator(".g2-node", has=p.locator(".g2-head", has_text="sampler")).first
    sampler.locator('.g2-tab[data-id="addons"]').click()
    check(sampler.locator('.g2-row[data-port$=".vae"]').count() == 0, "with latent2rgb the VAE section of the addon is not drawn")
    sampler.locator('.g2-row[data-port$=".method"] select').select_option("vae")
    p.wait_for_timeout(300)
    check(sampler.locator('.g2-row[data-port$=".vae"] .g2-socket').count() == 1, "choosing vae draws its VAE section at once, without a change of tab")
    source = p.locator(".g2-node", has=p.locator(".g2-head", has_text="model")).first.locator('.g2-socket[data-side="out"][data-port="vae"]')
    target = sampler.locator('.g2-row[data-port$=".vae"] .g2-socket')
    a, b = source.bounding_box(), target.bounding_box()
    p.mouse.move(a["x"] + a["width"] / 2, a["y"] + a["height"] / 2)
    p.mouse.down()
    p.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, steps=8)
    p.mouse.up()
    p.wait_for_timeout(300)
    check(sampler.locator('.g2-row[data-port$=".vae"] .g2-wired').count() == 1, "the VAE output can be wired to the addon's VAE input")


def watch_monitor(server, browser):
    """Watch mode on a trainer graph: the node's displays are sorted into group tabs, a chart has room to be read, and a tab narrows the list."""
    dataset = fixtures.toy_dataset(server.home, "watch")
    page = app_in_editor(server, browser, "watch", fixtures.lora_graph(server.home, dataset, steps=4, save_every=100, out="watch-out"))
    page.page.click("#mode-watch")
    page.page.wait_for_selector(".mon-section .mon-cell", state="visible", timeout=15000)
    page.page.wait_for_timeout(500)
    tabs = [t.strip() for t in page.page.locator(".mon-section").first.locator(".mon-tab").all_inner_texts()]
    check(tabs[:2] == ["All", "Overview"] and "Loss" in tabs and "Memory" in tabs, f"the trainer's monitor has a tab per group ({tabs})")
    titles = page.page.locator(".mon-section").first.locator(".mon-cell-title").all_inner_texts()
    check(titles.index("Loss") < titles.index("Device memory"), f"cells come sorted by group ({titles})")
    check("Step phases" not in titles, "a display that needs a setting is not on by default")
    heights = page.page.evaluate("() => Object.fromEntries([...document.querySelectorAll('.mon-cell')].map((c) => [c.querySelector('.mon-cell-title').textContent, c.getBoundingClientRect().height]))")
    check(heights["Loss"] >= 340 and heights["Learning rate"] >= 340, f"charts get room to be read ({heights})")
    page.page.locator(".mon-section").first.locator('.mon-tab:has-text("Loss")').click()
    page.page.wait_for_timeout(300)
    shown = page.page.locator(".mon-section").first.locator(".mon-cell-title").all_inner_texts()
    check("Loss" in shown and "Device memory" not in shown, f"a tab shows only its group ({shown})")
    watch = page.page.evaluate("() => ({tab: document.body.dataset.watch, gear: !!document.querySelector('.ed-stage') && getComputedStyle(document.querySelector('.ed-stage')).display, views: getComputedStyle(document.querySelector('#views-section')).display, runs: getComputedStyle(document.querySelector('#exec-section')).display})")
    check(watch == {"tab": "monitor", "gear": "none", "views": "none", "runs": "none"}, f"Watch opens on the Monitor tab alone, without the canvas's corner gear ({watch})")
    page.page.click('.watch-tab[data-tab="views"]')
    page.page.locator("button", has_text="New monitor").click()
    page.page.wait_for_selector(".bd-main .bd-block", timeout=15000)
    page.page.wait_for_timeout(500)
    cards = page.page.evaluate("""() => [...document.querySelectorAll('.bd-main .bd-block')].map((b) => { const t = b.querySelector('.bd-heading-text, .bd-heading-edit') || b.querySelector('.bd-title');
      return {title: t ? (t.value || t.textContent).trim() : '', note: b.dataset.kind === 'note', h: Math.round(b.getBoundingClientRect().height)}; })""")
    heads = [c["title"] for c in cards if c["note"]]
    check(heads == ["Overview", "Loss", "Speed", "Memory", "Files"], f"a new monitor view is laid out under group headings ({heads})")
    page.page.click('.watch-tab[data-tab="runs"]')
    check(page.page.locator("#exec-section").is_visible() and not page.page.locator("#views-section").is_visible(), "the Runs tab shows the runs and nothing else")
    check(all(c["h"] >= 300 for c in cards if not c["note"] and c["title"] in ("Loss", "Device memory", "Learning rate")), f"its charts are tall enough ({[(c['title'], c['h']) for c in cards]})")


def monitor_layout(server, browser):
    """The Watch monitor's boxes: a bar and a sentence stay short, the picker (not chips) switches displays, and a width and a height a person chose are kept."""
    dataset = fixtures.toy_dataset(server.home, "layout")
    page = app_in_editor(server, browser, "layout", fixtures.lora_graph(server.home, dataset, steps=4, save_every=100, out="layout-out"))
    p = page.page
    p.click("#mode-watch")
    p.wait_for_selector(".mon-section .mon-cell", state="visible", timeout=15000)
    p.wait_for_timeout(500)
    box = "(title) => { const c = [...document.querySelectorAll('.mon-cell')].find((x) => x.querySelector('.mon-cell-title').textContent === title); const r = c.getBoundingClientRect(); return {h: Math.round(r.height), w: Math.round(r.width), x: Math.round(r.x), y: Math.round(r.y), span: c.style.getPropertyValue('--w')}; }"
    progress, status = p.evaluate(box, "Progress"), p.evaluate(box, "Status")
    check(progress["h"] < 90 and status["h"] < 90, f"a progress bar and a status sentence are short boxes ({progress['h']}, {status['h']} px)")
    check(p.locator(".mon-chip").count() == 0 and p.locator(".mon-side .mon-pick").count() >= 8, "the displays are picked from the side list, not from chips above")
    p.locator(".mon-side .mon-pick", has_text="Progress").locator("input").uncheck()
    p.wait_for_timeout(200)
    check(p.locator(".mon-cell-title", has_text="Progress").count() == 0, "unchecking a display removes its box")
    p.locator(".mon-side .mon-pick", has_text="Progress").locator("input").check()
    mine = p.locator(".mon-section", has=p.locator(".mon-pick", has_text="Progress"))
    picks = mine.locator(".mon-pick input")
    total = picks.count()
    for i in range(total):
        picks.nth(i).uncheck()
    p.wait_for_timeout(200)
    check(mine.is_visible() and mine.locator(".mon-pick").first.is_visible() and mine.locator(".mon-cell").count() == 0,
          "with every display switched off the picker stays, so they can be switched on again")
    picks.first.check()
    p.wait_for_timeout(200)
    check(mine.locator(".mon-cell").count() == 1, "one box comes back from the picker")
    for i in range(1, total):
        picks.nth(i).check()
    p.wait_for_timeout(200)
    loss = p.evaluate(box, "Loss")
    p.locator(".mon-cell", has=p.get_by_text("Loss", exact=True)).locator(".mon-cell-width").click()
    p.wait_for_timeout(300)
    half = p.evaluate(box, "Loss")
    check(half["w"] < loss["w"] * 0.6 and half["span"] == "6", f"the width button takes a chart to half width ({loss['w']} -> {half['w']} px)")
    corner = {"x": half["x"] + half["w"] - 4, "y": half["y"] + half["h"] - 4}
    p.mouse.move(corner["x"], corner["y"])
    p.mouse.down()
    p.mouse.move(corner["x"], corner["y"] + 120, steps=6)
    p.mouse.up()
    p.wait_for_timeout(300)
    taller = p.evaluate(box, "Loss")
    saved = p.evaluate("() => JSON.parse(localStorage.getItem('graph2.monitor.layout'))")
    mine = next(iter(saved.values())).get("loss", {})
    check(taller["h"] > half["h"] + 80 and abs(mine.get("px", 0) - taller["h"]) <= 2 and mine.get("span") == 6, f"a dragged height and the chosen width are kept ({half['h']} -> {taller['h']} px, saved {mine})")


def monitor_boxes(server, browser):
    """The Watch monitor's looks: nothing is listed for a node with nothing to show, text sits in a console with its name in line, and pictures keep their own size with a zoom."""
    import shutil
    from pathlib import Path

    from PIL import Image

    page = app_in_editor(server, browser, "boxes", fixtures.image_graph(server.home, steps=2, out="boxes-out"), init_script=FAKE_MONITOR)
    p = page.page
    p.set_viewport_size({"width": 1300, "height": 900})
    folder = Path("artifacts") / "boxes-check"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for i in range(2):
            Image.new("RGB", (831, 272), (60 + i * 60, 80, 120)).save(folder / f"p{i}.png")
        p.click("#mode-watch")
        p.wait_for_selector(".mon-section", state="attached", timeout=15000)
        p.wait_for_function("window.__nodeBus() !== null")
        bus = p.evaluate("window.__nodeBus()")
        check(p.locator(".mon-waiting").is_visible() and "Nothing to show yet" in p.locator(".mon-waiting").inner_text(), "before anything is reported the nodes are named in one line, with no empty boxes")
        name = p.locator(".mon-waiting-open").first
        opened = name.inner_text()
        name.click()
        check(p.locator(".mon-section:visible .mon-title", has_text=opened).count() == 1, f"a name in that line opens the node's displays ({opened})")
        frame = {"step": 2, "total": 2, "images": [{"path": f"boxes-check/p{i}.png", "seed": 0, "width": 831, "height": 272} for i in range(2)]}
        p.evaluate("([bus, f]) => window.__send(bus, f)", [bus, frame])
        p.wait_for_selector(".mon-cell.kind-picture img", state="visible")
        p.wait_for_timeout(600)
        widths = p.evaluate("[...document.querySelectorAll('.mon-cell.kind-picture .bd-image img')].map((i) => Math.round(i.getBoundingClientRect().width))")
        check(widths and all(abs(w - 831) <= 2 for w in widths), f"pictures of 831 px show at their own size in a wide box ({widths})")
        p.locator(".mon-zoom", has_text="200%").click()
        p.wait_for_timeout(300)
        doubled = p.evaluate("Math.round(document.querySelector('.mon-cell.kind-picture .bd-image img').getBoundingClientRect().width)")
        check(abs(doubled - 1662) <= 4, f"the 200% button doubles them ({doubled})")
        p.set_viewport_size({"width": 700, "height": 900})
        p.locator(".mon-zoom", has_text="Fit").click()
        p.wait_for_timeout(300)
        narrow = p.evaluate("Math.round(document.querySelector('.mon-cell.kind-picture .bd-image img').getBoundingClientRect().width)")
        box = p.evaluate("Math.round(document.querySelector('.mon-cell.kind-picture').getBoundingClientRect().width)")
        check(0 < narrow <= box and narrow < 831, f"'Fit' scales them down to a narrow box instead of a thumbnail ({narrow} px in {box})")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def monitor_console(server, browser):
    """Text a node writes is a console box with the name in line; a bar has its name beside it, not above."""
    dataset = fixtures.toy_dataset(server.home, "console")
    page = app_in_editor(server, browser, "console", fixtures.lora_graph(server.home, dataset, steps=3, save_every=100, out="console-out"))
    run_in_editor(server, page)
    p = page.page
    p.wait_for_timeout(6000)
    p.click("#mode-watch")
    p.wait_for_selector(".mon-cell.kind-console", state="visible", timeout=15000)
    look = p.evaluate("""() => { const c = document.querySelector('.mon-cell.kind-console'); const b = c.querySelector('.mon-cell-body'); const t = c.querySelector('.mon-cell-title');
        return {font: getComputedStyle(b).fontFamily, bg: getComputedStyle(b).backgroundColor, level: Math.abs(t.getBoundingClientRect().top - c.querySelector('.bd-copyable > *').getBoundingClientRect().top) < 4, h: Math.round(c.getBoundingClientRect().height)}; }""")
    check("mono" in look["font"].lower() or "consolas" in look["font"].lower() or "courier" in look["font"].lower(), f"a status line is in a monospace console box ({look['font'][:40]})")
    check(look["level"] and look["h"] < 60, f"its name runs in line with the text, one short row ({look['level']}, {look['h']} px)")
    progress = p.evaluate("""() => { const c = [...document.querySelectorAll('.mon-cell')].find((x) => x.querySelector('.mon-cell-title').textContent === 'Progress'); const t = c.querySelector('.mon-cell-title').getBoundingClientRect(); const bar = c.querySelector('.bd-progress .meter').getBoundingClientRect(); return {titleBottom: t.bottom, barTop: bar.top, h: c.getBoundingClientRect().height}; }""")
    check(progress["titleBottom"] > progress["barTop"] and progress["h"] < 70, f"a progress bar has its name beside it ({round(progress['h'])} px high)")


FAKE_MONITOR = """
const Native = window.EventSource;
window.__monitor = [];
window.EventSource = class {
  constructor(url, init) {
    if (!String(url).startsWith('/api/v1/monitor/stream')) return new Native(url, init);
    this.url = String(url); this.closed = false;
    window.__monitor.push(this);
  }
  close() { this.closed = true; }
};
window.__send = (bus, frame) => { const live = window.__monitor.filter((s) => !s.closed).pop(); live.onmessage({ data: JSON.stringify({ bus, frame }) }); };
window.__nodeBus = () => { const live = window.__monitor.filter((s) => !s.closed).pop(); return live ? new URL(live.url, location.href).searchParams.getAll('ids').find((i) => i.startsWith('node:')) : null; };
"""


def watch_follows_after_reopen(server, browser):
    """The Monitor panel keeps following its stream after Build and Watch have been switched back and forth (the displays must not stay on a dead stream)."""
    dataset = fixtures.toy_dataset(server.home, "reopen")
    page = app_in_editor(server, browser, "reopen", fixtures.lora_graph(server.home, dataset, steps=4, save_every=100, out="reopen-out"), init_script=FAKE_MONITOR)
    p = page.page
    count = ".mon-section .bd-progress-count"
    p.click("#mode-watch")
    p.wait_for_selector(".mon-section .mon-cell", state="visible", timeout=15000)
    p.wait_for_function("window.__nodeBus() !== null")
    bus = p.evaluate("window.__nodeBus()")
    p.evaluate("([bus]) => window.__send(bus, {step: 3, total: 10, loss: 0.5, t: 1})", [bus])
    p.wait_for_timeout(200)
    check("3 / 10" in p.locator(count).first.inner_text(), f"the first time, a step report reaches the display ({p.locator(count).first.inner_text()})")
    p.click("#mode-build")
    p.wait_for_timeout(300)
    p.click("#mode-watch")
    p.wait_for_function("window.__nodeBus() !== null")
    p.evaluate("([bus]) => window.__send(bus, {step: 7, total: 10, loss: 0.4, t: 2})", [bus])
    p.wait_for_timeout(200)
    check("7 / 10" in p.locator(count).first.inner_text(), f"after Build and back to Watch the display follows the new stream ({p.locator(count).first.inner_text()})")


def app_graph_opens_in_build(server, browser):
    """Editing an app's graph starts in Build even when this browser last left the editor in Watch."""
    page = app_in_editor(server, browser, "mode", fixtures.image_graph(server.home, steps=3, out="mode-out"))
    page.page.evaluate("localStorage.setItem('g2.mode', 'watch')")
    page.page.reload()
    page.page.wait_for_selector("#g2-canvas .g2-node")
    check(page.page.evaluate("document.body.classList.contains('mode-build')"), "an app's graph opens in Build with Watch remembered")


def adapter_node(server, browser):
    """The Adapter Stack node at its default size: the list takes the card's width, rows keep their name and buttons inside, a long picker shows whole items."""
    loras = server.comfy / "models" / "loras"
    loras.mkdir(parents=True, exist_ok=True)
    for i in range(60):
        (loras / f"style-{i % 5}" / f"a-rather-long-adapter-name-{i}.safetensors").parent.mkdir(exist_ok=True)
        (loras / f"style-{i % 5}" / f"a-rather-long-adapter-name-{i}.safetensors").write_bytes(b"x")
    graph = fixtures.image_graph(server.home, out="adapter-node", adapters=(("style-0/a-rather-long-adapter-name-0.safetensors", 0.8), ("style-1/a-rather-long-adapter-name-1.safetensors", 1.0)))
    page = app_in_editor(server, browser, "adapternode", graph)
    p = page.page
    node = p.locator(".g2-node", has=p.locator(".adl")).first
    check(node.count() == 1, "the graph has an Adapter Stack node")
    inner = p.evaluate("""() => { const n = [...document.querySelectorAll('.g2-node')].find((x) => x.querySelector('.adl')); const a = n.querySelector('.adl').getBoundingClientRect(), r = n.getBoundingClientRect();
      return {list: a.width, node: r.width, outside: [...n.querySelectorAll('.lr-btn, .lr-number, .lr-title-area')].filter((e) => { const b = e.getBoundingClientRect(); return b.right > r.right + 1 || b.left < r.left - 1; }).length}; }""")
    check(inner["list"] > inner["node"] * 0.8, f"the list takes the card's width ({inner['list']:.0f} of {inner['node']:.0f} px)")
    check(inner["outside"] == 0, "no name, strength or button leaves the card")
    check("a-rather-long" in node.locator(".lr-title-area").first.text_content(), "each row shows the adapter's name")
    node.locator(".adl-add").click()
    p.wait_for_selector(".adl .sp-item")
    heights = p.evaluate("() => [...document.querySelectorAll('.adl .sp-item')].map((n) => n.offsetHeight)")  # unscaled: the canvas may be zoomed out
    check(len(heights) >= 50 and min(heights) >= 20, f"the picker lists whole items ({len(heights)}, smallest {min(heights):.0f} px)")
    before = p.evaluate("() => { const l = document.querySelector('.adl .sp-list'); return {top: l.scrollTop, zoom: document.querySelector('#g2-canvas').getBoundingClientRect().width, t: document.querySelector('.g2-node').getBoundingClientRect().width}; }")
    p.locator(".adl .sp-item").nth(3).hover()
    p.mouse.wheel(0, 300)
    p.wait_for_timeout(300)
    after = p.evaluate("() => { const l = document.querySelector('.adl .sp-list'); return {top: l.scrollTop, t: document.querySelector('.g2-node').getBoundingClientRect().width}; }")
    check(after["top"] > before["top"] and after["t"] == before["t"], f"the wheel over the picker scrolls it and does not zoom the canvas (scrolled {after['top']:.0f} px)")
    corner = p.locator("#g2-canvas").bounding_box()
    p.mouse.move(corner["x"] + 8, corner["y"] + corner["height"] - 8)
    p.mouse.wheel(0, -300)
    p.wait_for_timeout(300)
    check(p.evaluate("() => document.querySelector('.g2-node').getBoundingClientRect().width") != before["t"], "and the wheel over the empty canvas still zooms")
    if os.environ.get("SHOT"):
        node.screenshot(path=os.environ["SHOT"])


def adapter_list(server, browser):
    """The adapter list control in a node-wide column: a long picker scrolls with whole items, a row keeps its name and buttons inside the width."""
    page = browser.new_page()
    page.goto("/apps")
    p = page.page
    p.wait_for_selector("#new-graph")
    p.evaluate("""async () => {
      const { adapterListControl } = await import('/ui/js/lib/adapter_list.js');
      const host = document.createElement('div');
      host.id = 'adl-host'; host.style.cssText = 'position:fixed;left:20px;top:20px;width:260px;z-index:99;background:var(--bg,#222)';
      document.body.append(host);
      const names = Array.from({length: 1500}, (_, i) => `style/folder${i % 7}/some-long-adapter-name-${i}.safetensors`);
      window.__adl = { value: [{file: 'characters/anime/a-rather-long-lora-name-v2.safetensors', strength: 0.8, on: true}, {file: 'b.safetensors', strength: 1, on: false}] };
      host.append(adapterListControl({}, { value: window.__adl.value, options: async () => names, onCommit: (v) => { window.__adl.value = v; }, note: () => {} }));
    }""")
    host = p.locator("#adl-host")
    first = host.locator(".lr").first
    check("a-rather-long" in first.locator(".lr-title-area").text_content(), "a row shows the adapter's name")
    inside = p.evaluate("""() => { const h = document.querySelector('#adl-host').getBoundingClientRect();
      return [...document.querySelectorAll('#adl-host .lr-btn, #adl-host .lr-number, #adl-host .lr-title-area')].every((n) => { const r = n.getBoundingClientRect(); return r.left >= h.left - 1 && r.right <= h.right + 1; }); }""")
    check(inside, "the name, the strength and the buttons stay inside a 260 px list")
    check(host.locator(".lr-btn").first.is_disabled(), "the first row cannot move up")
    host.locator(".adl-add").click()
    p.wait_for_function("() => document.querySelectorAll('#adl-host .sp-item').length > 0")
    heights = p.evaluate("() => [...document.querySelectorAll('#adl-host .sp-item')].map((n) => n.getBoundingClientRect().height)")
    check(len(heights) == 200 and min(heights) >= 20, f"a long list is drawn in whole items (200 shown, smallest {min(heights):.0f} px)")
    check("of 1500" in host.locator(".sp-foot").text_content(), "the picker says how many more there are")
    check(p.evaluate("() => { const l = document.querySelector('#adl-host .sp-list'); return l.scrollHeight > l.clientHeight && l.clientHeight < 400; }"), "the list scrolls inside a bounded box")
    host.locator(".sp-input").fill("adapter-name-12 folder5")
    p.wait_for_timeout(100)
    found = host.locator(".sp-item").count()
    check(0 < found < 20 and host.locator(".sp-item mark").count() > 0, f"typing narrows the list and marks the words ({found} found)")
    host.locator(".sp-input").press("Enter")
    p.wait_for_timeout(200)
    check(len(p.evaluate("window.__adl.value")) == 3 and host.locator(".sp").is_hidden(), "Enter adds the highlighted adapter and closes the picker")
    host.locator(".adl-add").click()
    p.wait_for_selector("#adl-host .sp-item")
    host.locator(".sp-item").nth(0).click(modifiers=["Shift"])
    p.wait_for_timeout(200)
    check(len(p.evaluate("window.__adl.value")) == 4 and host.locator(".sp").is_visible(), "Shift keeps the picker open to add another")
    host.locator(".lr-btn[title='Remove']").first.click()
    check(len(p.evaluate("window.__adl.value")) == 3, "the remove button drops the row")


def pixels(path):
    with Image.open(path) as image:
        return image.convert("RGB").tobytes()


def live_preview(server, browser):
    """The Sampler's Live preview addon shows the forming picture in the Preview Image card itself; the finished image arrives in the same card."""
    plain = fixtures.image_graph(server.home, steps=10, out="lp-plain")
    for node in plain["nodes"]:
        for addon in node.get("addons", []):
            addon["enabled"] = False
    page = app_in_editor(server, browser, "lp", fixtures.image_graph(server.home, steps=10, out="lp-with"))
    page.page.evaluate(SEEN)
    run_in_editor(server, page)
    page.page.wait_for_function("() => { const i = document.querySelector('.g2-node .g2-preview img'); return !!i && i.naturalWidth > 0 && i.src.endsWith('.png'); }", timeout=20000)
    seen = page.page.evaluate("() => ({texts: window.__seen.texts, images: window.__seen.images.size, live: window.__seen.live})")
    check(seen["live"] > 0 and any(t.startswith("preview ") for t in seen["texts"]), f"the card said which step its live picture is ({seen['texts']})")
    check(seen["images"] == 1, f"live pictures and the finished image are shown by one and the same picture element ({seen['images']})")
    card = preview_card(page)
    height = page.page.evaluate("(s) => document.querySelector(s).getBoundingClientRect().height", ".g2-node .g2-preview img")
    check(height > 60, f"the card grew to show the picture, not a link to it (picture {height:.0f}px high)")
    check(not page.page.locator(".g2-node .g2-preview .bd-live:visible").count(), "once the image is final the live marker is gone")
    check(card.locator("a").count() == 0, "a single picture is not wrapped in a link")
    server.api("POST", "/api/v1/graphs/run", {"graph": plain, "mode": "auto"})
    idle(server)
    a, b = sorted((server.home / "lp-with").rglob("*.png")), sorted((server.home / "lp-plain").rglob("*.png"))
    check(len(a) == 1 and len(b) == 1 and pixels(a[0]) == pixels(b[0]), "the final picture is the same with and without the addon")
    


def quick_workflow_asks(server, browser):
    """Create with the required answers missing says what is missing inside the dialog, where the buttons stay in view, and builds nothing."""
    page = browser.new_page()
    page.goto("/graph", settle_ms=1000)
    page.page.get_by_role("button", name="Quick workflow").click()
    page.page.locator("dialog[open] button", has_text="Create").click()
    check(page.wait_text("dialog[open] .error-box", "Still needed:", 4000), f"the dialog names the missing answers ({page.text('dialog[open] .error-box')!r})")
    shown = page.page.evaluate("""() => {
        const box = document.querySelector('dialog[open] button.btn:not(.btn-secondary)').getBoundingClientRect();
        return {inView: box.bottom <= innerHeight, nodes: document.querySelectorAll('.g2-node').length};
    }""")
    check(shown["inView"] and shown["nodes"] == 0, f"Create is still in view and no graph was built ({shown})")


def settings_gear(server, browser):
    """The graph's settings sit behind a gear in the corner of the canvas: an overlay with the settings, a dot for what differs from the default, Esc and a click outside close it."""
    page = app_in_editor(server, browser, "gear", fixtures.image_graph(server.home, steps=3, out="gear-out"))
    p = page.page
    check(p.locator(".ed-right", has_text="Graph settings").count() == 0, "the settings are no longer a section of the right panel")
    gear = p.locator(".gs-gear")
    check(gear.is_visible() and p.locator(".gs-overlay").is_hidden(), "the gear is in sight and the overlay is closed")
    corner = p.evaluate("() => { const c = document.querySelector('#g2-canvas').getBoundingClientRect(), g = document.querySelector('.gs-gear').getBoundingClientRect(); return [c.right - g.right, g.top - c.top]; }")
    check(corner[0] < 30 and corner[1] < 30, f"the gear sits in the top right corner of the canvas ({corner})")
    gear.click()
    check(p.locator(".gs-overlay").is_visible(), "the gear opens the overlay")
    box = p.evaluate("() => { const o = document.querySelector('.gs-overlay').getBoundingClientRect(), c = document.querySelector('#g2-canvas').getBoundingClientRect(); return o.bottom <= c.bottom + 1 && o.right <= c.right + 1 && o.left >= c.left; }")
    check(box, "the overlay lies inside the canvas")
    check(p.locator(".gs-overlay .gs-doc").count() > 0, "each setting says what it does in words under its control")
    p.locator(".gs-overlay summary", has_text="Device").click()
    select = p.locator(".gs-overlay .gs-row", has_text="Denoiser precision").locator("select")
    base = int(p.locator(".gs-gear-dot").inner_text()) if p.locator(".gs-gear-dot").is_visible() else 0
    check(base == p.locator(".gs-overlay .gs-row.is-changed").count() + 0 or base > 0, f"the settings the graph carries show on the gear ({base})")
    row = p.locator(".gs-overlay .gs-row", has_text="Denoiser precision")
    was_changed = row.evaluate("(e) => e.classList.contains('is-changed')")
    select.select_option("fp16")
    p.wait_for_timeout(200)
    now = int(p.locator(".gs-gear-dot").inner_text())
    check(now == base + (0 if was_changed else 1), f"a changed setting is counted on the gear ({base} -> {now})")
    row = p.locator(".gs-overlay .gs-row", has_text="Denoiser precision")
    check(row.evaluate("(e) => e.classList.contains('is-changed')"), "and its row is marked")
    row.locator(".gs-reset").click()
    p.wait_for_timeout(200)
    check(not p.locator(".gs-overlay .gs-row", has_text="Denoiser precision").evaluate("(e) => e.classList.contains('is-changed')"),
          "Reset puts the default back and clears the mark of that row alone")
    p.keyboard.press("Escape")
    check(p.locator(".gs-overlay").is_hidden(), "Esc closes the overlay")
    gear.click()
    p.mouse.click(300, 500)
    check(p.locator(".gs-overlay").is_hidden(), "a click outside closes it")


def issue_marks(server, browser):
    """An addon that does not fit its node is found while editing, not at the run: the card is outlined with a count, the Addons tab carries a dot, the addon is marked with the reason,
    and the entry in the issue list goes to it. A clean graph has no marks."""
    clean = app_in_editor(server, browser, "ok", fixtures.image_graph(server.home, steps=3, out="ok-out"))
    clean.page.wait_for_timeout(1500)
    check(clean.page.locator(".g2-node.has-error").count() == 0 and clean.page.locator(".g2-flag:not([hidden])").count() == 0, "a valid graph shows no problem marks")
    graph = fixtures.image_graph(server.home, steps=3, out="bad-out")
    target = next(n for n in graph["nodes"] if "sampler" in n["class_name"].lower())
    target.setdefault("addons", []).append({"id": "w1", "kind": "Warmup", "enabled": True, "params": {}})
    page = app_in_editor(server, browser, "bad", graph)
    page.page.wait_for_selector(".g2-node.has-error", timeout=8000)
    card = page.page.locator(".g2-node.has-error")
    check(card.count() == 1 and card.locator(".g2-flag:not([hidden])").inner_text().strip() == "1", "only the node with the unfitting addon is outlined, with its count")
    check(card.locator(".g2-tab.has-issue", has_text="Addons").count() == 1, "the Addons tab carries the dot")
    page.page.locator(".issue.clickable").first.click()
    page.page.wait_for_selector(".g2-node.has-error .g2-addon.bad .g2-problem", timeout=5000)
    why = page.page.locator(".g2-addon.bad .g2-problem").inner_text()
    check("Warmup" in why, f"the issue list opens the tab and the addon says why it does not fit ({why!r})")
    page.page.locator(".g2-addon.bad .g2-addon-remove").click()
    page.page.wait_for_function("() => document.querySelectorAll('.g2-node.has-error').length === 0", timeout=8000)
    check(True, "removing the addon clears the marks")


def trainer_parts(server, browser):
    """The trainer's parts have sockets on its card, and wires dragged between a person's own nodes fill them."""
    fixtures.toy_dataset(server.home)
    built = server.api("POST", "/api/v1/starters/sdxl-lora", {"options": {"dataset": "toy", "model": "toy.safetensors", "output": "out"}})
    built = built.get("graph", built)
    trainer = next(n for n in built["nodes"] if n["class_name"] == "DiffusionTrainerNode")["uid"]
    parts = {"budget": "TrainerBudgetNode", "manager": "CacheManagerNode", "order": "BatchOrderNode", "cache": "CaptionCacheNode"}
    uids = {name: f"n_part{chr(97 + i)}{chr(97 + i)}" for i, name in enumerate(parts)}
    built["nodes"] += [{"uid": uids[name], "class_name": cls} for name, cls in parts.items()]
    page = app_in_editor(server, browser, "parts", built)
    p = page.page
    card = lambda uid: f"#g2-canvas .g2-node[data-uid='{uid}']"
    for name, target, port in (("budget", trainer, "slot:budget"), ("manager", trainer, "slot:caches"), ("order", trainer, "slot:order"), ("cache", uids["manager"], "caches")):
        start = p.locator(f"{card(uids[name])} .g2-socket[data-side='out'][data-port='{name}']")
        end = p.locator(f"{card(target)} .g2-socket[data-side='in'][data-port='{port}']")
        check(end.count() == 1, f"the card has the {port} socket")
        a, b = start.bounding_box(), end.bounding_box()
        p.mouse.move(a["x"] + a["width"] / 2, a["y"] + a["height"] / 2)
        p.mouse.down()
        p.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, steps=12)
        p.mouse.up()
        p.wait_for_timeout(300)
        row = p.locator(f"{card(target)} .g2-row[data-port='{port}']").text_content()
        check("wired" in row, f"dragging from {parts[name]} onto it wires it ({row!r})")
    check(p.locator("#g2-canvas path.incorporation").count() == len(parts), "each is drawn as a part's wire")
    p.wait_for_timeout(1500)  # validation is debounced
    errors = [uid for name, uid in uids.items() if p.locator(f"{card(uid)}.has-error").count()]
    check(not errors and not p.locator(f"{card(trainer)}.has-error").count(), f"and the server accepts the wired graph ({errors})")
    if os.environ.get("SHOT"):
        p.screenshot(path=os.environ["SHOT"])


def wire_snapping(server, browser):
    """On a zoomed-out canvas a wire released near a socket lands on it, the socket is marked beforehand, and a click near one changes nothing."""
    page = app_in_editor(server, browser, "snap", {"format": 3, "wires": [], "nodes": [
        {"uid": "n_snaplr", "class_name": "ConstantLRNode", "params": {"lr": 0.001}, "layout": {"x": 40, "y": 40}},
        {"uid": "n_snappb", "class_name": "CaptionPoolNode", "layout": {"x": 900, "y": 420}},
        {"uid": "n_snapca", "class_name": "CaptionsNode", "layout": {"x": 40, "y": 420}}]})
    p = page.page
    p.mouse.move(600, 400)
    for _ in range(6):
        p.mouse.wheel(0, 300)
    p.wait_for_timeout(300)
    socket = lambda uid, side, port: p.locator(f"#g2-canvas .g2-node[data-uid='{uid}'] .g2-socket[data-side='{side}'][data-port='{port}']")
    middle = lambda loc: (lambda b: (b["x"] + b["width"] / 2, b["y"] + b["height"] / 2))(loc.bounding_box())
    a, b = middle(socket("n_snapca", "out", "prompts")), middle(socket("n_snappb", "in", "prompts"))
    wired = lambda: p.locator("#g2-canvas path.g2-edge:not(.drag)").count()
    before = wired()
    p.mouse.move(*a)
    p.mouse.down()
    p.mouse.move(b[0] - 90, b[1] + 40, steps=10)
    check(p.locator(".g2-socket.snap").count() == 0, "far from any socket nothing is marked")
    p.mouse.move(b[0] - 30, b[1] + 12, steps=4)
    check(socket("n_snappb", "in", "prompts").evaluate("e => e.classList.contains('snap')"), "30 px away the input is marked as where the wire will land")
    if os.environ.get("SHOT"):
        p.screenshot(path=os.environ["SHOT"])
    p.mouse.up()
    p.wait_for_timeout(300)
    check(wired() == before + 1 and p.locator(".g2-socket.snap").count() == 0, "released there, it is wired")
    p.mouse.move(b[0] - 8, b[1] + 3)
    p.mouse.down()
    p.mouse.up()
    p.wait_for_timeout(300)
    check(wired() == before + 1, "a click beside a wired input leaves its wire")


def main() -> None:
    with TestServer() as server, Chromium(server.url) as browser:
        for part in (quick_workflow_asks, issue_marks, trainer_parts, wire_snapping, picture_and_size, live_preview, vae_on_addon, app_graph_opens_in_build, settings_gear, text_fields, adapter_list, adapter_node, watch_monitor, monitor_layout, monitor_boxes, monitor_console, watch_follows_after_reopen):
            print(f"\n{part.__name__}")
            try:
                part(server, browser)
            except Exception as error:  # noqa: BLE001
                check(False, f"{part.__name__} stopped: {type(error).__name__}: {str(error)[:400]}")
            stop_all(server)
        problems = [p for p in browser.problems() if "409" not in p]
        print()
        check(not problems, "no script errors or server errors on any page" + (f": {problems[:4]}" if problems else ""))


if __name__ == "__main__":
    from tests.support import finish
    main()
    finish()
