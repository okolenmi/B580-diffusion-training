/* ---------------------------------------------------------------------------
   graph/monitor.js -- the live displays of the nodes on the canvas.

   A node class lists display modules in the catalog (the trainer: progress, loss, learning rate, step time, memory...).
   For every node of the open graph that has some, this panel keeps one section with a chip per module and the module's
   display (board/displays.js, the renderers the templates page already uses). A section reads the node's stream
   (`node:<uid>`, board/live.js shares one connection per stream), so what it shows survives collapsing the panel and
   a page reload mid-run: the server replays the stream's history on connect. Which modules a person switched on is a
   per-viewer convenience, kept per node class in this browser.
   --------------------------------------------------------------------------- */

import { createDisplay } from "../board/displays.js";
import { GROUPS, containerOf, flows, groupOf, inlineLabel, lookOf, monitorPx, sizeOf } from "../board/looks.js";
import { LiveStreams } from "../board/live.js";
import { StreamState } from "../board/series.js";
import { api } from "../lib/api.js";
import { errText } from "../lib/errors.js";
import { h } from "../lib/dom.js";

const STORE = "graph2.monitor.modules";
const LAYOUT = "graph2.monitor.layout"; // per node class and display: the height and width a person gave it
const ALL = "all"; // the tab that shows every group, in the order of GROUPS

const remembered = () => {
  try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch { return {}; }
};
const remember = (all) => {
  try { localStorage.setItem(STORE, JSON.stringify(all)); } catch { /* storage may be unavailable */ }
};

const store = (key) => ({
  read() {
    try { return JSON.parse(localStorage.getItem(key)) || {}; } catch { return {}; }
  },
  write(all) {
    try { localStorage.setItem(key, JSON.stringify(all)); } catch { /* storage may be unavailable */ }
  },
});
const layouts = store(LAYOUT);

const TALL = new Set(["plot", "console"]); // the containers a person can pull taller and widen (a console only when it keeps a height of its own)
const ZOOMS = [["fit", "Fit"], ["1", "100%"], ["2", "200%"]]; // a picture: scaled down to the box, at its own size, doubled
const MIN_PULL_PX = 120;
const MAX_PULL_PX = 2400;

class Section {
  constructor(monitor, node, info) {
    this.monitor = monitor;
    this.uid = node.uid;
    this.className = node.class_name;
    this.modules = info.modules;
    this.displays = new Map(); // module name -> {cell, display}
    this.opened = false; // a person opened this node (from the line of idle ones) or used its picker: it stays drawn
    this.title = h("span", { class: "mon-title" });
    this.side = h("aside", { class: "mon-side", "aria-label": "Displays" });
    this.tabs = h("div", { class: "mon-tabs", role: "tablist" });
    this.shown = ALL;
    this.grid = h("div", { class: "mon-grid" });
    this.el = h("section", { class: "mon-section" }, h("header", { class: "mon-head" }, this.title, this.tabs), this.layout = h("div", { class: "mon-layout" }, this.grid, this.side));
    // The live stream is acquired only while the panel is shown (setLive): every open stream holds one of
    // the browser's few per-host connections, and sections on a hidden panel would starve ordinary requests.
    this._live = null;
    this._recorded = false;
    this.liveState = new StreamState();
    this.state = this.liveState;
    this.rename(node, info);
    this.render();
  }

  /** Subscribe to the live stream (panel shown) or drop it again (panel hidden); a replayed run's state stays drawn. */
  setLive(on) {
    if (on && !this._live) {
      const stream = this.monitor.live.acquire(`node:${this.uid}`, () => this.monitor.schedule(this));
      this._live = stream;
      this.liveState = stream.state;
      if (!this._recorded && this.state !== stream.state) this.useState(null); // the displays were built on another state: build them on this one
    } else if (!on && this._live) {
      this._live.release();
      this._live = null;
    }
  }

  /** Draw `state` (a replayed run), or the live stream again when null. */
  useState(state) {
    this._recorded = state !== null;
    this.state = state ?? this.liveState;
    for (const { display } of this.displays.values()) display.destroy();
    this.displays.clear();
    this.render();
  }

  rename(node, info) {
    this.title.textContent = node.title || info.display_name || node.class_name;
  }

  chosen() {
    const saved = remembered()[this.className] || {};
    return new Set(this.modules.filter((m) => saved[m.name] ?? m.on_by_default !== false).map((m) => m.name));
  }

  toggle(name) {
    this.opened = true; // switching the last display off must not make the node and its picker vanish
    const all = remembered();
    const now = this.chosen();
    now.has(name) ? now.delete(name) : now.add(name);
    all[this.className] = Object.fromEntries(this.modules.map((m) => [m.name, now.has(m.name)]));
    remember(all);
    this.render();
  }

  /** The groups this node has displays in, in GROUPS order: [key, title]. */
  groups() {
    const present = new Set(this.modules.map(groupOf));
    return GROUPS.filter(([key]) => present.has(key));
  }

  show(group) {
    this.shown = group;
    this.render();
  }

  render() {
    const chosen = this.chosen();
    const groups = this.groups();
    if (this.shown !== ALL && !groups.some(([key]) => key === this.shown)) this.shown = ALL;
    this.tabs.hidden = groups.length < 2;
    this.tabs.replaceChildren(...[[ALL, "All"], ...groups].map(([key, title]) => h("button", {
      class: "mon-tab", type: "button", role: "tab", text: title, "aria-selected": String(key === this.shown), onclick: () => this.show(key),
    })));
    const inView = (m) => this.shown === ALL || groupOf(m) === this.shown;
    this.renderSide(chosen);
    for (const [name, entry] of this.displays) {
      if (chosen.has(name) && inView(this.modules.find((m) => m.name === name))) continue;
      entry.display.destroy();
      entry.cell.remove();
      this.displays.delete(name);
    }
    for (const module of this.modules) {
      if (!chosen.has(module.name) || !inView(module) || this.displays.has(module.name)) continue;
      const display = createDisplay({ module, state: this.state, ctx: { execution: () => null } });
      const cell = this.cell(module, display);
      this.displays.set(module.name, { cell, display });
    }
    // by group, then in the declared order, whatever order they were switched on in
    const order = (m) => GROUPS.findIndex(([key]) => key === groupOf(m));
    const placed = this.modules.filter((m) => this.displays.has(m.name)).sort((a, b) => order(a) - order(b));
    this.grid.replaceChildren(...placed.map((m) => this.displays.get(m.name).cell));
    this.redraw();
  }

  /** The picker: every display of the node, whichever tab is open, with a box to switch it on or off, under its group's name. */
  renderSide(chosen) {
    // a single display needs no list, until it is off: then the list is the way back
    const alone = this.modules.length < 2 && chosen.size > 0;
    this.layout.classList.toggle("is-alone", alone);
    if (alone) return;
    const parts = [h("div", { class: "mon-side-title", text: "Displays" })];
    for (const [key, title] of GROUPS) {
      const here = this.modules.filter((m) => groupOf(m) === key);
      if (!here.length) continue;
      parts.push(h("div", { class: "mon-side-group" }, h("b", { text: title }), ...here.map((m) => h("label", { class: "mon-pick", title: m.doc || m.title },
        h("input", { type: "checkbox", checked: chosen.has(m.name), onchange: () => this.toggle(m.name) }), h("span", { text: m.title })))));
    }
    this.side.replaceChildren(...parts);
  }

  /** What a person changed about one display: {px?, span?}. */
  saved(name) {
    return (layouts.read()[this.className] || {})[name] || {};
  }

  keep(name, patch) {
    const all = layouts.read();
    const mine = (all[this.className] ||= {});
    mine[name] = { ...mine[name], ...patch };
    layouts.write(all);
  }

  /** One display's box: its container decides the look, its kind the room; a plot or a tall console can be pulled taller and made full width. */
  cell(module, display) {
    const look = lookOf(module);
    const kind = containerOf(module);
    const mine = this.saved(module.name);
    const inline = inlineLabel(module);
    const tall = TALL.has(kind) && !look.fit;
    const cell = h("div", {
      class: `mon-cell kind-${kind}${flows(module) ? " is-flow" : ""}${look.fit && !flows(module) ? " is-fit" : ""}${tall ? " is-tall" : ""}${inline ? " is-inline" : ""}`,
      style: `--w:${mine.span ?? sizeOf(module)[0]};--px:${Math.round(mine.px ?? monitorPx(module))}px`,
    });
    const title = h("div", { class: "mon-cell-title", text: module.title });
    if (inline) {
      // the name runs in the same flow as the text, so a short value sits beside it and a long one wraps under it
      cell.append(h("div", { class: "mon-cell-body" }, title, display.el));
      return cell;
    }
    const head = h("div", { class: "mon-cell-head" }, title);
    if (kind === "picture") {
      const zoom = mine.zoom || "fit";
      const set = (value) => {
        cell.dataset.zoom = value;
        for (const button of head.querySelectorAll(".mon-zoom")) button.setAttribute("aria-pressed", String(button.dataset.zoom === value));
      };
      head.append(...ZOOMS.map(([value, text]) => h("button", { class: "mon-zoom", type: "button", "data-zoom": value, text, title: `Pictures: ${text}`,
        onclick: () => { set(value); this.keep(module.name, { zoom: value }); } })));
      set(zoom);
    }
    if (tall) {
      const base = sizeOf(module)[0];
      head.append(h("button", { class: "mon-cell-width", type: "button", title: "Half or full width", text: "⇔", onclick: () => {
        const now = Number(cell.style.getPropertyValue("--w"));
        const next = now >= 12 ? Math.min(6, base) : 12;
        cell.style.setProperty("--w", String(next));
        this.keep(module.name, { span: next });
      } }));
    }
    cell.append(head, h("div", { class: "mon-cell-body" }, display.el));
    if (tall && typeof ResizeObserver === "function") {
      // the browser's own drag handle writes an inline height; take it over into the display's remembered height
      new ResizeObserver(() => {
        const px = Math.round(cell.getBoundingClientRect().height);
        if (!cell.style.height || px < MIN_PULL_PX || px > MAX_PULL_PX) return;
        cell.style.setProperty("--px", `${px}px`);
        cell.style.height = "";
        this.keep(module.name, { px });
      }).observe(cell);
    }
    return cell;
  }

  /** True when this node has nothing to draw: none of its displays is switched on, or every one shown is on its "waiting" or "—" face. Opening it from the line below keeps it. */
  idle() {
    if (this.opened) return false;
    if (!this.chosen().size) return true;
    if (!this.displays.size) return false;
    return [...this.displays.values()].every(({ cell }) => cell.querySelector(".bd-empty, .is-empty"));
  }

  redraw() {
    for (const { display } of this.displays.values()) display.update();
    this.monitor.arrange();
  }

  destroy() {
    for (const { display } of this.displays.values()) display.destroy();
    this.setLive(false);
    this.el.remove();
  }
}

export class Monitor {
  /** @param root where the sections go  @param doc the graph document  @param shapes the catalog's node infos */
  constructor(root, doc, shapes, { live = new LiveStreams() } = {}) {
    this.root = root;
    this.doc = doc;
    this.shapes = shapes;
    this.live = live;
    this.sections = new Map(); // uid -> Section
    this.empty = h("div", { class: "console-line info", text: "No node of this graph has live displays yet (add a Diffusion Trainer)." });
    this.bar = h("div", { class: "mon-bar", hidden: true });
    this.body = h("div", { class: "mon-sections" });
    this.waiting = h("div", { class: "mon-waiting", hidden: true });
    this.root.append(this.bar, this.body, this.waiting);
    this._viewing = null;
    this._queued = new Set();
    this._frame = 0;
    this._live = false;
    for (const type of ["reset", "node:add", "node:remove", "node:title"]) doc.on(type, () => this.sync());
    this.sync();
  }

  /** A node with nothing to show takes no room: its name goes into one line under the others, where it can be opened (to see its displays, or to switch one on). */
  arrange() {
    const waiting = [];
    const off = [];
    for (const section of this.sections.values()) {
      const quiet = section.idle();
      section.el.hidden = quiet;
      if (quiet) (section.chosen().size ? waiting : off).push(section);
    }
    this.waiting.hidden = !waiting.length && !off.length;
    const names = (list) => list.flatMap((section, i) => [
      i ? " · " : "",
      h("button", { class: "mon-waiting-open", type: "button", title: "Open this node's displays", text: section.title.textContent,
        onclick: () => { section.opened = true; this.arrange(); } }),
    ]);
    this.waiting.replaceChildren(
      ...(waiting.length ? ["Nothing to show yet: ", ...names(waiting)] : []),
      ...(waiting.length && off.length ? [h("span", { class: "mon-waiting-gap" })] : []),
      ...(off.length ? ["Switched off: ", ...names(off)] : []),
    );
  }

  /** Redraw at most once per animation frame, however fast the frames arrive. */
  schedule(section) {
    this._queued.add(section);
    if (this._frame) return;
    this._frame = requestAnimationFrame(() => {
      this._frame = 0;
      const due = [...this._queued];
      this._queued.clear();
      for (const s of due) s.redraw();
    });
  }

  sync() {
    const wanted = new Map();
    for (const node of this.doc.nodes.values()) {
      const info = this.shapes.info(node.class_name);
      if (info?.modules?.length) wanted.set(node.uid, { node, info });
    }
    for (const [uid, section] of this.sections) {
      const keep = wanted.get(uid);
      if (keep && keep.node.class_name === section.className) { section.rename(keep.node, keep.info); continue; }
      section.destroy();
      this.sections.delete(uid);
    }
    for (const [uid, { node, info }] of wanted) {
      if (!this.sections.has(uid)) {
        const section = new Section(this, node, info);
        section.setLive(this._live);
        this.sections.set(uid, section);
      }
    }
    this.body.replaceChildren(...(this.sections.size ? [...this.sections.values()].map((s) => s.el) : [this.empty]));
    this.arrange();
  }

  /**
   * Show the curves of run `id` (finished or stopped), or the live ones when `id` is null or the run is still going.
   * The server keeps what each node reported, so a past run can be looked at after a restart.
   */
  async showRun(id, live = false) {
    const token = (this._viewing = Symbol("view"));
    if (id == null || live) return this.showLive();
    let note = `Curves of run #${id}`;
    const states = new Map();
    try {
      for (const uid of this.sections.keys()) {
        const { frames } = await api(`/graphs/executions/${id}/monitor/${encodeURIComponent(`node:${uid}`)}`);
        if (this._viewing !== token) return;
        const state = new StreamState();
        for (const frame of frames) state.applyFrame(frame);
        states.set(uid, frames.length ? state : null);
      }
    } catch (err) {
      note = `Curves of run #${id} could not be read: ${errText(err)}`;
    }
    if (this._viewing !== token) return;
    for (const [uid, section] of this.sections) {
      const state = states.get(uid);
      section.useState(state ?? new StreamState());
    }
    const none = this.sections.size && [...states.values()].every((s) => !s);
    this.bar.replaceChildren(
      h("span", { text: none ? `${note}: nothing was recorded for the nodes on the canvas.` : `${note}.` }),
      h("button", { class: "btn small", type: "button", text: "Back to live", onclick: () => this.showLive() }),
    );
    this.bar.hidden = false;
  }

  showLive() {
    this._viewing = null;
    this.bar.hidden = true;
    this.shown();
    for (const section of this.sections.values()) section.useState(null);
  }

  /** The panel was opened: subscribe the sections again and redraw charts measured while hidden. */
  shown() {
    this._live = true;
    for (const s of this.sections.values()) { s.setLive(true); s.redraw(); }
  }

  /** The panel was closed: drop the sections' streams so ordinary requests keep a browser connection. */
  hidden() {
    this._live = false;
    for (const s of this.sections.values()) s.setLive(false);
  }
}
