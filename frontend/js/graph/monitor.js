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
import { GROUPS, flows, groupOf, monitorPx } from "../board/looks.js";
import { LiveStreams } from "../board/live.js";
import { StreamState } from "../board/series.js";
import { api } from "../api.js";
import { errText } from "../lib/errors.js";
import { h } from "../lib/dom.js";

const STORE = "graph2.monitor.modules";
const ALL = "all"; // the tab that shows every group, in the order of GROUPS

const remembered = () => {
  try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch { return {}; }
};
const remember = (all) => {
  try { localStorage.setItem(STORE, JSON.stringify(all)); } catch { /* storage may be unavailable */ }
};

class Section {
  constructor(monitor, node, info) {
    this.monitor = monitor;
    this.uid = node.uid;
    this.className = node.class_name;
    this.modules = info.modules;
    this.displays = new Map(); // module name -> {cell, display}
    this.title = h("span", { class: "mon-title" });
    this.chips = h("div", { class: "mon-chips" });
    this.tabs = h("div", { class: "mon-tabs", role: "tablist" });
    this.shown = ALL;
    this.grid = h("div", { class: "mon-grid" });
    this.el = h("section", { class: "mon-section" }, h("header", { class: "mon-head" }, this.title, this.tabs, this.chips), this.grid);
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
    this.chips.replaceChildren(...this.modules.filter(inView).map((m) => h("button", {
      class: "mon-chip", type: "button", text: m.title, title: m.doc || m.title,
      "aria-pressed": String(chosen.has(m.name)), onclick: () => this.toggle(m.name),
    })));
    for (const [name, entry] of this.displays) {
      if (chosen.has(name) && inView(this.modules.find((m) => m.name === name))) continue;
      entry.display.destroy();
      entry.cell.remove();
      this.displays.delete(name);
    }
    for (const module of this.modules) {
      if (!chosen.has(module.name) || !inView(module) || this.displays.has(module.name)) continue;
      const display = createDisplay({ module, state: this.state, ctx: { execution: () => null } });
      const cell = h("div", { class: `mon-cell${flows(module) ? " is-flow" : ""}`, style: `--w:${module.size[0]};--px:${monitorPx(module)}px` },
        h("div", { class: "mon-cell-title", text: module.title }), h("div", { class: "mon-cell-body" }, display.el));
      this.displays.set(module.name, { cell, display });
    }
    // by group, then in the declared order, whatever order they were switched on in
    const order = (m) => GROUPS.findIndex(([key]) => key === groupOf(m));
    const placed = this.modules.filter((m) => this.displays.has(m.name)).sort((a, b) => order(a) - order(b));
    this.grid.replaceChildren(...placed.map((m) => this.displays.get(m.name).cell));
    this.redraw();
  }

  redraw() {
    for (const { display } of this.displays.values()) display.update();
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
    this.root.append(this.bar, this.body);
    this._viewing = null;
    this._queued = new Set();
    this._frame = 0;
    this._live = false;
    for (const type of ["reset", "node:add", "node:remove", "node:title"]) doc.on(type, () => this.sync());
    this.sync();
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
