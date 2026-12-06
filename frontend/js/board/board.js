/* ---------------------------------------------------------------------------
   board/board.js -- the grid of blocks, for both a template page and a
   monitor window (one engine, two hosts).

   What it owns: turning a template document + the backend's modules answer
   into DOM -- a CSS grid whose cells are the document's `x/y/w/h` -- and, in
   edit mode, drag, resize, collapse, rename and remove. What it does not
   own: the document (the page passes it in and is told when it changed),
   the network (the page fetches modules/resolutions and hands them over)
   and the arithmetic (board/layout.js, board/model.js, board/series.js --
   all pure and unit-tested).

   Two modes, one document:
     use   -- the blocks are the interface. Fields are editable, displays
              are live, nothing moves. (Collapsing a block is still allowed:
              it hides what you do not want to look at.)
     edit  -- the layout is editable too. Headers become drag handles, the
              corner resizes, blocks can be renamed or removed.

   Blocks are created once and then *re-placed* (a style change), never
   rebuilt, when the layout moves: a chart keeps its data, a half-typed
   field keeps its focus. A block's content is rebuilt only when what it
   points at actually changed (`contentKey`).

   On a narrow screen (< NARROW_PX) the grid collapses to one column in
   reading order and drag is disabled -- a phone is for *using* a page.
   Only the outermost board measures the screen; boards inside a section
   are told, because a section is narrow on a desktop too.

   A card may be a *section* (`block.container`): its content is a
   ContainerView -- tabs, each tab a Board of its own. The cards of every
   board are one document, so ids are minted from `ids()` (all of them),
   and a click on a card in edit mode is reported through `onSelect` so the
   page can show an inspector and know where "add" should land.
   --------------------------------------------------------------------------- */

import { ActionCard } from "./actions.js";
import { ContainerView } from "./container.js";
import { createDisplay } from "./displays.js";
import { buildFieldControl } from "./fields.js";
import { HistoryCard, QueueCard } from "./runs.js";
import {
  cellDelta, columnWidth, displayRows, effH, flowOrder, keyNudge, moveTo, resizeTo, resolve, setCollapsed,
} from "./layout.js";
import {
  addBlock, addContainerBlock, addNodeSection, addNoteBlock, collectIds, fieldLayout, findTarget, gridMetrics, patchBlock, removeBlock, titleFor,
} from "./model.js";

export const NARROW_PX = 640;

const STATUS_TEXT = {
  wired: "set by the graph",
  missing_node: "missing",
  unknown_class: "missing",
  missing_module: "missing",
};

const h = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

function button(label, title, cls = "") {
  const b = h("button", `bd-tool ${cls}`.trim(), label);
  b.type = "button";
  b.title = title;
  b.setAttribute("aria-label", title);
  return b;
}

/** Every board on screen: a drag asks which of them the pointer is over. */
const LIVE = new Set();

export class Board {
  /**
   * @param {HTMLElement} container
   * @param {object} opts
   * @param {import("./live.js").LiveStreams} opts.live
   * @param {object} [opts.ctx]       passed to displays (`ctx.execution()`)
   * @param {(reason: string) => void} [opts.onChange]  "layout" | "blocks" | "value" | "title"
   * @param {(msg: string, kind?: string) => void} [opts.onNote]
   * @param {() => Set<string>} [opts.ids]  every card id of the document (default: this board's own)
   * @param {(sel: {board: Board, id: string|null, view?: object}) => void} [opts.onSelect]
   * @param {boolean} [opts.nested]  sized by its parent, not by its own width
   * @param {{allows: (id: string, board: Board) => boolean, drop: (id: string, board: Board, cell: {x: number, y: number}) => void}} [opts.drag]
   *        a card dragged out of its board onto another (into a box, or out of one): may it go there, and put it there
   */
  constructor(container, { live, ctx = {}, onChange = () => {}, onNote = () => {}, ids = null, onSelect = null, nested = false, drag = null }) {
    this.container = container;
    this.live = live;
    this.ctx = ctx;
    this.onChange = onChange;
    this.onNote = onNote;
    this.ids = ids || (() => collectIds(this.doc ? this.doc.blocks : []));
    this.onSelect = onSelect;
    this.nested = nested;
    this.drag = drag;
    this.alive = true;
    this.doc = null;
    this.modules = null;
    this.statuses = {};
    this.mode = "use";
    this.entries = new Map(); // block id -> entry
    this.narrow = false;
    this._pending = new Set();
    this._raf = 0;

    this.root = h("div", nested ? "bd-grid is-nested" : "bd-grid");
    LIVE.add(this);
    this.empty = h("div", "bd-grid-empty");
    container.append(this.root, this.empty);

    this.root.addEventListener("pointerdown", (ev) => {
      if (ev.target !== this.root || this.mode !== "edit" || !this.onSelect || ev.bdSelected) return;
      ev.bdSelected = true;
      this.onSelect({ board: this, id: null });
    });
    this._ro = null;
    this._tick = 0;
    if (!nested) {
      this._ro = new ResizeObserver(() => this.setNarrow(container.clientWidth < NARROW_PX));
      this._ro.observe(container);
      this.narrow = container.clientWidth > 0 && container.clientWidth < NARROW_PX;
    }

    // Elapsed-time readouts (run status) tick without any stream frame.
    this._tick = setInterval(() => {
      for (const e of this.entries.values()) if (e.tick) e.display.update();
    }, 1000);
  }

  destroy() {
    this.alive = false;
    LIVE.delete(this);
    clearInterval(this._tick);
    cancelAnimationFrame(this._raf);
    if (this._ro) this._ro.disconnect();
    for (const e of this.entries.values()) this._disposeContent(e);
    this.entries.clear();
    this.container.replaceChildren();
  }

  /* ---- inputs ---------------------------------------------------------- */

  setDoc(doc) {
    this.doc = doc;
    for (const e of this.entries.values()) { this._disposeContent(e); e.el.remove(); }
    this.entries.clear();
    this.sync();
  }

  setModules(modules) {
    this.modules = modules;
    for (const v of this._views()) v.setModules(modules);
    this.sync();
  }

  /** @param {Record<string, {status: string, detail: string}>} statuses */
  setStatuses(statuses) {
    this.statuses = statuses || {};
    for (const v of this._views()) v.setStatuses(this.statuses);
    this.sync();
  }

  setMode(mode) {
    this.mode = mode;
    this.root.classList.toggle("bd-edit", mode === "edit");
    for (const v of this._views()) v.setMode(mode);
    if (this.doc) this.sync(); // a note is drawn differently in each mode
    this.applyLayout();
    this._updateEmpty();
  }

  /** The phone layout, as decided by the outermost board. */
  setNarrow(narrow) {
    if (narrow === this.narrow) return;
    this.narrow = narrow;
    this.applyLayout();
  }

  /** Redraw every display now (e.g. after the run state changed). */
  refreshDisplays() {
    for (const e of this.entries.values()) {
      if (e.display) e.display.update();
      if (e.view) e.view.refreshDisplays();
    }
  }

  /** Re-evaluate field gating (a value elsewhere may have moved a gate). */
  refreshFields() {
    for (const e of this.entries.values()) {
      if (e.field) e.field.refresh();
      if (e.view) e.view.refreshFields();
    }
  }

  *_views() {
    for (const e of this.entries.values()) if (e.view) yield e.view;
  }

  /** This board and every board inside its sections (those showing a tab), outermost first. */
  *boards() {
    yield this;
    for (const v of this._views()) yield* v.boards();
  }

  /** `{board, block}` of the card `id` in this board or any inside it, or null. */
  find(id) {
    for (const b of this.boards()) {
      const block = b.doc && b.doc.blocks.find((x) => x.id === id);
      if (block) return { board: b, block };
    }
    return null;
  }

  /** Mark the selected cards (an id or a set of ids) and one board as where new cards land (edit mode's visual cues). */
  mark(selected, targetBoard) {
    const chosen = selected instanceof Set ? selected : new Set([selected]);
    for (const b of this.boards()) {
      b.root.classList.toggle("bd-target", b === targetBoard && b.nested);
      for (const [id, e] of b.entries) e.el.classList.toggle("is-selected", chosen.has(id));
    }
  }

  /* ---- document operations the page calls ------------------------------ */

  addRef(ref) { return this._commit(addBlock(this.doc, ref, this.modules, this.ids(), this.nested)); }

  /** A free-text note, or (`look: "heading"`) a one-line heading that stands without a frame. */
  addNote(look = "text") { return this._commit(addNoteBlock(this.doc, this.ids(), look)); }

  /** An empty section card. */
  addSection() { return this._commit(addContainerBlock(this.doc, this.ids())); }

  /** A section with every field of a node as cards: its settings as one form. */
  addNodeSection(nodeId) { return this._commit(addNodeSection(this.doc, nodeId, this.modules, this.ids())); }

  /** Replace every card with `blocks` (a plan from monitor_plan.js): one change, one undo step for whoever listens. */
  replaceCards(blocks) {
    this.doc.blocks = blocks;
    this.sync();
    this.onChange("blocks");
  }

  removeId(id) {
    this.doc.blocks = removeBlock(this.doc, id).blocks;
    this.sync();
    this.onChange("blocks");
  }

  /** Change a card's own fields (title, style, options, collapsed). `reason` is what `onChange` reports. */
  update(id, patch, reason = "title") {
    if (!this.doc.blocks.some((b) => b.id === id)) return;
    this.doc.blocks = patchBlock(this.doc, id, patch).blocks;
    this.sync();
    this.onChange(reason);
  }

  _commit(next) {
    if (next === this.doc) return null;
    const before = new Set(this.doc.blocks.map((b) => b.id));
    this.doc.blocks = next.blocks;
    this.sync();
    this.onChange("blocks");
    const added = this.doc.blocks.find((b) => !before.has(b.id)) || null;
    const entry = added && this.entries.get(added.id);
    if (entry) entry.el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    return added;
  }

  /* ---- build / sync ---------------------------------------------------- */

  /** Make the DOM match the document: create new blocks, drop removed
      ones, rebuild content whose target changed, re-place everything. */
  sync() {
    if (!this.doc) return;
    const ids = new Set(this.doc.blocks.map((b) => b.id));
    for (const [id, e] of this.entries) {
      if (!ids.has(id)) { this._disposeContent(e); e.el.remove(); this.entries.delete(id); }
    }
    for (const block of this.doc.blocks) {
      let entry = this.entries.get(block.id);
      if (!entry) {
        entry = this._createEntry(block);
        this.entries.set(block.id, entry);
        this.root.append(entry.el);
      }
      entry.block = block;
      this._renderHeader(entry);
      const key = this._contentKey(block);
      if (entry.contentKey !== key) this._buildContent(entry, key);
    }
    this.applyLayout();
    this._updateEmpty();
  }

  _contentKey(block) {
    if (block.container) return "container";
    if (block.ref.scope === "note") return `note|${this.mode}|${(block.options && block.options.look) || "text"}`;
    const st = this.statuses[block.id];
    const { node, descriptor } = findTarget(block.ref, this.modules);
    // value/has_value change with every keystroke; they must not rebuild a
    // control the person is typing into.
    const stable = descriptor
      ? JSON.stringify(descriptor, (k, v) => (k === "value" || k === "has_value" ? undefined : v))
      : "none";
    // A field card in a row draws its own name, so the name and the layout are part of what it is.
    const look = block.ref.kind === "field" ? `|${titleFor(block, this.modules).title}|${JSON.stringify((block.options && [block.options.layout, block.options.hideLabel]) || "")}` : "";
    const row = block.ref.kind === "display" ? `|${this._isRow(block)}|${titleFor(block, this.modules).title}` : "";
    return `${st ? st.status : "ok"}|${this.modules ? "m" : "-"}|${node ? node.stream : ""}|${stable}${look}${row}`;
  }

  _createEntry(block) {
    const el = h("article", "bd-block");
    el.dataset.id = block.id;
    el.dataset.kind = block.container ? "container" : block.ref.kind;
    const head = h("header", "bd-head");
    const grip = h("span", "bd-grip", "⋮⋮");
    grip.setAttribute("aria-hidden", "true");
    const titles = h("div", "bd-titles");
    const title = h("span", "bd-title");
    const sub = h("span", "bd-sub");
    titles.append(title, sub);
    const badge = h("span", "bd-badge");
    badge.hidden = true;
    const tools = h("div", "bd-tools");
    const collapse = button("▾", "Collapse / expand");
    const rename = button("✎", "Rename this block", "bd-edit-only");
    const remove = button("✕", "Remove this block from the page", "bd-edit-only");
    // A one-line card has no header to hold the tools: this corner button stands in for it.
    const floating = button("✕", "Remove this card (or press Delete)", "bd-float-remove");
    tools.append(collapse, rename, remove);
    head.append(grip, titles, badge, tools);
    const body = h("div", "bd-body");
    const resizer = h("div", "bd-resize");
    resizer.title = "Drag to resize";
    el.append(head, body, resizer, floating);

    const entry = {
      el, head, title, sub, badge, body, block, contentKey: null,
      display: null, field: null, view: null, release: null, tick: false, lastUpdate: 0,
    };

    collapse.addEventListener("click", () => this._toggleCollapse(entry.block.id));
    remove.addEventListener("click", () => this.removeId(entry.block.id));
    floating.addEventListener("click", () => this.removeId(entry.block.id));
    rename.addEventListener("click", () => this._startRename(entry));
    title.addEventListener("dblclick", () => { if (this.mode === "edit") this._startRename(entry); });
    head.addEventListener("pointerdown", (ev) => this._startDrag(ev, entry, "move"));
    resizer.addEventListener("pointerdown", (ev) => this._startDrag(ev, entry, "resize"));
    head.tabIndex = 0;
    head.addEventListener("keydown", (ev) => this._onKey(ev, entry));
    // Innermost card wins: the event reaches the section's card afterwards.
    el.addEventListener("pointerdown", (ev) => {
      if (this.mode !== "edit" || !this.onSelect || ev.bdSelected) return;
      ev.bdSelected = true;
      this.onSelect({ board: this, id: entry.block.id, view: entry.view, extend: ev.ctrlKey || ev.metaKey || ev.shiftKey });
    });
    return entry;
  }

  _renderHeader(entry) {
    const { block } = entry;
    const t = titleFor(block, this.modules);
    if (!entry.renaming) entry.title.textContent = t.title;
    entry.sub.textContent = t.subtitle;
    const row = this._isRow(block);
    entry.el.classList.toggle("is-row", row);
    entry.el.classList.toggle("is-untitled", !!(block.options && block.options.hideLabel));
    entry.el.dataset.tone = (block.options && block.options.tone) || "";
    const st = this.statuses[block.id];
    const label = st && st.status !== "ok" ? STATUS_TEXT[st.status] || st.status : "";
    entry.badge.hidden = !label;
    entry.badge.textContent = label;
    entry.badge.title = st ? st.detail : "";
    entry.badge.dataset.status = st ? st.status : "";
    entry.el.dataset.status = st ? st.status : "ok";
    entry.el.dataset.style = block.style || "plain";
    entry.el.classList.toggle("is-collapsed", !!block.collapsed);
    entry.body.hidden = !!block.collapsed;
  }

  /** A one-line value laid out as a row ("name: value") has no title tab: its name is part of the row. */
  _isRow(block) {
    if (block.container || block.ref.scope === "note") return false;
    const st = this.statuses[block.id];
    const { descriptor } = findTarget(block.ref, this.modules);
    if (!descriptor || (st && st.status === "wired")) return false;
    if (block.ref.kind === "field") return fieldLayout(block, descriptor, this.nested) === "inline";
    // A sentence a node reports ("what it is doing") has the same shape: a name and one line.
    return block.ref.kind === "display" && descriptor.kind === "line" && (this.nested || block.h < 2);
  }

  _disposeContent(entry) {
    if (entry.display) { entry.display.destroy(); entry.display = null; }
    if (entry.release) { entry.release(); entry.release = null; }
    if (entry.view) { entry.view.destroy(); entry.view = null; }
    entry.field = null;
    entry.tick = false;
    entry.body.replaceChildren();
  }

  _buildContent(entry, key) {
    this._disposeContent(entry);
    entry.contentKey = key;
    const { block } = entry;
    if (block.container) { this._buildSection(entry); return; }
    if (block.ref.scope === "note") { this._buildNote(entry); return; }
    const st = this.statuses[block.id];
    const status = st ? st.status : "ok";

    if (!this.modules) { entry.body.append(h("div", "bd-empty", "loading…")); return; }

    const { node, descriptor } = findTarget(block.ref, this.modules);
    if (status.startsWith("missing") || status === "unknown_class" || !descriptor) {
      const box = h("div", "bd-orphan");
      box.append(
        h("strong", "", "This block has lost its target."),
        h("span", "", st && st.detail ? st.detail : "The graph no longer has what this block shows."),
      );
      if (this.mode === "edit") box.append(h("span", "bd-orphan-hint", "Remove it with ✕, or restore the node in the graph."));
      entry.body.append(box);
      return;
    }

    if (block.ref.kind === "field") {
      if (status === "wired") {
        entry.body.append(h("div", "bd-wired",
          "This value comes from another node in the graph, so it is not set here."));
        return;
      }
      const siblings = node ? node.fields : this.modules.graph_fields;
      const field = buildFieldControl({
        block, descriptor, siblings, doc: this.doc, label: titleFor(block, this.modules).title, nested: this.nested,
        onChange: (origin) => { this.refreshFields(); this.onChange(origin); },
        onNote: this.onNote,
      });
      entry.field = field;
      // A row has no header to drag by: its name does that.
      if (field.label) field.label.addEventListener("pointerdown", (ev) => this._startDrag(ev, entry, "move"));
      entry.body.append(field.el);
      return;
    }

    if (block.ref.kind === "action") {
      const handle = this.live.acquire(node.stream, () => this._schedule(entry));
      entry.release = handle.release;
      entry.display = new ActionCard({ descriptor, node, state: handle.state, ctx: this.ctx, onNote: this.onNote });
      entry.tick = true; // the button follows the run's state, which changes without a frame
      entry.body.append(entry.display.el);
      return;
    }

    // runs of the app: persisted state the page polls, not a stream
    if (descriptor.kind === "history" || descriptor.kind === "queue") {
      entry.display = new (descriptor.kind === "history" ? HistoryCard : QueueCard)({ ctx: this.ctx });
      entry.tick = true;
      entry.body.append(entry.display.el);
      entry.display.update();
      return;
    }

    // display
    const streamId = descriptor.stream || (node && node.stream) || null;
    let state = null;
    if (streamId) {
      const handle = this.live.acquire(streamId, () => this._schedule(entry));
      entry.release = handle.release;
      state = handle.state;
    }
    entry.display = createDisplay({
      module: descriptor, state: state || emptyState(), ctx: this.ctx,
    });
    entry.tick = descriptor.kind === "status";
    if (this._isRow(block)) {
      const label = h("label", "bd-flabel", titleFor(block, this.modules).title);
      label.addEventListener("pointerdown", (ev) => this._startDrag(ev, entry, "move"));
      const control = h("div", "bd-control");
      control.append(entry.display.el);
      const wrap = h("div", "bd-field bd-field-inline bd-field-line");
      wrap.append(label, control);
      entry.body.append(wrap);
    } else {
      entry.body.append(entry.display.el);
    }
    entry.display.update();
  }

  _buildSection(entry) {
    const view = new ContainerView(entry.body, {
      live: this.live, ctx: this.ctx, onNote: this.onNote, ids: this.ids, onSelect: this.onSelect, drag: this.drag,
    }, { nested: true, onChange: (reason) => this.onChange(reason) });
    view.modules = this.modules;
    view.statuses = this.statuses;
    view.mode = this.mode;
    view.narrow = this.narrow;
    view.setContainer(entry.block.container, this.doc.graph);
    entry.view = view;
  }

  /** A note is text the person wrote: a textarea while editing the page, plain text (line breaks kept) in use. */
  _buildNote(entry) {
    const { block } = entry;
    const text = (block.options && block.options.text) || "";
    const heading = (block.options && block.options.look) === "heading";
    if (this.mode !== "edit") {
      entry.body.append(h("div", heading ? "bd-heading-text" : "bd-note-text", text || " "));
      return;
    }
    const area = h(heading ? "input" : "textarea", `cfg-input bd-note-edit${heading ? " bd-heading-edit" : ""}`);
    if (heading) area.type = "text";
    area.value = text;
    area.placeholder = heading ? "Heading" : "Write a note for whoever uses this page";
    area.maxLength = heading ? 120 : 2000;
    area.addEventListener("input", () => {
      const current = entry.block;
      this.doc.blocks = patchBlock(this.doc, current.id, { options: { ...(current.options || {}), text: area.value } }).blocks;
      entry.block = this.doc.blocks.find((b) => b.id === current.id) || current;
      this.onChange("text");
    });
    entry.body.append(area);
  }

  /* ---- throttled redraw ------------------------------------------------ */

  _schedule(entry) {
    this._pending.add(entry);
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = 0;
      const now = performance.now();
      for (const e of [...this._pending]) {
        if (!e.display || e.block.collapsed) { this._pending.delete(e); continue; }
        const min = e.block.ref.kind === "display" && e.display.el.querySelector("canvas") ? 250 : 80;
        if (now - e.lastUpdate >= min) {
          e.lastUpdate = now;
          this._pending.delete(e);
          e.display.update();
        }
      }
      if (this._pending.size) this._schedule([...this._pending][0]);
    });
  }

  /* ---- layout ---------------------------------------------------------- */

  applyLayout() {
    if (!this.doc) return;
    const cols = this.narrow ? 1 : this.doc.columns;
    this.root.style.setProperty("--bd-cols", String(cols));
    const { rowPx, gapPx } = this.metrics();
    this.root.style.setProperty("--bd-row", `${rowPx}px`);
    this.root.style.setProperty("--bd-gap", `${gapPx}px`);
    this.root.style.setProperty("--bd-step", `${rowPx + gapPx}px`); // one row and its gap: the tab strip of a box is exactly this tall, so using the page gives it back in whole rows
    this.root.classList.toggle("bd-narrow", this.narrow);
    const order = new Map(flowOrder(this.doc.blocks).map((b, i) => [b.id, i]));
    const lent = (b) => (this.mode !== "edit" && b.container && b.container.tabs.length < 2 ? 1 : 0);
    const shown = displayRows(this.doc.blocks, cols, lent);
    let bottom = 0;
    for (const { y, rows } of shown.values()) bottom = Math.max(bottom, y + rows);
    for (const b of this.doc.blocks) {
      const e = this.entries.get(b.id);
      if (!e) continue;
      e.block = b;
      const { y, rows } = shown.get(b.id) || { y: b.y, rows: effH(b) };
      if (this.narrow) {
        e.el.style.gridColumn = "1";
        e.el.style.gridRow = `auto / span ${rows}`;
        e.el.style.order = String(order.get(b.id));
      } else {
        e.el.style.gridColumn = `${b.x + 1} / span ${b.w}`;
        e.el.style.gridRow = `${y + 1} / span ${rows}`;
        e.el.style.order = "";
      }
      e.el.classList.toggle("is-last-row", !this.narrow && y + rows === bottom);
      e.el.classList.toggle("is-collapsed", !!b.collapsed);
      e.body.hidden = !!b.collapsed;
      if (e.view) e.view.setNarrow(this.narrow);
    }
  }

  metrics() { return gridMetrics(this.doc && this.doc.grid); }

  _updateEmpty() {
    const none = !this.doc || this.doc.blocks.length === 0;
    this.empty.hidden = !none;
    this.empty.textContent = this.mode === "edit"
      ? "Nothing here yet. Add blocks from the list on the right."
      : "This page is empty. Switch to Edit to add blocks.";
  }

  _toggleCollapse(id) {
    const b = this.doc.blocks.find((x) => x.id === id);
    if (!b) return;
    this.doc.blocks = setCollapsed(this.doc.blocks, id, !b.collapsed, this.doc.columns);
    this.applyLayout();
    this.onChange("layout");
  }

  /* ---- rename ---------------------------------------------------------- */

  _startRename(entry) {
    if (entry.renaming) return;
    entry.renaming = true;
    const { block } = entry;
    const input = h("input", "bd-rename");
    input.type = "text";
    input.maxLength = 120;
    input.value = titleFor(block, this.modules).title;
    input.setAttribute("aria-label", "Block title");
    entry.title.replaceChildren(input);
    input.focus();
    input.select();
    const finish = (commit) => {
      if (!entry.renaming) return;
      entry.renaming = false;
      const text = input.value.trim();
      if (commit) {
        const t = titleFor({ ...block, title: null }, this.modules);
        const next = text && text !== t.defaultTitle ? text : null;
        if (next !== (block.title || null)) {
          this.doc.blocks = patchBlock(this.doc, block.id, { title: next }).blocks;
          this.onChange("title");
        }
      }
      this.sync();
    };
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); finish(true); }
      else if (ev.key === "Escape") { ev.preventDefault(); finish(false); }
      ev.stopPropagation();
    });
    input.addEventListener("blur", () => finish(true));
    input.addEventListener("pointerdown", (ev) => ev.stopPropagation());
  }

  /* ---- drag / resize / keyboard (edit mode) ----------------------------- */

  /** Where every other board is, measured before the card starts to move: a board that reflows around the dragged card must not move
      its own target away from the pointer. Returns the innermost board at a point, or null. */
  _boardFinder(entry) {
    const spots = [...LIVE].filter((b) => b.alive && !entry.el.contains(b.container)).map((b) => ({ b, r: b.container.getBoundingClientRect() }))
      .filter(({ r }) => r.width > 0 && r.height > 0);
    return (x, y) => {
      let best = null;
      for (const spot of spots) {
        const { r } = spot;
        if (x < r.left || x > r.right || y < r.top || y > r.bottom) continue;
        if (!best || r.width * r.height < best.r.width * best.r.height) best = spot;
      }
      return best && best.b;
    };
  }

  /** The cell of `board` that a dragged card's top-left corner is over, the pointer having taken the card `grab` px from its corner. */
  _cellIn(board, ev, grab) {
    const rect = board.root.getBoundingClientRect();
    const { rowPx, gapPx } = board.metrics();
    const colW = columnWidth(rect.width, board.doc.columns, gapPx);
    return {
      x: Math.round((ev.clientX - grab.x - rect.left) / (colW + gapPx)),
      y: Math.round((ev.clientY - grab.y - rect.top + board.root.scrollTop) / (rowPx + gapPx)),
    };
  }

  _startDrag(ev, entry, what) {
    if (this.mode !== "edit" || this.narrow || ev.button !== 0) return;
    if (ev.target.closest(".bd-tool, .bd-rename")) return;
    ev.preventDefault();
    const id = entry.block.id;
    const original = this.doc.blocks.map((b) => ({ ...b }));
    const start = original.find((b) => b.id === id);
    const { rowPx, gapPx } = this.metrics();
    const colW = columnWidth(this.root.clientWidth, this.doc.columns, gapPx);
    const x0 = ev.clientX, y0 = ev.clientY;
    const corner = entry.el.getBoundingClientRect();
    const grab = { x: x0 - corner.left, y: y0 - corner.top };
    const target = ev.currentTarget;
    target.setPointerCapture(ev.pointerId);
    entry.el.classList.add("is-dragging");
    const boardAt = what === "move" && this.drag ? this._boardFinder(entry) : null;
    let over = null; // another board the card is held over, when it may go there

    const hover = (board) => {
      if (over) over.container.classList.remove("bd-drop");
      over = board;
      if (over) over.container.classList.add("bd-drop");
    };
    const move = (e2) => {
      if (boardAt) {
        const other = boardAt(e2.clientX, e2.clientY);
        hover(other && other !== this && this.drag.allows(id, other) ? other : null);
        if (over) { this.doc.blocks = original; this.applyLayout(); return; }
      }
      const d = cellDelta(e2.clientX - x0, e2.clientY - y0, colW, rowPx, gapPx);
      this.doc.blocks = what === "move"
        ? moveTo(original, id, start.x + d.dCols, start.y + d.dRows, this.doc.columns)
        : resizeTo(original, id, start.w + d.dCols, start.h + d.dRows, this.doc.columns);
      this.applyLayout();
    };
    const finish = (commit, e2) => {
      target.removeEventListener("pointermove", move);
      target.removeEventListener("pointerup", up);
      target.removeEventListener("pointercancel", cancel);
      document.removeEventListener("keydown", esc, true);
      entry.el.classList.remove("is-dragging");
      const board = over;
      hover(null);
      if (commit && board) { this.drag.drop(id, board, this._cellIn(board, e2, grab)); return; }
      if (!commit) { this.doc.blocks = original; this.applyLayout(); return; }
      const moved = JSON.stringify(original) !== JSON.stringify(this.doc.blocks);
      if (moved) this.onChange("layout");
    };
    const up = (e2) => finish(true, e2);
    const cancel = () => finish(false);
    const esc = (e3) => { if (e3.key === "Escape") { e3.stopPropagation(); finish(false); } };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", up);
    target.addEventListener("pointercancel", cancel);
    document.addEventListener("keydown", esc, true);
  }

  _onKey(ev, entry) {
    if (this.mode !== "edit" || ev.target !== entry.head) return;
    const next = keyNudge(this.doc.blocks, entry.block.id, ev.key, ev.shiftKey, this.doc.columns);
    if (next === this.doc.blocks) return;
    ev.preventDefault();
    this.doc.blocks = next;
    this.applyLayout();
    this.onChange("layout");
  }
}

/** A stream that never has data, for a display whose module names no
    stream (a status block, or a descriptor from an older backend). */
function emptyState() {
  return {
    rows: [], last: {}, keys: new Set(), t0: null, runEnd: null, latestFrame: null,
    conn: "connecting", dropped: 0, bad: 0,
  };
}

export { resolve as settleLayout };
