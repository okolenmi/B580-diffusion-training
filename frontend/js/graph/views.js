/* ---------------------------------------------------------------------------
   graph/views.js -- views: boards of blocks that live inside the graph document (`views`, graph-json.md).

   A view is `{id, title, mode: "page" | "monitor", columns, blocks}`. A monitor view holds live displays; a page view
   also holds fields, so it is the interface a person uses without meeting the canvas. Blocks point at nodes by uid.

   One truth: a field block edits the graph's own node parameter or setting through the document (the canvas and the
   page show the same value at once), and Run is the editor's Run. The board itself is the one the apps page uses
   (board/board.js); this file only binds it to the open document: a stand-in "draft graph" whose parameter objects
   write through `GraphDoc`, and a resolve call (`POST /boards/resolve`) that says which blocks still have a target.
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { Board, settleLayout } from "../board/board.js";
import { BlockTray, trayItem } from "../board/block_tray.js";
import { planMonitor } from "../board/model.js";
import { errText } from "../lib/errors.js";
import { h } from "../lib/dom.js";
import { confirmDialog, promptDialog } from "../lib/dialog.js";
import { Choice } from "../lib/choice.js";
import { Delayed } from "../lib/delayed.js";


export class Views {
  /**
   * @param root where the panel goes  @param doc the open GraphDoc  @param live shared LiveStreams
   * @param hooks {onRun, onStop, onNote, execution}
   */
  constructor(root, doc, live, hooks) {
    this.doc = doc;
    this.hooks = hooks;
    this.currentId = null;
    this.mode = "use";
    this.modules = null;
    this.statuses = {};
    this._seed = null;
    this._seq = 0;
    this.resolveSoon = new Delayed(() => this.resolve(), 300);
    this._own = false;
    this._active = false;

    this.pick = h("select", { class: "vw-pick", "aria-label": "View", onchange: () => this.open(this.pick.value) });
    this.modes = new Choice([{ id: "use", label: "Use" }, { id: "edit", label: "Edit" }],
      { className: "seg seg-accent", itemClass: "seg-btn", label: "Mode", chosen: "use", onPick: (mode) => this.setMode(mode) });
    this.runBtn = h("button", { class: "btn btn-start btn-small", type: "button", text: "▶ Run", onclick: () => hooks.onRun() });
    this.stopBtn = h("button", { class: "btn btn-danger btn-small", type: "button", text: "■ Stop", onclick: () => hooks.onStop() });
    this.state = h("span", { class: "bd-state" });
    this.renameBtn = h("button", { class: "btn btn-secondary btn-small", type: "button", text: "Rename", onclick: () => this.rename() });
    this.deleteBtn = h("button", { class: "btn btn-kill btn-small", type: "button", text: "Delete", onclick: () => this.remove() });
    this.bar = h("div", { class: "vw-bar" },
      this.pick,
      this.modes.el,
      this.runBtn, this.stopBtn, this.state,
      h("span", { class: "vw-actions" },
        h("button", { class: "btn btn-secondary btn-small", type: "button", text: "New monitor", title: "A view laid out from the displays of this graph's nodes", onclick: () => this.create("monitor") }),
        h("button", { class: "btn btn-secondary btn-small", type: "button", text: "New page", title: "An empty page to build yourself", onclick: () => this.create("page") }),
        this.renameBtn, this.deleteBtn));
    this.issues = h("div", { class: "error-box", role: "alert", hidden: true });
    this.tray = new BlockTray({ title: "Add blocks", columnsLabel: "Columns", onAdd: (ref) => this.board.addRef(ref), onColumns: (n) => this.setColumns(n) });
    this.boardEl = h("div", { class: "bd-main" });
    this.empty = h("div", { class: "console-line info", text: "No views yet. A monitor view watches the live displays of your nodes; a page view also edits their values." });
    this.work = h("div", { class: "bd-work" }, this.boardEl, this.tray.el);
    root.append(this.empty, this.bar, this.issues, this.work);

    this.board = new Board(this.boardEl, {
      live, ctx: { execution: () => hooks.execution() },
      onChange: (reason) => this.changed(reason), onNote: (msg, kind) => hooks.onNote(msg, kind || "info"),
    });
    for (const type of ["reset", "node:add", "node:remove", "edge:add", "edge:remove", "settings"]) doc.on(type, () => this.resolveLater(400));
    doc.on("node:params", (e) => { if (e.origin === "view") return; this.board.refreshFields(); this.resolveLater(500); });
    doc.on("views", () => { if (!this._own) this.syncList(); });
    doc.on("reset", () => this.syncList());
    this.syncList();
  }

  views() { return this.doc.views; }
  current() { return this.views().find((v) => v.id === this.currentId) || null; }

  /* ---- the list ---- */

  syncList() {
    const views = this.views();
    if (!views.some((v) => v.id === this.currentId)) this.currentId = views[0]?.id ?? null;
    this.pick.replaceChildren(...views.map((v) => h("option", { value: v.id, text: `${v.title} (${v.mode})`, selected: v.id === this.currentId })));
    this.show();
  }

  open(id) {
    this.currentId = id;
    this.show();
  }

  create(mode) {
    const views = [...this.views()];
    let n = views.length + 1;
    while (views.some((v) => v.id === `v${n}`)) n++;
    const view = { id: `v${n}`, title: mode === "page" ? "Page" : "Monitor", mode, columns: 12, blocks: [] };
    this._own = true;
    this.doc.setViews([...views, view]);
    this._own = false;
    this._seed = mode === "monitor" ? view.id : null;
    this.currentId = view.id;
    this.mode = "edit";
    this.syncList();
  }

  async rename() {
    const view = this.current();
    const title = view && (await promptDialog({ title: "Name of this view", value: view.title }));
    if (!title?.trim()) return;
    this.write((views) => { views.find((v) => v.id === view.id).title = title.trim(); });
    this.syncList();
  }

  async remove() {
    const view = this.current();
    if (!view || !(await confirmDialog({ title: `Delete the view "${view.title}"?` }))) return;
    this.write((views) => views.splice(views.findIndex((v) => v.id === view.id), 1));
    this.currentId = null;
    this.syncList();
  }

  /** Change the views through a copy, so the document sees one `views` event. */
  write(edit) {
    const views = JSON.parse(JSON.stringify(this.views()));
    edit(views);
    this._own = true;
    this.doc.setViews(views);
    this._own = false;
  }

  /* ---- showing one ---- */

  show() {
    const view = this.current();
    this.empty.hidden = !!view;
    this.bar.classList.toggle("is-bare", !view);
    this.work.hidden = !view;
    for (const b of [this.pick, this.modes.el, this.renameBtn, this.deleteBtn, this.runBtn, this.stopBtn]) b.hidden = !view;
    if (!view) { this.board.setDoc({ kind: "monitor", columns: 12, blocks: [], graph: { nodes: [] } }); return; }
    this.runBtn.hidden = view.mode !== "page";
    this.stopBtn.hidden = view.mode !== "page" || !this._active;
    this.tray.showColumns(view.columns);
    this.board.setDoc(this.standIn(view.id));
    this.board.setMode(this.mode);
    this.board.setModules(this.modules);
    this.board.setStatuses(this.statuses);
    this.setMode(this.mode);
    this.resolveLater(0);
  }

  setMode(mode) {
    this.mode = mode;
    this.modes.select(mode);
    this.tray.el.hidden = mode !== "edit";
    this.board.setMode(mode);
    this.renderTray();
  }

  /** What the board edits: this view's own blocks, and a draft graph whose values write through to the document. */
  standIn(id) {
    const doc = this.doc;
    const view = () => this.views().find((v) => v.id === id);
    const params = (node) => new Proxy(node.params, {
      set: (_t, name, value) => { doc.setParam(node.uid, String(name), value, "view"); return true; },
      deleteProperty: (_t, name) => { doc.setParam(node.uid, String(name), undefined, "view"); return true; },
    });
    const memory = new Proxy({}, {
      get: (_t, key) => doc.settings[`memory.${String(key)}`],
      set: (_t, key, value) => { doc.setSetting(`memory.${String(key)}`, value); return true; },
      deleteProperty: (_t, key) => { doc.setSetting(`memory.${String(key)}`, null); return true; },
    });
    return {
      get kind() { return view().mode === "page" ? "template" : "monitor"; },
      get columns() { return view().columns; },
      set columns(n) { view().columns = n; },
      get blocks() { return view().blocks; },
      set blocks(list) { view().blocks = list; },
      source_graph: null,
      graph: { get nodes() { return [...doc.nodes.values()].map((n) => ({ id: n.uid, params: params(n) })); }, memory },
    };
  }

  changed(reason) {
    if (reason === "blocks" || reason === "layout") {
      this._own = true;
      this.doc.setViews(this.views());
      this._own = false;
    }
    if (reason === "blocks") this.resolveLater(0);
    if (reason === "value") this.resolveLater(600);
  }

  setColumns(n) {
    const view = this.current();
    if (!view || n === view.columns) return;
    view.columns = n;
    view.blocks = settleLayout(view.blocks, n);
    this.board.applyLayout();
    this.changed("layout");
  }

  /* ---- what the blocks bind to ---- */

  resolveLater(delay) {
    this.resolveSoon.restart(delay);
  }

  async resolve() {
    const view = this.current();
    if (!view) return;
    const seq = ++this._seq;
    try {
      const res = await api("/boards/resolve", {
        method: "POST",
        body: { doc: { mode: view.mode, columns: view.columns, blocks: view.blocks }, graph: this.doc.runPayload() },
      });
      if (seq !== this._seq) return;
      this.modules = res.modules;
      this.statuses = Object.fromEntries((res.blocks || []).map((b) => [b.id, { status: b.status, detail: b.detail }]));
      this.board.setModules(this.modules);
      this.board.setStatuses(this.statuses);
      this.seedIfNew();
      this.renderTray();
      this.issues.hidden = true;
    } catch (err) {
      this.issues.textContent = `Could not check the view: ${errText(err)}`;
      this.issues.hidden = false;
    }
  }

  /** A new monitor view starts with the displays that are on by default, grouped under headings, so it is useful at once. */
  seedIfNew() {
    if (this._seed !== this.currentId || !this.modules) return;
    this._seed = null;
    this.board.replaceCards(planMonitor(this.modules, { columns: this.board.doc.columns, grid: this.board.doc.grid || 1 }));
  }

  /** Lay the current monitor view out again from the plan: its cards are replaced, so this asks first when there are some. */
  async resetLayout() {
    const view = this.current();
    if (!view || !this.modules || !this.board) return;
    if (view.blocks.length && !(await confirmDialog({ title: "Replace this view's cards with the standard layout?", ok: "Replace" }))) return;
    this.board.replaceCards(planMonitor(this.modules, { columns: this.board.doc.columns, grid: this.board.doc.grid || 1 }));
  }

  renderTray() {
    const view = this.current();
    if (!view || this.mode !== "edit" || !this.modules) return;
    const first = [trayItem("Note", "+", { title: "Free text on the page, for whoever uses it", onclick: () => this.board.addNote() })];
    if (view.mode === "monitor") first.push(trayItem("Standard layout", "reset", { title: "Rebuild this view: the displays that are on by default, grouped", onclick: () => this.resetLayout() }));
    this.tray.show(this.modules, view.blocks, { displaysOnly: view.mode === "monitor", first });
  }

  /** The editor's run state, so a page's Stop shows only while something runs. */
  running(active) {
    this._active = active;
    const view = this.current();
    this.stopBtn.hidden = !view || view.mode !== "page" || !active;
    this.board.refreshDisplays();
  }

  shown() {
    this.board.refreshDisplays();
  }
}
