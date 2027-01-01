/* ---------------------------------------------------------------------------
   graph/canvas.js -- the editing surface: pan and zoom, nodes (one NodeView
   each), wires (EdgeLayer), selection, drag a node, drag a wire.

   Every document event patches only what it names:
     node:add/remove   one view
     node:move         one element's position + the wires that end at it
     node:params/title/ui, shape change    one view (+ its wires)
     edge:*            the views at both ends (their sockets show "wired") + that wire
   so a 200-node graph pans and drags without rebuilding anything.

   Wiring: drag from an output (or an event output) to a socket; drag from an
   input to pick its wire up; drop on empty canvas asks `hooks.onDropEmpty`
   (the quick-add list of nodes with a compatible port). While a wire is
   dragged, a folded group under the pointer opens after a short hover and
   closes again when the drag ends; compatible sockets are lit, the others dimmed.
   --------------------------------------------------------------------------- */

import { endpointHost } from "./doc.js";
import { EdgeLayer } from "./edge_layer.js";
import { wheelOwner } from "./wheel.js";
import { clampZoom, eventPath, toCanvas, wirePath, zoomAround } from "./geometry.js";
import { NodeView } from "./node_view.js";
import { groupByNode } from "./issues.js";
import { h, svg } from "../lib/dom.js";
import { Delayed } from "../lib/delayed.js";

const SPRING_MS = 400;
// Screen pixels, so a socket is as easy to hit on a zoomed-out node as on a large one.
const SNAP_PX = 48;  // a released wire takes the nearest compatible socket this near
const GRAB_PX = 14;  // a press this near a socket starts a wire
const CLICK_PX = 4;  // a pointer that moved less than this was a click, not a drag
const MIN_WIDTH = 200;
const MAX_WIDTH = 1200;
const MIN_HEIGHT = 120;
const TYPING = /^(INPUT|TEXTAREA|SELECT)$/;

export class Canvas {
  /**
   * @param {{root: HTMLElement, doc, shapes, options: Function, note: Function,
   *          hooks?: {onSelect?, onDropEmpty?, onQuickAdd?, onNodeStatus?}}} deps
   *        `onNodeStatus(uid)` runs after a card's run badge changed (the Inspector reads it).
   */
  constructor({ root, doc, shapes, options, note, hooks = {}, previews = null }) {
    this.root = root;
    this.root.tabIndex = -1;
    this.doc = doc;
    this.shapes = shapes;
    this.options = options;
    this.note = note;
    this.hooks = hooks;
    this.previews = previews;
    this.views = new Map();
    this.selection = new Set();
    this.pan = { x: 0, y: 0 };
    this.zoom = 1;
    this.clipboard = null;
    this._pending = new Set();
    this._drag = null;
    this._edge = null;

    this.svg = svg("svg", { class: "g2-edges" });
    this.layer = h("div", "g2-nodes");
    this.inner = h("div", "g2-inner", this.svg, this.layer);
    this.root.replaceChildren(this.inner);
    this.root.tabIndex = 0;

    this.edges = new EdgeLayer(this.svg, {
      doc, views: this.views, innerRect: () => this.inner.getBoundingClientRect(), zoom: () => this.zoom,
      onPick: (edge, kind, event) => this._pickEdge(edge, kind, event),
    });
    this.observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver((entries) => {
      for (const entry of entries) this._schedule(entry.target.dataset.uid);
    });
    this._bindDocument();
    this._bindPointer();
    this._bindKeys();
    this._apply();
    this.rebuild();
  }

  /* ----- views follow the document ----- */

  _bindDocument() {
    const { doc, shapes } = this;
    doc.on("reset", () => this.rebuild());
    doc.on("node:add", (e) => { this._addView(doc.nodes.get(e.uid)); shapes.resolveNow(doc.nodes.get(e.uid)); });
    doc.on("node:remove", (e) => { this._dropView(e.uid); this.edges.update(); });
    doc.on("node:move", (e) => { this.views.get(e.uid)?.place(); this._schedule(e.uid); });
    doc.on("node:resize", (e) => { this.views.get(e.uid)?.place(); this._schedule(e.uid); });
    doc.on("node:title", (e) => this.views.get(e.uid)?.render());
    doc.on("node:ui", (e) => this._refresh(e.uid));
    doc.on("node:addons", (e) => this._refresh(e.uid));
    doc.on("node:params", (e) => {
      const node = doc.nodes.get(e.uid);
      if (node && shapes.dependsOn(node.class_name, e.name)) shapes.schedule(node);
      this.views.get(e.uid)?.paramChanged(e.name, e.origin);
      this._schedule(e.uid);
    });
    for (const type of ["edge:add", "edge:remove"]) {
      doc.on(type, (e) => {
        const ends = new Set([endpointHost(e.edge.from_node), endpointHost(e.edge.to_node)]);
        for (const uid of ends) this.views.get(uid)?.render();
        const target = doc.nodes.get(e.edge.to_node);
        if (target && shapes.dependsOnWire(target.class_name, e.edge.to_port)) shapes.schedule(target);
        this.edges.update(ends);
      });
    }
    doc.on("edge:order", (e) => this._refresh(e.uid));
    for (const type of ["event_edge:add", "event_edge:remove"]) doc.on(type, () => this.edges.update());
    shapes.onShape((e) => this._refresh(e.uid));
  }

  /** Redraw one card whose surroundings changed what it shows. */
  redraw(uid) {
    this._refresh(uid);
  }

  _refresh(uid) {
    this.views.get(uid)?.render();
    this._schedule(uid);
  }

  /** Wires are redrawn once per frame for every node that changed. */
  _schedule(uid) {
    if (!uid) return;
    this._pending.add(uid);
    if (this._frame) return;
    const run = () => {
      this._frame = null;
      const uids = this._pending;
      this._pending = new Set();
      this.edges.update(uids);
    };
    this._frame = typeof requestAnimationFrame === "function" ? requestAnimationFrame(run) : setTimeout(run, 0);
  }

  rebuild() {
    for (const uid of [...this.views.keys()]) this._dropView(uid);
    for (const node of this.doc.nodes.values()) this._addView(node);
    this.edges.update();
    for (const node of this.doc.nodes.values()) this.shapes.resolveNow(node);
  }

  _addView(node) {
    if (!node) return;
    const view = new NodeView({
      doc: this.doc, shapes: this.shapes, node, note: this.note,
      options: (spec, values) => this.options(spec, values, node.uid),
      onTitle: (uid, element) => this._editTitle(uid, element), preview: (n) => this.previews?.elementFor(n) ?? null,
    });
    this.views.set(node.uid, view);
    this.layer.append(view.el);
    this.observer?.observe(view.el);
    this._schedule(node.uid);
  }

  _dropView(uid) {
    const view = this.views.get(uid);
    if (view) {
      this.observer?.unobserve(view.el);
      view.el.remove();
      this.views.delete(uid);
      this.selection.delete(uid);
    }
    // A reloaded document may reuse the uid; its resolved shape belongs to the old node.
    this.shapes.forget(uid);
    this.previews?.forget(uid);
  }

  _editTitle(uid, element) {
    const node = this.doc.nodes.get(uid);
    const input = h("input", "g2-title-edit");
    input.value = node.title || element.textContent;
    element.replaceWith(input);
    input.focus();
    input.select();
    let finished = false;
    const done = (keep) => {
      if (finished) return;
      finished = true;
      if (keep && input.value.trim() !== (node.title || element.textContent)) this.doc.setTitle(uid, input.value.trim());
      else this.views.get(uid)?.render();
    };
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") done(true); if (e.key === "Escape") done(false); });
    input.addEventListener("blur", () => done(true), { once: true });
  }

  /* ----- selection ----- */

  select(uids, { add = false } = {}) {
    if (!add) this.selection.clear();
    for (const uid of uids) this.selection.add(uid);
    for (const [uid, view] of this.views) view.setSelected(this.selection.has(uid));
    this._edge = null;
    this.edges.select(null);
    this.hooks.onSelect?.([...this.selection]);
  }

  _pickEdge(edge, kind, event) {
    event.stopPropagation();
    this.select([]);
    this._edge = { edge, kind };
    this.edges.select(this.edges.keyOf(kind, edge));
    this.root.focus();
  }

  deleteSelection() {
    if (this._edge) {
      const { edge, kind } = this._edge;
      this._edge = null;
      if (kind === "data") this.doc.disconnect(edge);
      else this.doc.disconnectEvent(edge);
      return;
    }
    for (const uid of [...this.selection]) this.doc.removeNode(uid);
    this.select([]);
  }

  /** Shows a run result on a node (`state`: done | error | running | idle, with a short text). */
  setNodeStatus(uid, state, text = "", title = "") {
    const view = this.views.get(uid);
    if (!view) return;
    view.setStatus({ state, text, title });
    this.hooks.onNodeStatus?.(uid);
  }

  clearStatuses() {
    for (const [uid, view] of this.views) {
      view.setStatus({ state: "idle" });
      this.hooks.onNodeStatus?.(uid);
    }
  }

  /** Marks the nodes, fields and wires validation found fault with (`issues`: the server's list). */
  setIssues(issues) {
    const by = groupByNode(issues);
    for (const [uid, view] of this.views) view.setIssues(by.get(uid) || []);
    const bad = [];
    for (const issue of issues) {
      if (issue.edge_index === null || issue.edge_index === undefined) continue;
      const event = issue.plane === "event";
      const edge = (event ? this.doc.eventEdges : this.doc.edges)[issue.edge_index];
      if (edge) bad.push(this.edges.keyOf(event ? "event" : "data", edge));
    }
    this.edges.markBad(bad);
  }

  /** Brings the node an issue names to the middle and opens the tab that holds what is at fault. */
  focusIssue(issue) {
    this.focusNode(issue.node_id);
    this.views.get(issue.node_id)?.reveal(issue);
  }

  /** What the followed run says about one node (null: nothing), drawn on its card. */
  setRunInfo(uid, info) {
    this.views.get(uid)?.setRun(info);
  }

  /** While a run is going, cards it has not reached are dimmed: what is waiting reads differently from what was left out. */
  setRunActive(active) {
    this.root.classList.toggle("run-active", active);
  }

  /** Selects a node and brings it to the middle of the view (an issue chip names it). */
  focusNode(uid) {
    const node = this.doc.nodes.get(uid);
    if (!node) return;
    this.select([uid]);
    const box = this.root.getBoundingClientRect();
    this.pan = { x: box.width / 2 - (node.layout.x + 140) * this.zoom, y: box.height / 3 - node.layout.y * this.zoom };
    this._apply();
    this.edges.update();
  }

  /* ----- coordinates, pan, zoom ----- */

  _apply() {
    this.inner.style.transform = `translate(${this.pan.x}px, ${this.pan.y}px) scale(${this.zoom})`;
    this.inner.style.setProperty("--g2-unzoom", String(1 / this.zoom));
  }

  point(event) {
    return toCanvas(event.clientX, event.clientY, this.root.getBoundingClientRect(), this.pan, this.zoom);
  }

  /** The canvas point at the middle of the view: where a node added from the palette goes. */
  viewCenter() {
    const box = this.root.getBoundingClientRect();
    return toCanvas(box.left + box.width / 2, box.top + box.height / 2, box, this.pan, this.zoom);
  }

  /** Fits the whole graph in the view (the origin when empty), and once more after the next frame, when cards just
   * created have their real size. */
  fit() {
    this._fit();
    requestAnimationFrame(() => this._fit());
  }

  _fit() {
    const nodes = [...this.doc.nodes.values()];
    if (!nodes.length) { this.pan = { x: 40, y: 40 }; this.zoom = 1; this._apply(); return; }
    const xs = nodes.map((n) => n.layout.x), ys = nodes.map((n) => n.layout.y);
    const drawn = (n) => this.views.get(n.uid)?.el;
    const right = Math.max(...nodes.map((n) => n.layout.x + (drawn(n)?.offsetWidth || n.layout.w || 280)));
    const bottom = Math.max(...nodes.map((n) => n.layout.y + (drawn(n)?.offsetHeight || 260)));
    const box = this.root.getBoundingClientRect();
    const zoom = clampZoom(Math.min((box.width - 80) / (right - Math.min(...xs)), (box.height - 80) / (bottom - Math.min(...ys)), 1));
    this.zoom = zoom;
    this.pan = { x: 40 - Math.min(...xs) * zoom, y: 40 - Math.min(...ys) * zoom };
    this._apply();
    this.edges.update();
  }

  /* ----- pointer ----- */

  _bindPointer() {
    this.root.addEventListener("pointerdown", (e) => this._down(e));
    this.root.addEventListener("pointermove", (e) => this._move(e));
    this.root.addEventListener("pointerup", (e) => this._up(e));
    this.root.addEventListener("pointercancel", (e) => this._up(e));
    this.root.addEventListener("click", (e) => this._click(e));
    this.root.addEventListener("dblclick", (e) => {
      // A press on the corner captured the pointer, so the browser reports the canvas as the target; the grip is found by position.
      const grip = e.target.closest(".g2-grip") || document.elementFromPoint(e.clientX, e.clientY)?.closest(".g2-grip");
      if (grip) { this.doc.resizeNode(this._uidOf(grip), undefined, undefined); return; }
      if (e.target === this.root || e.target === this.inner || e.target === this.layer) this.hooks.onQuickAdd?.(this.point(e), e);
    });
    this.root.addEventListener("wheel", (e) => {
      if (wheelOwner(e.target, this.root)) return; // a list or text box that scrolls keeps the wheel
      e.preventDefault();
      const rect = this.root.getBoundingClientRect();
      const cursor = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      const next = clampZoom(this.zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1));
      this.pan = zoomAround(cursor, this.pan, this.zoom, next);
      this.zoom = next;
      this._apply();
      this.edges.update();
    }, { passive: false });
  }

  _uidOf(element) {
    return element.closest(".g2-node")?.dataset.uid;
  }

  _down(e) {
    if (e.button !== 0 && e.button !== 1) return;
    const socket = e.target.closest(".g2-socket");
    if (socket && e.button === 0) { this._startWire(socket, e); return; }
    const grip = e.target.closest(".g2-grip");
    if (grip && e.button === 0) { this._startResize(grip, e); return; }
    if (e.target.closest("input, textarea, select, button, label, [data-action]")) return;
    const near = e.button === 0 && this._nearSocket(e.clientX, e.clientY, ".g2-socket", GRAB_PX);
    if (near) { this._startWire(near, e); return; }
    this.root.focus({ preventScroll: true });
    const uid = this._uidOf(e.target);
    if (uid) {
      if (e.shiftKey) this.select(this.selection.has(uid) ? [...this.selection].filter((u) => u !== uid) : [...this.selection, uid]);
      else if (!this.selection.has(uid)) this.select([uid]);
      if (!e.target.closest(".g2-head") || !this.selection.has(uid)) return;
      this._drag = { kind: "node", start: this.point(e), origin: new Map([...this.selection].map((u) => [u, { ...this.doc.nodes.get(u).layout }])) };
    } else if (e.shiftKey && e.button === 0) {
      this._drag = { kind: "band", from: this.point(e), client: { x: e.clientX, y: e.clientY } };
      this._band = this._band || h("div", "g2-band");
      this.root.append(this._band);
    } else {
      this.select([]);
      this._drag = { kind: "pan", start: { x: e.clientX, y: e.clientY }, pan: { ...this.pan } };
    }
    this.root.setPointerCapture?.(e.pointerId);
    e.preventDefault();
  }

  _move(e) {
    const drag = this._drag;
    if (!drag) return;
    if (drag.kind === "pan") {
      this.pan = { x: drag.pan.x + e.clientX - drag.start.x, y: drag.pan.y + e.clientY - drag.start.y };
      this._apply();
    } else if (drag.kind === "node") {
      const p = this.point(e);
      for (const [uid, from] of drag.origin) this.doc.moveNode(uid, Math.round(from.x + p.x - drag.start.x), Math.round(from.y + p.y - drag.start.y));
    } else if (drag.kind === "resize") {
      const p = this.point(e);
      const w = Math.round(Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, drag.w + p.x - drag.start.x)));
      const h = drag.stretch ? Math.round(Math.max(MIN_HEIGHT, drag.h + p.y - drag.start.y)) : undefined;
      this.doc.resizeNode(drag.uid, w, h);
    } else if (drag.kind === "wire") {
      this._moveWire(e);
    } else if (drag.kind === "band") {
      const box = this.root.getBoundingClientRect();
      const x = Math.min(drag.client.x, e.clientX) - box.left, y = Math.min(drag.client.y, e.clientY) - box.top;
      Object.assign(this._band.style, { left: `${x}px`, top: `${y}px`, width: `${Math.abs(e.clientX - drag.client.x)}px`, height: `${Math.abs(e.clientY - drag.client.y)}px` });
      drag.now = this.point(e);
    }
  }

  _up(e) {
    const drag = this._drag;
    this._drag = null;
    if (!drag) return;
    this.root.releasePointerCapture?.(e.pointerId);
    if (drag.kind === "wire") this._endWire(e, drag);
    if (drag.kind === "band") {
      this._band.remove();
      const a = drag.from, b = drag.now || a;
      const [x0, x1] = [Math.min(a.x, b.x), Math.max(a.x, b.x)], [y0, y1] = [Math.min(a.y, b.y), Math.max(a.y, b.y)];
      const inside = [...this.doc.nodes.values()].filter((n) => n.layout.x < x1 && n.layout.x + (n.layout.w || 280) > x0 && n.layout.y < y1 && n.layout.y + 60 > y0).map((n) => n.uid);
      this.select([...this.selection, ...inside]);
    }
  }

  /** Drag the corner of a card: its width follows the pointer, and so does its height when something on the card can stretch. */
  _startResize(grip, e) {
    const uid = this._uidOf(grip);
    const view = this.views.get(uid);
    if (!view || this.doc.readOnly) return;
    this.select([uid]);
    this._drag = {
      kind: "resize", uid, start: this.point(e), w: view.el.offsetWidth, h: view.el.offsetHeight, stretch: view.stretchable(),
    };
    this.root.setPointerCapture?.(e.pointerId);
    e.preventDefault();
  }

  _click(e) {
    const action = e.target.closest("[data-action]");
    const uid = this._uidOf(e.target);
    if (!action || !uid) return;
    const node = this.doc.nodes.get(uid);
    if (action.dataset.action === "fold") this.doc.setLayout(uid, { collapsed: !node.layout.collapsed });
    else if (action.dataset.action === "advanced") this.doc.setLayout(uid, { advanced: !node.layout.advanced });
    else if (action.dataset.action === "check") this.shapes.resolveNow(node);
  }

  /* ----- wiring ----- */

  _startWire(socket, e) {
    const uid = this._uidOf(socket);
    const side = socket.dataset.side;
    const port = socket.dataset.port;
    const events = side.startsWith("event");
    let from = { uid, side, port };
    let reverse = side === "in" || side === "event-in";
    let picked = null;
    if (reverse) {
      const wires = events ? this.doc.eventEdges.filter((w) => w.to_node === uid && w.to_port === port) : this.doc.edgesInto(uid, port);
      const wire = wires[wires.length - 1];
      if (wire) {
        picked = wire;
        from = { uid: wire.from_node, side: events ? "event-out" : "out", port: wire.from_port };
        reverse = false;
        if (events) this.doc.disconnectEvent(wire); else this.doc.disconnect(wire);
      }
    }
    this._drag = { kind: "wire", from, reverse, picked, events, start: { x: e.clientX, y: e.clientY }, snap: null, spring: [], hover: null, opening: null };
    this.root.classList.add("g2-wiring");
    this._lightSockets();
    this.root.setPointerCapture?.(e.pointerId);
    e.preventDefault();
    this._moveWire(e);
  }

  /** Marks every socket of the other kind as compatible (`ok`) or not (`bad`) for the wire being dragged. */
  _lightSockets() {
    const { from, reverse, events } = this._drag;
    const want = this._wanted(this._drag);
    this._markSnap(this._drag, null);
    for (const el of this.root.querySelectorAll(".g2-socket")) {
      el.classList.remove("ok", "bad");
      if (el.dataset.side !== want) continue;
      const uid = this._uidOf(el);
      const [a, b] = reverse ? [{ uid, port: el.dataset.port }, from] : [from, { uid, port: el.dataset.port }];
      el.classList.add(!events && this.doc.connectProblem(a.uid, a.port, b.uid, b.port) ? "bad" : "ok");
    }
  }

  /** The side of socket the dragged wire can end on. */
  _wanted(drag) {
    return drag.events ? (drag.reverse ? "event-out" : "event-in") : drag.reverse ? "out" : "in";
  }

  /** The socket matching `selector` nearest to a screen position, within `radius`, that no other card covers; or null. */
  _nearSocket(x, y, selector, radius) {
    const near = [];
    for (const el of this.root.querySelectorAll(selector)) {
      const r = el.getBoundingClientRect();
      const at = { x: r.left + r.width / 2, y: r.top + r.height / 2 };
      const distance = Math.hypot(at.x - x, at.y - y);
      if (r.width && distance <= radius) near.push({ el, at, distance });
    }
    near.sort((a, b) => a.distance - b.distance);
    return near.find(({ el, at }) => {
      const card = document.elementFromPoint(at.x, at.y)?.closest?.(".g2-node");
      return !card || card === el.closest(".g2-node");
    })?.el ?? null;
  }

  /** Where the wire would end if released here: the socket under the pointer (an incompatible one too, so releasing says why),
   *  else the nearest compatible one. Null for a pointer that has not left where it was pressed. */
  _wireTarget(e, drag) {
    if (Math.hypot(e.clientX - drag.start.x, e.clientY - drag.start.y) <= CLICK_PX) return null;
    const under = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".g2-socket");
    if (under?.dataset.side === this._wanted(drag)) return under;
    return this._nearSocket(e.clientX, e.clientY, ".g2-socket.ok", SNAP_PX);
  }

  _markSnap(drag, socket) {
    drag.snap?.classList.remove("snap");
    drag.snap = socket?.classList.contains("ok") ? socket : null;
    drag.snap?.classList.add("snap");
  }

  _moveWire(e) {
    const drag = this._drag;
    this._markSnap(drag, this._wireTarget(e, drag));
    const here = drag.snap ? this.edges.center(drag.snap) : this.point(e);
    const socket = this.views.get(drag.from.uid)?.socket(drag.from.side, drag.from.port);
    if (socket) {
      const anchor = this.edges.center(socket);
      const [a, b] = drag.reverse ? [here, anchor] : [anchor, here];
      this.edges.drag((drag.events ? eventPath : wirePath)(a.x, a.y, b.x, b.y), drag.events ? "event" : "data");
    }
    const tab = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".g2-tab");
    const key = tab ? `${this._uidOf(tab)}|${tab.dataset.id}` : null;
    if (key === drag.hover) return;
    drag.opening?.cancel();
    drag.hover = key;
    if (!tab || tab.classList.contains("active")) return;
    const uid = this._uidOf(tab), id = tab.dataset.id;
    drag.opening = new Delayed(() => {
      const node = this.doc.nodes.get(uid);
      if (!node) return;
      drag.spring.push({ uid, was: node.layout.tab });
      this.doc.setLayout(uid, { tab: id });
      this._lightSockets();
    }, SPRING_MS);
    drag.opening.restart();
  }

  _endWire(e, drag) {
    drag.opening?.cancel();
    const target = this._wireTarget(e, drag);
    this._markSnap(drag, null);
    this.root.classList.remove("g2-wiring");
    this.edges.endDrag();
    const clicked = Math.hypot(e.clientX - drag.start.x, e.clientY - drag.start.y) <= CLICK_PX;
    if (clicked) {
      // A click on a wired input only picked its wire up: it goes back.
      const w = drag.picked;
      if (w) this._connect(drag.events, { uid: w.from_node, port: w.from_port }, { uid: w.to_node, port: w.to_port });
    } else if (target) {
      const there = { uid: this._uidOf(target), port: target.dataset.port };
      this._connect(drag.events, ...(drag.reverse ? [there, drag.from] : [drag.from, there]));
    } else if (!drag.picked && !document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".g2-node")) {
      this.hooks.onDropEmpty?.({ from: drag.from, reverse: drag.reverse, events: drag.events, point: this.point(e), client: { x: e.clientX, y: e.clientY } });
    }
    for (const { uid, was } of drag.spring.reverse()) this.doc.setLayout(uid, { tab: was });
    for (const el of this.root.querySelectorAll(".g2-socket.ok, .g2-socket.bad")) el.classList.remove("ok", "bad");
  }

  _connect(events, a, b) {
    const result = events ? this.doc.connectEvent(a.uid, a.port, b.uid, b.port) : this.doc.connect(a.uid, a.port, b.uid, b.port);
    if (!result.ok) this.note?.(result.reason, "warn");
  }

  /* ----- keyboard ----- */

  _bindKeys() {
    this.root.addEventListener("keydown", (e) => {
      if (TYPING.test(e.target.tagName)) return;
      const mod = e.ctrlKey || e.metaKey;
      if (e.key === "Delete" || e.key === "Backspace") { this.deleteSelection(); e.preventDefault(); }
      else if (mod && e.key === "a") { this.select([...this.doc.nodes.keys()]); e.preventDefault(); }
      else if (mod && e.key === "c") this.clipboard = this.doc.copy([...this.selection]);
      else if (mod && e.key === "v" && this.clipboard) this.select(this.doc.paste(this.clipboard));
      else if (e.key === "Escape") this.select([]);
    });
  }
}
