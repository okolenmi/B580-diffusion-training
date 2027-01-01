/* datasets/mosaic.js -- the image mosaic: every picture keeps its own proportions (a LoRA set mixes portrait and
   landscape, and a square crop would hide exactly what bucketing does with them). The whole set is laid out at once
   from the shapes the state knows, and the pictures load in reading order, so what is loaded is always the top of the
   finished layout. Owns click/keyboard selection, loading more on scroll, and dragging the selection onto a set tab. */

import { h } from "../lib/dom.js";
import { datasets } from "./client.js";
import { icon } from "../lib/icons.js";
import { rowsLayout } from "./layout.js";
import { pack } from "./packing.js";
import { ThumbQueue } from "./thumb_queue.js";
import { Delayed } from "../lib/delayed.js";

const THUMB = 384;
const GAP = 6;
const AHEAD = 800; // how far below the visible part pictures are already loaded
export const DRAG_TYPE = "application/x-dataset-images";

export class Mosaic {
  /** @param {import("./library_state.js").LibraryState} state
   *  @param {{lightbox: import("./dialogs.js").Lightbox, onRemove: () => void, onImport: () => void}} hooks */
  constructor(root, state, hooks) {
    this.state = state;
    this.hooks = hooks;
    this.tiles = new Map();
    this.boxes = new Map();
    this.shown = [];
    this.size = 180;
    this.mode = "balanced";
    this.plan = null; // the layout of the whole set, kept while only its width, size and shapes are the same
    this.queue = new ThumbQueue();
    this.grid = h("div", { class: "mosaic", role: "listbox", "aria-multiselectable": "true" });
    this.sentinel = h("div", { class: "mosaic-end" });
    this.empty = h("div", { class: "mosaic-empty", hidden: true });
    this.scroller = h("div", { class: "mosaic-scroll", tabindex: "0", "aria-label": "Images" }, this.grid, this.sentinel, this.empty);
    root.append(this.scroller);
    this.watcher = this.makeWatcher();

    this.grid.addEventListener("click", (e) => this.click(e));
    this.grid.addEventListener("dblclick", (e) => { const id = this.idAt(e); if (id) this.openViewer(id); });
    this.grid.addEventListener("dragstart", (e) => this.dragStart(e));
    this.scroller.addEventListener("keydown", (e) => this.key(e));
    new IntersectionObserver((entries) => { if (entries.some((x) => x.isIntersecting)) state.loadMore(true); }, { root: this.scroller, rootMargin: `${AHEAD}px` }).observe(this.sentinel);

    const settled = new Delayed(() => this.layout(), 120);
    new ResizeObserver(() => settled.restart()).observe(this.grid);
    state.addEventListener("shapes", () => this.layout());
    state.addEventListener("items", () => this.render());
    state.addEventListener("selection", () => this.paintSelection());
    state.addEventListener("channel", () => this.items().forEach((item) => this.paint(item)));
    state.addEventListener("item", (e) => { const item = state.find(e.detail.id); if (item) this.paint(item); });
  }

  setSize(px) {
    this.size = px;
    this.layout();
  }

  setMode(mode) {
    this.mode = mode;
    this.layout();
  }

  /** Put every tile in its place; runs on new images, a tile-size or mode change, and (debounced) a resize. */
  layout() {
    const width = this.grid.clientWidth;
    const { state } = this;
    if (!width || !state.ids.length) return;
    const plan = this.planFor(width);
    if (state.arrange(plan.sequence)) return; // the state tells "items" when it has taken the new order, and that comes back here
    let bottom = 0;
    this.boxes.clear();
    for (const item of state.items) {
      const tile = this.tiles.get(item.id);
      const box = plan.boxes.get(item.id);
      if (!tile || !box) continue;
      this.boxes.set(item.id, box);
      bottom = Math.max(bottom, box.y + box.h);
      Object.assign(tile.style, { left: `${Math.round(box.x)}px`, top: `${Math.round(box.y)}px`, width: `${Math.round(box.w)}px`, height: `${Math.round(box.h)}px` });
    }
    this.grid.style.height = `${Math.ceil(bottom)}px`;
    this.topUp();
  }

  /** The layout of every picture of the view: {sequence: ids in reading order, boxes: id -> box}. Kept until the width, the tile size,
   *  the mode or the shapes change; the pictures are placed in the order of the whole set, not of what has loaded so far. */
  planFor(width) {
    const { state } = this;
    const stale = !this.plan || this.plan.ids !== state.ids || this.plan.key !== `${this.mode}|${width}|${this.size}`;
    if (stale) {
      const { boxes, order } = this.mode === "rows" ? rowsLayout(state.ratios, width, this.size, GAP) : pack(state.ratios, width, this.size, GAP);
      const rows = this.mode === "rows";
      this.plan = {
        ids: state.ids, key: `${this.mode}|${width}|${this.size}`,
        sequence: rows ? state.ids : order.map((n) => state.ids[n]),
        boxes: new Map(state.ids.map((id, n) => [id, boxes[n]])),
      };
    }
    return this.plan;
  }

  /** The observer on the sentinel only speaks when it *enters* the loading zone, so a page that does not fill a tall window
   *  (or a layout that got shorter) would stop loading; every layout checks the zone itself. */
  topUp() {
    const s = this.scroller;
    if (s.scrollHeight - s.scrollTop - s.clientHeight < AHEAD) this.state.loadMore();
  }

  items() { return this.state.items; }

  /* ---- drawing ---- */

  render() {
    const items = this.items();
    const ids = items.map((i) => i.id);
    const continues = this.shown.length > 0 && this.shown.length <= ids.length && this.shown.every((id, n) => id === ids[n]);
    if (!continues) {
      this.watcher.disconnect();
      this.queue = new ThumbQueue();
      this.grid.replaceChildren();
      this.tiles.clear();
    }
    for (const item of items.slice(continues ? this.shown.length : 0)) {
      const tile = this.makeTile(item);
      this.tiles.set(item.id, tile);
      this.grid.append(tile);
      this.watcher.observe(tile);
    }
    this.shown = ids;
    this.layout();
    items.forEach((item) => this.paint(item));
    this.paintSelection();
    this.drawEmpty();
  }

  makeTile(item) {
    const dots = h("span", { class: "tile-dots" });  // one per caption channel, drawn by `paint`
    const tile = h("div", { class: "tile", role: "option", "data-id": item.id, draggable: true },
      h("img", { alt: "", decoding: "async", draggable: false }),
      h("button", { class: "tile-check", tabindex: "-1", title: "Select", "aria-label": "Select" }, icon("check", 14)),
      dots, h("span", { class: "tile-range", hidden: true }, h("i")), h("div", { class: "tile-cap" }));
    return tile;
  }

  /* Thumbnails are fetched by this class, not by `loading="lazy"`: only tiles near the visible part are wanted, a few at a
     time, nearest first, so scrolling a long way never leaves hundreds of requests queued for pictures already scrolled
     past, and a request that fails is retried instead of leaving an empty card. */
  makeWatcher() {
    return new IntersectionObserver((entries) => {
      for (const entry of entries) {
        const id = entry.target.dataset.id;
        if (entry.isIntersecting) this.queue.want(id); else this.queue.unwant(id);
      }
      this.pump();
    }, { root: this.scroller, rootMargin: `${AHEAD}px 0px` });
  }

  pump() {
    const centre = this.scroller.scrollTop + this.scroller.clientHeight / 2;
    const at = (id) => { const t = this.tiles.get(id); return t ? t.offsetTop + t.offsetHeight / 2 : Infinity; };
    for (let id = this.queue.next(at, centre); id !== null; id = this.queue.next(at, centre)) this.fetch(id);
  }

  fetch(id) {
    const tile = this.tiles.get(id);
    if (!tile) { this.queue.forget(id); return; }
    const img = tile.querySelector("img");
    img.onload = () => { this.queue.loaded(id); tile.classList.remove("broken"); this.pump(); };
    img.onerror = () => {
      const wait = this.queue.failed(id);
      if (wait === null) tile.classList.add("broken");
      else setTimeout(() => { if (this.tiles.get(id) === tile) { this.queue.retry(id); this.pump(); } }, wait);
      this.pump();
    };
    img.src = datasets.imageUrl(this.state.name, id, THUMB);
  }

  paint(item) {
    const tile = this.tiles.get(item.id);
    if (!tile) return;
    const text = item.captions[this.state.channel] || "";
    tile.classList.toggle("bare", !text.trim());
    tile.querySelector(".tile-cap").textContent = text;
    const dots = tile.querySelector(".tile-dots");
    const names = this.state.channels();
    dots.hidden = !names.length;
    dots.replaceChildren(...names.map((c) => h("i", { class: (item.captions[c] || "").trim() ? "on" : "" })));
    const mark = tile.querySelector(".tile-range");
    mark.hidden = !item.range;
    if (item.range) {
      const fill = mark.firstChild;
      fill.style.left = `${item.range[0] * 100}%`;
      fill.style.width = `${(item.range[1] - item.range[0]) * 100}%`;
      mark.title = `Noise range ${Math.round(item.range[0] * 100)}–${Math.round(item.range[1] * 100)}% clean`;
    }
    tile.querySelector(".tile-dots").title = this.state.channels().map((c) => `${c}: ${(item.captions[c] || "").trim() ? "yes" : "none"}`).join(" · ");
  }

  paintSelection() {
    const { selection } = this.state;
    this.grid.classList.toggle("picking", selection.ticked);
    for (const [id, tile] of this.tiles) {
      const on = selection.has(id);
      tile.classList.toggle("on", on);
      tile.classList.toggle("ticked", on && selection.ticked);
      tile.setAttribute("aria-selected", String(on));
    }
  }

  drawEmpty() {
    const { total, loading, summary, view } = this.state;
    this.empty.hidden = total > 0 || loading;
    if (this.empty.hidden) return;
    const none = summary && summary.images === 0;
    this.empty.replaceChildren(icon("image", 40),
      h("h3", { text: none ? "This dataset is empty" : "No image matches" }),
      h("p", { class: "text-dim", text: none
        ? "Point it at a folder of pictures. They are read where they are, and a caption file next to a picture (name.txt, name.tags.txt, name.desc.txt) comes along."
        : "Nothing in this set fits the search and filter." }),
      none ? h("button", { class: "btn btn-start", onclick: this.hooks.onImport }, icon("import"), "Import images")
        : h("button", { class: "btn btn-secondary", text: "Clear search and filter", onclick: () => this.state.setView({ q: "", missing: "", set: view.set }) }));
  }

  /* ---- mouse ---- */

  idAt(e) { return e.target.closest(".tile")?.dataset.id ?? null; }

  click(e) {
    const id = this.idAt(e);
    if (!id) return;
    const onBox = !!e.target.closest(".tile-check");
    const how = e.shiftKey ? "range" : e.ctrlKey || e.metaKey ? "toggle" : onBox ? "tick" : "only";
    this.state.select(id, how);
  }

  openViewer(id) {
    const items = this.state.shown();
    this.hooks.lightbox.open(items, Math.max(0, items.findIndex((i) => i.id === id)));
  }

  dragStart(e) {
    const id = this.idAt(e);
    if (!id) return;
    if (!this.state.selection.has(id)) this.state.select(id, "only");
    const ids = this.state.selection.list();
    e.dataTransfer.setData(DRAG_TYPE, JSON.stringify(ids));
    e.dataTransfer.setData("text/plain", `${ids.length} images`);
    e.dataTransfer.effectAllowed = "copy";
  }

  /* ---- keyboard ---- */

  key(e) {
    const { state } = this;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === "a") { e.preventDefault(); state.selectAll(); return; }
    if (e.key === "Escape") { state.clearSelection(); return; }
    if (e.key === "Delete" && state.selection.size) { e.preventDefault(); this.hooks.onRemove(); return; }
    const order = state.order;
    const current = state.selection.single ?? state.selection.anchor;
    if ((e.key === " " || e.key === "Enter") && current) { e.preventDefault(); this.openViewer(current); return; }
    const target = this.neighbour(e.key, order, current);
    if (target === undefined) return;
    e.preventDefault();
    if (target === null) return;
    state.select(target, e.shiftKey ? "range" : "only");
    this.tiles.get(target)?.scrollIntoView({ block: "nearest" });
    if (order.length - order.indexOf(target) < 12) state.loadMore(true);
  }

  /** The image an arrow key moves to: undefined = not a movement key, null = nowhere to go. Rows are uneven and the
   *  balanced layout has no rows, so a move goes to the nearest tile that way; sideways, with nothing beside it, to
   *  the next in reading order. */
  neighbour(key, order, current) {
    if (!order.length || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(key)) return undefined;
    if (key === "Home") return order[0];
    if (key === "End") return order.at(-1);
    const here = this.boxes.get(current);
    if (!here) return order[0];
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[key];
    const cx = here.x + here.w / 2;
    const cy = here.y + here.h / 2;
    let best = null;
    for (const [id, b] of this.boxes) {
      if (id === current) continue;
      const dx = b.x + b.w / 2 - cx;
      const dy = b.y + b.h / 2 - cy;
      const along = dx * dir[0] + dy * dir[1];
      const across = Math.abs(dx * dir[1]) + Math.abs(dy * dir[0]);
      if (along <= 1 || (dir[0] !== 0 ? across > here.h * 0.5 + b.h * 0.25 : across > here.w + b.w)) continue;
      const score = along + 2 * across;
      if (!best || score < best.score) best = { id, score };
    }
    if (best) return best.id;
    if (dir[0] === 0) return null;
    const at = order.indexOf(current);
    return order[at + dir[0]] ?? null;
  }
}
