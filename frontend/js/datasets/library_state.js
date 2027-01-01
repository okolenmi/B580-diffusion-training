/* datasets/library_state.js -- everything the open dataset's panels share: the view (set, search, filter), the loaded
   images, the selection and the operations on them. Panels read it and listen for events; they never call the API
   for the dataset themselves, so one change reaches every panel.

   A view is known in two steps. First the shape (width / height) of every picture in it, which is small and lets the
   mosaic plan the whole layout and say in what order the pictures should be read ("shapes", `sequence`). Then the pictures
   themselves are loaded in that order, a page at a time, so the loaded part is always the top of a finished layout.

   Events: "summary" (counts changed), "shapes" (a new view: ids and ratios), "items" (the loaded images changed),
   "item" (one image's caption or range changed, detail.id), "selection", "channel". */

import { errText } from "../lib/errors.js";
import { datasets } from "./client.js";
import { Selection } from "./selection.js";

const PAGE = 80;
const FETCH_MAX = 300;

export class LibraryState extends EventTarget {
  constructor(name, note) {
    super();
    this.name = name;
    this.note = note;
    this.selection = new Selection();
    this.view = { set: "all", q: "", missing: "" };
    this.channel = "";   // one of the dataset's channels; "" while it has none
    this.items = [];     // the loaded part of `sequence`, in that order
    this.ids = [];       // every id of the view, in import order, and the shape of each
    this.ratios = [];
    this.sequence = [];  // the same ids in the order the mosaic reads them
    this.cache = new Map();
    this.total = 0;
    this.summary = null;
    this.loading = false;
    this.token = 0;
    this.stalled = false;
  }

  emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }

  /** Ids of the loaded images as they read on screen. */
  get order() { return this.items.map((i) => i.id); }
  shown() { return this.items; }
  find(id) { return this.cache.get(id) ?? null; }
  channels() { return this.summary?.channels ?? []; }
  setNames() { return Object.keys(this.summary?.sets ?? {}).filter((n) => n !== "all"); }

  async start() {
    await this.refreshSummary();
    await this.load();
  }

  async refreshSummary() {
    const me = (await datasets.list()).find((d) => d.name === this.name);
    if (!me) throw new Error(`dataset ${this.name} no longer exists`);
    this.summary = me;
    if (!(this.view.set in me.sets)) this.view = { ...this.view, set: "all" };
    if (this.view.missing && !me.channels.includes(this.view.missing)) this.view = { ...this.view, missing: "" };
    const was = this.channel;
    if (!me.channels.includes(was)) this.channel = me.channels[0] ?? "";
    this.emit("summary");
    if (this.channel !== was) this.emit("channel");
  }

  /** The shapes of the current view, then its first page. A newer call makes an older one that is still in flight irrelevant. */
  async load() {
    const token = ++this.token;
    this.stalled = false;
    this.loading = true;
    try {
      const shapes = await datasets.shapes(this.name, this.view);
      if (token !== this.token) return;
      this.setShapes(shapes);
    } catch (err) {
      this.note(errText(err), "error");
    } finally {
      if (token === this.token) this.loading = false;
    }
    if (token !== this.token) return;
    this.emit("shapes");
    if (!this.total) this.emit("items");
    else await this.loadMore();
  }

  setShapes({ ids, ratios }) {
    this.ids = ids;
    this.ratios = ratios;
    this.sequence = ids;
    this.items = [];
    this.cache.clear();
    this.total = ids.length;
  }

  /** The mosaic's wish for the reading order. What is loaded stays as far as it is a prefix of the new order and is cached;
   *  the rest follows page by page. False when nothing changed. */
  arrange(sequence) {
    if (sequence === this.sequence || sequence.length === this.sequence.length && sequence.every((id, n) => id === this.sequence[n])) return false;
    this.token++;
    this.loading = false;
    this.sequence = sequence;
    const keep = this.items.length;
    this.items = [];
    for (const id of sequence.slice(0, keep)) {
      const item = this.cache.get(id);
      if (!item) break;
      this.items.push(item);
    }
    this.emit("items");
    this.loadMore(true);
    return true;
  }

  /** The next page of `sequence`: what the cache lacks is fetched by id. ``retry`` is for a person's own movement (scrolling, arrow
   *  keys): after a failed or empty page the layout's own top-up must not ask again and again, but moving on is allowed to try once more. */
  async loadMore(retry = false) {
    if (retry) this.stalled = false;
    if (this.loading || this.stalled || this.items.length >= this.sequence.length) return;
    const token = this.token;
    this.loading = true;
    try {
      const got = await this.fetch(this.sequence.slice(this.items.length, this.items.length + PAGE));
      if (token !== this.token) return;
      this.items.push(...got);
      this.stalled = got.length === 0;
    } catch (err) {
      this.stalled = true;
      this.note(errText(err), "error");
    } finally {
      if (token === this.token) this.loading = false;
    }
    this.emit("items");
  }

  /** Images for ids, in that order, from the cache or the server; ones the server no longer knows are left out. */
  async fetch(ids) {
    const missing = ids.filter((id) => !this.cache.has(id));
    for (let at = 0; at < missing.length; at += FETCH_MAX) {
      for (const item of await datasets.lookup(this.name, missing.slice(at, at + FETCH_MAX))) this.cache.set(item.id, item);
    }
    return ids.map((id) => this.cache.get(id)).filter(Boolean);
  }

  /** After an edit: counts, the shapes and the images already on screen, fresh. */
  async refresh() {
    await this.refreshSummary();
    const token = ++this.token;
    this.stalled = false;
    const keep = Math.max(this.items.length, PAGE);
    const shapes = await datasets.shapes(this.name, this.view);
    if (token !== this.token) return;
    const was = this.sequence;
    this.setShapes(shapes);
    // the mosaic's order is for the old ids; ids that are still there keep their places until it plans again
    const here = new Set(shapes.ids);
    const old = new Set(was);
    this.sequence = [...was.filter((id) => here.has(id)), ...shapes.ids.filter((id) => !old.has(id))];
    const items = await this.fetch(this.sequence.slice(0, keep));
    if (token !== this.token) return;
    this.items = items;
    for (const id of this.selection.list()) if (!here.has(id)) this.selection.ids.delete(id);
    this.emit("shapes");
    this.emit("items");
    this.emit("selection");
  }

  /* ---- view ---- */

  async setView(patch) {
    this.view = { ...this.view, ...patch };
    this.selection.clear();
    this.emit("selection");
    await this.load();
  }

  setChannel(channel) {
    if (channel === this.channel) return;
    this.channel = channel;
    this.emit("channel");
  }

  /* ---- selection ---- */

  select(id, how) {
    if (how === "toggle") this.selection.toggle(id);
    else if (how === "tick") this.selection.tick(id);
    else if (how === "range") this.selection.range(this.order, id);
    else this.selection.only(id);
    this.emit("selection");
  }

  clearSelection() {
    if (!this.selection.size) return;
    this.selection.clear();
    this.emit("selection");
  }

  /** Every image the view selects, also the ones not loaded yet. */
  selectAll() {
    this.selection.fill(this.ids);
    this.emit("selection");
  }

  selectedItems() { return this.selection.list().map((id) => this.find(id)).filter(Boolean); }

  /* ---- operations; each one tells the user what happened and throws nothing the panels must handle ---- */

  async run(work, done) {
    try {
      const result = await work();
      this.note(done(result));
      await this.refresh();
      return true;
    } catch (err) {
      this.note(errText(err), "error");
      return false;
    }
  }

  /** One image's caption: patched in place, no reload, because the user is typing. */
  async saveCaption(id, channel, text) {
    await datasets.editCaptions(this.name, { ids: [id], channel, mode: "set", text });
    const item = this.find(id);
    if (item) {
      item.captions[channel] = text;
      this.emit("item", { id });
    }
    this.refreshSummary().catch(() => {});
  }

  editCaptions(ids, edit) {
    return this.run(() => datasets.editCaptions(this.name, { ids, channel: this.channel, ...edit }), (r) => `${r.changed} ${this.channel} captions changed.`);
  }

  /** Add, rename (`to`) or delete a caption channel; the page moves to the new name and drops a filter on a deleted one. */
  async editChannel(action, channel, to = "") {
    try {
      const { captions_removed: removed } = await datasets.editChannel(this.name, { action, channel, to });
      const becomes = { add: channel, rename: to, delete: "" }[action];
      if (action !== "add" && this.view.missing === channel) this.view = { ...this.view, missing: becomes };
      const moves = action === "add" || this.channel === channel;
      if (moves) this.channel = becomes;
      await this.refresh();
      if (moves) this.emit("channel");
      this.note({ add: `Added the ${channel} channel.`, rename: `${channel} is now ${to}.`, delete: `Deleted ${channel}; ${removed} captions removed.` }[action]);
    } catch (err) {
      this.note(errText(err), "error");
    }
  }

  /** Noise range ([low, high] clean fractions, null = whole scale) for images: patched in place, so a slider is not interrupted by a reload. */
  async saveRanges(ids, range) {
    const { changed } = await datasets.setRanges(this.name, ids, range);
    for (const id of ids) {
      const item = this.find(id);
      if (item) { item.range = range; this.emit("item", { id }); }
    }
    this.refreshSummary().catch(() => {});
    return changed;
  }

  addToSet(ids, setName) {
    return this.run(() => datasets.addToSet(this.name, setName, ids), (r) => `Set "${r.name}" now has ${r.members} images.`);
  }

  async removeFromSet(ids, setName) {
    const ok = await this.run(() => datasets.removeImages(this.name, ids, setName), (r) => `${r.removed} images left set "${setName}".`);
    if (ok) this.clearSelection();
    return ok;
  }

  async removeImages(ids) {
    const ok = await this.run(() => datasets.removeImages(this.name, ids, null), (r) => `${r.removed} images removed from the dataset (files untouched).`);
    if (ok) this.clearSelection();
    return ok;
  }

  deleteSet(setName) {
    return this.run(() => datasets.deleteSet(this.name, setName), () => `Set "${setName}" deleted (its images stay).`);
  }

  deleteCache(vae) {
    return this.run(() => datasets.deleteCache(this.name, vae), () => `Cache ${vae} deleted; the next run rebuilds it.`);
  }
}
