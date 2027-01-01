/* datasets/overview_panel.js -- the inspector with nothing selected: how complete and how varied the dataset is, how evenly
   its noise ranges cover the noise scale, and the problems worth fixing before a run (the report). */

import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { addChannel } from "./channels.js";
import { datasets } from "./client.js";
import { section } from "./fields.js";
import { icon } from "../lib/icons.js";
import { fmtBytes, fmtCount, percent, plural } from "../lib/format.js";
import { Meter } from "../lib/meter.js";

const SHAPES = [["portrait", "Portrait"], ["square", "Square"], ["landscape", "Landscape"]];
const MODELS = [["tags", "Tag images…"], ["desc", "Describe images…"]];
const THIN = 0.3;  // a part of the noise scale that fewer than this share of the images teach is worth a warning

export class OverviewPanel {
  /** @param {import("./library_state.js").LibraryState} state  @param {{onCaption: (ask: object) => void}} hooks */
  constructor(root, state, hooks) {
    this.state = state;
    this.hooks = hooks;
    this.root = root;
    this.report = null;
    this.reportKey = "";
    this.visible = false;
    state.addEventListener("summary", () => this.visible && this.draw());
    state.addEventListener("channel", () => this.visible && this.loadReport());
  }

  show() {
    this.visible = true;
    this.draw();
    this.loadReport();
  }

  hide() { this.visible = false; }

  async loadReport() {
    const key = `${this.state.channel}:${this.state.summary?.images}:${JSON.stringify(this.state.summary?.captioned)}`;
    if (key === this.reportKey) return;
    this.reportKey = key;
    try {
      this.report = await datasets.report(this.state.name, this.state.channel);
    } catch (err) {
      this.report = { error: errText(err) };
    }
    if (this.visible) this.draw();
  }

  draw() {
    const me = this.state.summary;
    if (!me) return;
    const hint = "Click a picture to edit its caption. Shift-click selects a range, Ctrl-click adds one, Space opens a picture full size, and a selection can be dragged onto a set tab.";
    this.root.replaceChildren(...[this.facts(me), this.coverage(me), this.noise(me), this.problems(me), h("p", { class: "text-dim ov-hint", text: hint })].filter(Boolean));
  }

  /* ---- pieces ---- */

  facts(me) {
    const cell = (value, label) => h("div", { class: "ov-fact" }, h("strong", { text: value }), h("span", { class: "text-dim", text: label }));
    const smallest = this.report?.smallest_side;
    return h("section", { class: "ov-section" },
      h("div", { class: "ov-facts" }, cell(fmtCount(me.images), "images"), cell(fmtBytes(me.bytes), "on disk"), cell(smallest ? `${smallest}px` : "–", "smallest side")),
      me.images ? this.shapes(me) : h("p", { class: "text-dim", text: "No images yet." }));
  }

  shapes(me) {
    const total = Math.max(1, Object.values(me.orientation).reduce((a, b) => a + b, 0));
    const bar = h("div", { class: "stack" }, ...SHAPES.map(([k]) => {
      const part = h("i", { class: `stack-part ${k}`, title: `${me.orientation[k]} ${k}` });
      part.style.flexGrow = me.orientation[k];
      return part;
    }));
    const legend = h("div", { class: "legend" }, ...SHAPES.map(([k, t]) => h("span", { class: `legend-item ${k}` }, `${t} ${percent(me.orientation[k], total)}%`)));
    return h("div", {}, bar, legend);
  }

  coverage(me) {
    if (!me.images) return section("Captions", h("p", { class: "text-dim", text: "Nothing to caption yet." }));
    const rows = me.channels.map((c) => {
      const n = me.captioned[c] || 0;
      const missing = me.images - n;
      return h("div", { class: "ov-row" },
        h("span", { class: "ov-key", text: c }), new Meter(n / me.images, { goal: true }).el,
        h("span", { class: "ov-val", text: `${n} / ${me.images}` }),
        missing > 0 ? h("button", { class: "link", text: `${missing} missing`, title: "Show them", onclick: () => this.state.setView({ missing: c, set: "all" }) }) : h("span", { class: "ov-val ok", text: "complete" }));
    });
    const models = h("div", { class: "ov-actions" }, ...MODELS.map(([step, label]) => h("button",
      { class: "btn btn-secondary btn-small", onclick: () => this.hooks.onCaption({ kind: "all", step }) }, icon("sparkle", 13), label)));
    const add = h("button", { class: "link", text: "Add a channel…", onclick: () => addChannel(this.state) });
    return section("Captions", ...(rows.length ? rows : [h("p", { class: "text-dim", text: "No caption channels yet." })]), add, models);
  }

  /** How many images teach each part of the noise scale; null without ranges, where every image teaches all of it. */
  noise(me) {
    const { ranged, bins } = me.noise;
    if (!ranged) return null;
    const total = me.noise.images;
    const bars = bins.map((n, i) => {
      const bar = h("i", { class: `nc-bar${n / total < THIN ? " thin" : ""}`, title: `${percent(i, bins.length)}–${percent(i + 1, bins.length)}% clean: ${plural(n, "image")}` });
      bar.style.height = `${Math.max(3, percent(n, total))}%`;
      return bar;
    });
    const out = [h("div", { class: "nc-chart" }, ...bars), h("div", { class: "nc-scale text-dim" }, h("span", { text: "noise" }), h("span", { text: "clean" })),
      h("div", { class: "ov-note", text: `${plural(ranged, "image")} with a range` })];
    const runs = this.thinRuns(bins, total);
    for (const { from, to, least } of runs) {
      const where = `${percent(from, bins.length)}–${percent(to + 1, bins.length)}% clean`;
      out.push(h("div", { class: "ov-note warn", text: least === 0
        ? `Nothing trains ${where}: that part of the scale is left as it is in the model.`
        : `${where} is taught by only ${percent(least, total)}% of the images, so it counts for less in training than the rest.` }));
    }
    if (!runs.length) out.push(h("div", { class: "ov-note good" }, icon("check", 14), "Every part of the scale is taught by most images."));
    return section("Noise ranges", ...out);
  }

  /** Neighbouring bins below the thin line, as runs: {from, to, least} with the bin indices and the lowest count in the run. */
  thinRuns(bins, total) {
    const runs = [];
    bins.forEach((n, i) => {
      if (n / total >= THIN) return;
      const last = runs[runs.length - 1];
      if (last && last.to === i - 1) { last.to = i; last.least = Math.min(last.least, n); } else runs.push({ from: i, to: i, least: n });
    });
    return runs;
  }

  problems(me) {
    const r = this.report;
    const { channel } = this.state;
    const title = channel ? `Check · ${channel} captions` : "Check";
    if (!r) return section(title, h("p", { class: "text-dim", text: "Reading…" }));
    if (r.error) return section(title, h("p", { class: "error-inline", text: r.error }));
    if (!me.images) return section(title, h("p", { class: "text-dim", text: "Nothing to check yet." }));
    const out = [];
    const search = (q) => this.state.setView({ q, set: "all", missing: "" });
    if (channel && r.repeated_captions.length) {
      out.push(h("div", { class: "ov-note warn" }, `${plural(r.repeated_captions.length, "caption")} used by more than one image`),
        ...r.repeated_captions.slice(0, 4).map((c) => h("button", { class: "ov-line", title: "Search for it", onclick: () => search(c.text) }, h("span", { class: "ov-snip", text: c.text }), h("span", { class: "ov-count", text: `×${c.count}` }))));
    }
    if (channel && r.empty_captions.length) {
      out.push(h("div", { class: "ov-note warn" }, `${plural(r.empty_captions.length, "image")} without a ${this.state.channel} caption`,
        h("button", { class: "link", text: "show", onclick: () => this.state.setView({ missing: this.state.channel, set: "all" }) })));
    }
    if (channel && !out.length) out.push(h("div", { class: "ov-note good" }, icon("check", 14), "Every image has its own caption."));
    out.push(this.fold(`Sizes (${plural(r.distinct_sizes, "distinct size")})`, r.sizes.slice(0, 6).map((s) => h("span", { class: "chip", text: `${s.width}×${s.height} · ${s.count}` }))));
    if (channel && r.tags.length) {
      out.push(this.fold(`Most used tags (${plural(r.distinct_tags, "tag")})`,
        r.tags.slice(0, 16).map(([tag, n]) => h("button", { class: "chip chip-btn", title: "Search for it", onclick: () => search(tag) }, tag, h("span", { class: "chip-n", text: n })))));
    }
    return section(title, ...out);
  }

  /** A list nobody reads every time, closed until asked for. */
  fold(title, chips) {
    return h("details", { class: "ov-fold" }, h("summary", { class: "ov-sub", text: title }), h("div", { class: "ov-sizes" }, ...chips));
  }
}
