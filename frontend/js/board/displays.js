/* ---------------------------------------------------------------------------
   board/displays.js -- how each display *kind* is drawn.

   The backend says what a live view *is* (nodes/ui.py: kind chart | scalar |
   bars | text | progress | image | compare | line | result, plus the graph's own `status`, `history` and `queue`, which board/runs.js draws); this file is the
   only place that knows what each looks like. A new module of an existing
   kind needs no change here; a new kind is one function below, and an
   unknown kind degrades to a labelled placeholder rather than a blank hole.

   Every factory returns {el, update(), destroy()}. `update()` re-derives the
   picture from the shared `StreamState` (board/series.js) and is cheap to
   call -- the board throttles it. Nothing here keeps data of its own, so a
   block that is collapsed, removed and re-added shows the same thing.
   --------------------------------------------------------------------------- */

import { LossChart } from "../lib/loss_chart.js";
import {
  barsOf, chartRows, decimate, formatDuration, formatValue, lineOf, progressOf,
  referenceLines, resultOf, rowsToCsv, scalarOf, seriesFor, textOf,
} from "./series.js";
import { plotModel, readGrid } from "./compare_grid.js";
import { XYPlot } from "../lib/xy_plot.js";
import { fitColumns } from "./fit_grid.js";
import { liveText } from "./live_text.js";
import { PictureSwap } from "./picture_swap.js";
import { COUNTS, ViewWindow, rowsForWindow } from "./view.js";
import { h } from "../lib/dom.js";

/** Pictures up to this wide are shown at their own size (a grid of previews or reconstructions); larger ones are thumbnails of the grid's cell. */
const NATURAL_MAX = 640;

/** Points a chart is asked to draw. More than the plot has pixels for is
    wasted work; decimate() keeps the extremes so it is never a lie. */
const MAX_DRAWN_ROWS = 800;

/* ---- chart --------------------------------------------------------------- */

function chartDisplay({ module, state }) {
  const wrap = h("div", "bd-chart-wrap");

  // ---- controls: the old Monitor page's window / freeze / export ----
  const bar = h("div", "bd-chart-bar");
  const freeze = document.createElement("button");
  freeze.type = "button";
  freeze.className = "bd-btn bd-freeze";
  freeze.textContent = "Freeze";
  freeze.title = "Hold the picture where it is while the run continues";
  const counts = h("div", "bd-counts");
  const countButtons = COUNTS.map((value) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "bd-btn bd-count";
    b.textContent = value === "all" ? "All" : String(value);
    b.title = value === "all"
      ? "Every record (no panning)" : `Window of the last ${value} records`;
    b.addEventListener("click", () => { view.setCount(value, xs); update(); });
    counts.append(b);
    return [b, value];
  });
  const readout = h("div", "bd-window", "—");
  const csv = document.createElement("button");
  csv.type = "button";
  csv.className = "bd-btn bd-csv";
  csv.textContent = "CSV";
  csv.title = "Download every record this view holds as CSV";
  const AVERAGES = [["mean", 10], ["mean", 24], ["mean", 100], ["ema", 24], ["ema", 100], ["median", 25]];
  const AVERAGE_KEY = "bd.average";
  const label = ([method, window]) => `${method === "ema" ? "EMA" : method === "median" ? "Median" : "Mean"} ${window}`;
  let average = AVERAGES[1];
  try {
    const saved = localStorage.getItem(AVERAGE_KEY);
    average = AVERAGES.find((a) => label(a) === saved) || average;
  } catch { /* storage may be unavailable: the default stays */ }
  const averageSelect = document.createElement("select");
  averageSelect.className = "bd-btn bd-average";
  averageSelect.title = "How the average line and the tooltip's average are taken (steps in the window)";
  averageSelect.setAttribute("aria-label", "Average");
  for (const a of AVERAGES) averageSelect.append(new Option(label(a), label(a)));
  averageSelect.value = label(average);
  averageSelect.addEventListener("change", () => {
    average = AVERAGES.find((a) => label(a) === averageSelect.value) || average;
    try { localStorage.setItem(AVERAGE_KEY, label(average)); } catch { /* per-browser convenience only */ }
    if (chart) chart.setAverage({ method: average[0], window: average[1] });
  });
  bar.append(freeze, counts, readout, csv);

  const root = h("div", "bd-chart");
  const canvas = document.createElement("canvas");
  canvas.className = "bd-canvas";
  root.append(canvas);

  const slider = document.createElement("input");
  slider.type = "range";
  slider.className = "bd-slider";
  slider.min = "0"; slider.max = "0"; slider.value = "0"; slider.step = "1";
  slider.title = "Scroll back through the run (needs a window size other than All)";
  wrap.append(bar, root, slider);

  const view = new ViewWindow();
  let xs = [];
  let chart = null;
  let signature = "";
  let lastCount = 0;
  const hidden = new Map(); // series key -> hidden, survives a rebuild
  const trend = module.scale !== "linear"; // the loss-like chart: is it getting better?
  const averaged = module.scale !== "linear";
  if (averaged) bar.insertBefore(averageSelect, csv);

  const build = (list) => {
    if (chart) {
      for (const s of chart.series) hidden.set(s.key, !!s.hidden);
      chart.destroy();
    }
    chart = new LossChart(canvas, {
      series: list.map((s) => ({
        key: s.key, label: s.label, color: s.color, hidden: hidden.get(s.key) || false,
      })),
      maxPoints: MAX_DRAWN_ROWS + 8,
      scale: module.scale === "linear" ? "linear" : "symlog",
      smoothWindow: averaged ? average[1] : 3,
      averageMethod: averaged ? average[0] : "mean",
      trend,
      xLabel: module.x === "t" ? "t (s)" : "Step",
    });
    signature = list.map((s) => `${s.key}:${s.color}`).join("|");
  };

  const syncControls = (v) => {
    for (const [b, value] of countButtons) b.classList.toggle("active", value === view.count);
    freeze.textContent = v.frozen ? "Resume" : "Freeze";
    freeze.classList.toggle("is-on", v.frozen);
    slider.disabled = v.sliderDisabled;
    if (!view.dragging) {
      slider.max = String(v.maxIdx);
      slider.value = String(v.startIdx);
    }
    if (v.first === null) readout.textContent = "—";
    else {
      const unit = module.x === "t" ? "s" : "";
      readout.textContent = `${module.x === "t" ? "t " : "steps "}${formatValue(v.first)}–${formatValue(v.last)}${unit}`
        + (v.last < v.latest ? ` / ${formatValue(v.latest)}` : "");
    }
  };

  function update() {
    const list = seriesFor(module, state);
    if (!list.length) {
      // Nothing to draw -- which is also what a `clear` leaves behind. Return
      // without touching the canvas and the PREVIOUS run's curve stays up until
      // the new run's first report (minutes, while the model loads).
      if (chart) chart.reset();
      xs = [];
      lastCount = 0;
      view.restart();
      syncControls(view.apply(xs));
      return;
    }
    if (!chart || signature !== list.map((s) => `${s.key}:${s.color}`).join("|")) build(list);
    const keys = list.map((s) => s.key);
    const all = chartRows(state, module, keys);
    if (all.length < lastCount) view.restart(); // fewer records than before: a new run
    lastCount = all.length;
    xs = all.map((r) => r.x);
    const v = view.apply(xs);
    const shown = rowsForWindow(all, v.range, (averaged ? average[1] : 3) * 3);
    const rows = decimate(shown, MAX_DRAWN_ROWS, keys);
    chart.reset();
    for (const r of rows) chart.addPoint(r.x, r.values);
    chart.setViewRange(v.range);
    chart.setReferenceLines(referenceLines(module, state));
    syncControls(v);
  }

  freeze.addEventListener("click", () => { view.toggleFreeze(xs); update(); });
  slider.addEventListener("pointerdown", () => {
    view.setDragging(true, parseInt(slider.max, 10) || 0);
  });
  const release = () => { view.setDragging(false); update(); };
  slider.addEventListener("pointerup", release);
  slider.addEventListener("pointercancel", release);
  slider.addEventListener("change", release);
  slider.addEventListener("input", () => {
    view.pan(parseInt(slider.value, 10) || 0, xs);
    update();
  });
  csv.addEventListener("click", () => {
    if (!state.rows.length) return;
    const blob = new Blob([rowsToCsv(state.rows)], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${module.name || "chart"}-${new Date().toISOString().replace(/[:.]/g, "-")}.csv`;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  return {
    el: wrap,
    update,
    destroy() { if (chart) chart.destroy(); },
  };
}

/* ---- scalar -------------------------------------------------------------- */

function scalarDisplay({ module, state }) {
  const root = h("div", "bd-scalar");
  const value = h("div", "bd-scalar-value", "—");
  const unit = h("div", "bd-scalar-unit");
  const sub = h("div", "bd-scalar-sub");
  root.append(value, unit, sub);
  return {
    el: root,
    update() {
      const r = scalarOf(module, state);
      if (!r) { value.textContent = "—"; unit.textContent = ""; sub.textContent = "waiting for data"; return; }
      value.textContent = formatValue(r.value);
      unit.textContent = r.series.unit || "";
      const ref = referenceLines(module, state)[0];
      const against = ref ? ` · of ${formatValue(ref.value)}${r.series.unit ? " " + r.series.unit : ""}` : "";
      sub.textContent = r.stale
        ? `last seen at ${module.x === "t" ? formatDuration(r.x.t) : "step " + r.x.step}${against}`
        : `${r.series.label}${against}`;
      root.classList.toggle("is-stale", r.stale);
    },
    destroy() {},
  };
}

/* ---- bars ---------------------------------------------------------------- */

function barsDisplay({ module, state }) {
  const root = h("div", "bd-bars");
  return {
    el: root,
    update() {
      const items = barsOf(module, state);
      root.replaceChildren();
      if (!items.length) { root.append(h("div", "bd-empty", "waiting for data")); return; }
      const max = Math.max(...items.map((i) => i.value), 1e-9);
      for (const it of items) {
        const row = h("div", "bd-bar-row");
        const label = h("div", "bd-bar-label", it.label);
        const track = h("div", "bd-bar-track");
        const fill = h("div", "bd-bar-fill");
        fill.style.width = `${Math.max(0, (it.value / max) * 100)}%`;
        fill.style.background = it.color;
        track.append(fill);
        const val = h("div", "bd-bar-value", `${formatValue(it.value)}${it.unit ? " " + it.unit : ""}`);
        row.append(label, track, val);
        root.append(row);
      }
    },
    destroy() {},
  };
}

/* ---- text ---------------------------------------------------------------- */

function textDisplay({ module, state }) {
  const live = liveText("bd-text");
  return {
    el: live.el,
    update() {
      const t = textOf(module, state);
      live.set(t === null ? "—" : t);
    },
    destroy: live.destroy,
  };
}

/* ---- progress ------------------------------------------------------------ */

function progressDisplay({ module, state }) {
  const root = h("div", "bd-progress");
  const head = h("div", "bd-progress-head");
  const left = h("div", "bd-progress-count", "—");
  const right = h("div", "bd-progress-eta");
  head.append(left, right);
  const track = h("div", "bd-progress-track");
  const fill = h("div", "bd-progress-fill");
  track.append(fill);
  root.append(head, track);
  return {
    el: root,
    update() {
      const p = progressOf(module, state);
      if (!p) { left.textContent = "waiting for data"; right.textContent = ""; fill.style.width = "0%"; return; }
      const pct = p.fraction === null ? null : Math.round(p.fraction * 1000) / 10;
      left.textContent = p.total
        ? `${formatValue(p.value)} / ${formatValue(p.total)}${pct === null ? "" : ` · ${pct}%`}`
        : formatValue(p.value);
      const bits = [];
      if (p.rate) bits.push(`${p.rate >= 10 ? p.rate.toFixed(0) : p.rate.toFixed(2)}/s`);
      if (p.done) bits.push(state.runEnd.cancelled ? "cancelled" : "finished");
      else if (p.eta !== null) bits.push(`ETA ${formatDuration(p.eta)}`);
      right.textContent = bits.join(" · ");
      fill.style.width = `${p.fraction === null ? 0 : p.fraction * 100}%`;
      root.classList.toggle("is-done", p.done);
    },
    destroy() {},
  };
}

/* ---- images -------------------------------------------------------------- */

const artifactUrl = (item) => `/api/v1/artifacts/${item.path.split("/").map(encodeURIComponent).join("/")}${item.v ? `?v=${encodeURIComponent(item.v)}` : ""}`;

/**
 * The pictures of the newest frame: `module.value_key` holds `[{path, seed, width, height, v?}]`, paths relative to /api/v1/artifacts.
 * A frame with `live: true` is a preview of a picture still forming (`step` of `total`): one file rewritten for each frame, told apart by `v`.
 * The finished images arrive in the same stream and take the place of the preview. One picture is one <img> kept for good and fed through
 * a PictureSwap, so a stream of previews never rebuilds the DOM or reloads a picture that is already loading. With nothing to show it is
 * only hidden: a stream that reconnects empties its state and fills it again from the replay, and the element must survive that.
 */
function imageDisplay({ module, state }) {
  const root = h("div", "bd-images");
  const none = h("div", "bd-empty", "No pictures yet");
  let single = null; // {frame, img, chip, swap} once one picture has been shown
  let key = null;    // what the grid shows, to leave it alone when nothing changed
  let shape = null;  // {count, aspect}: what the grid has to fit into a box of its own

  // In a block with a height of its own (a node stretched by the user) the grid is laid out so that every picture is as large as the box allows: the number of
  // columns that gives the largest pictures for the box and the pictures' proportions. Elsewhere the grid keeps to its width and grows downward.
  const fit = () => {
    const boxed = !single && shape && root.closest(".stretched");
    root.classList.toggle("is-fit", Boolean(boxed));
    if (!boxed || !root.clientWidth || !root.clientHeight) return;
    const gap = parseFloat(getComputedStyle(root).columnGap) || 0;
    const { cols, rows } = fitColumns({ count: shape.count, aspect: shape.aspect, width: root.clientWidth, height: root.clientHeight, gap, caption: 18 });
    root.style.setProperty("--cols", String(cols));
    root.style.setProperty("--rows", String(rows));
  };
  const watch = typeof ResizeObserver === "function" ? new ResizeObserver(fit) : null;
  watch?.observe(root);

  const asSingle = () => {
    if (single) return single;
    key = null;
    const frame = h("div", "bd-image bd-picture");
    const img = document.createElement("img");
    img.alt = "";
    const chip = h("div", "bd-live");
    chip.hidden = true;
    const cap = h("div", "bd-image-cap");
    frame.append(img, chip, cap);
    root.replaceChildren(none, frame);
    root.classList.add("is-single");
    shape = null;
    root.classList.remove("is-fit");
    single = { frame, img, chip, cap, swap: new PictureSwap(img), url: null };
    frame.addEventListener("click", () => { if (single?.url) window.open(single.url, "_blank", "noopener"); }); // a preview has no file of its own to open
    return single;
  };

  const showOne = (item, frame) => {
    const one = asSingle();
    one.frame.hidden = false;
    none.hidden = true;
    const live = frame.live === true;
    if (item.width && item.height) one.img.style.aspectRatio = `${item.width} / ${item.height}`;
    one.frame.classList.toggle("is-live", live);
    one.url = live ? null : artifactUrl(item);
    one.frame.classList.toggle("is-link", !live);
    one.chip.hidden = !live;
    if (live) one.chip.textContent = frame.total ? `preview ${frame.step}/${frame.total}` : "preview";
    one.cap.textContent = live ? "" : `${item.seed !== undefined ? `seed ${item.seed} · ` : ""}${item.width}×${item.height}`;
    one.swap.show(artifactUrl(item));
  };

  const showGrid = (items) => {
    const next = items.map((i) => i.path).join("|");
    if (!single && next === key) return;
    single?.swap.destroy();
    single = null;
    key = next;
    shape = { count: items.length, aspect: items[0].width && items[0].height ? items[0].width / items[0].height : 1 };
    const natural = items[0].width > 0 && items[0].width <= NATURAL_MAX ? items[0].width : 0;
    if (natural) root.style.setProperty("--natural", `${natural}px`);
    else root.style.removeProperty("--natural");
    if (items[0].width > 0) root.style.setProperty("--real", `${items[0].width}px`); // the node monitor shows every picture at its own size
    else root.style.removeProperty("--real");
    root.replaceChildren();
    root.classList.remove("is-single");
    for (const item of items) {
      const link = document.createElement("a");
      link.className = "bd-image";
      link.href = artifactUrl(item);
      link.target = "_blank";
      link.rel = "noopener";
      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = link.href;
      img.alt = `seed ${item.seed ?? ""}`;
      link.append(img, h("div", "bd-image-cap", `${item.seed !== undefined ? `seed ${item.seed} · ` : ""}${item.width}\u00d7${item.height}`));
      root.append(link);
    }
    fit();
  };

  return {
    el: root,
    update() {
      const frame = state.latestFrame || {};
      const list = frame[module.value_key];
      const items = Array.isArray(list) ? list.filter((i) => i && typeof i.path === "string") : [];
      if (!items.length) {
        none.hidden = false;
        if (single) single.frame.hidden = true;
        else if (key !== "") { shape = null; key = ""; root.replaceChildren(none); }
        return;
      }
      if (items.length === 1) showOne(items[0], frame);
      else showGrid(items);
    },
    destroy() { watch?.disconnect(); single?.swap.destroy(); },
  };
}

/* ---- line and result ---------------------------------------------------- */

/** One sentence a node keeps current ("Training · step 120 of 1000"). */
function lineDisplay({ module, state }) {
  const live = liveText("bd-line");
  return {
    el: live.el,
    update() {
      const text = lineOf(module, state);
      live.set(text === null ? "—" : text);
      live.text.classList.toggle("is-empty", text === null);
    },
    destroy: live.destroy,
  };
}

/** What a node produced: the newest value of each key it names, as a small list. */
function resultDisplay({ module, state }) {
  const root = h("div", "bd-result");
  let shown = "";
  return {
    el: root,
    update() {
      const rows = resultOf(module, state);
      const key = JSON.stringify(rows);
      if (key === shown) return;
      shown = key;
      root.replaceChildren();
      if (!rows.length) { root.append(h("div", "bd-empty", "Nothing yet")); return; }
      for (const r of rows) {
        const row = h("div", "bd-result-row");
        const value = h("div", "bd-result-value", r.unit ? `${r.text} ${r.unit}` : r.text);
        value.title = r.text;
        row.append(h("div", "bd-result-label", r.label), value);
        root.append(row);
      }
    },
    destroy() {},
  };
}

/* ---- graph run status ---------------------------------------------------- */

/* The run states the backend actually has (domain/value_objects.GraphStatus):
   planned, queued, running, finished, error, stopped. */
const STATUS_CLASS = {
  planned: "status-idle", queued: "status-idle", running: "status-running", finished: "status-completed",
  error: "status-failed", stopped: "status-cancelled",
};

/** The run's state, from `ctx.execution()` -- polled by the page, since a
    run's lifecycle is persisted state rather than a monitor stream:
    `{execution_id, status, started_at, finished_at, error, done, total}`. */
function statusDisplay({ ctx }) {
  const root = h("div", "bd-status");
  const pill = document.createElement("span");
  pill.className = "status-badge status-idle";
  pill.textContent = "no run yet";
  const line = h("div", "bd-status-line");
  const err = h("div", "bd-status-error");
  err.hidden = true;
  const top = h("div", "bd-status-top");
  top.append(pill);
  root.append(top, line, err);
  return {
    el: root,
    update() {
      const e = ctx && ctx.execution ? ctx.execution() : null;
      if (!e) {
        pill.className = "status-badge status-idle";
        pill.textContent = "no run yet";
        line.textContent = "Press Run to start.";
        err.hidden = true;
        return;
      }
      pill.className = `status-badge ${STATUS_CLASS[e.status] || "status-idle"}`;
      pill.textContent = e.status;
      const bits = [`#${e.execution_id}`];
      if (e.started_at) {
        const end = e.finished_at ? Date.parse(e.finished_at) : Date.now();
        bits.push(formatDuration((end - Date.parse(e.started_at)) / 1000));
      }
      if (e.total) bits.push(`${e.done || 0} / ${e.total} nodes finished`);
      line.textContent = bits.join(" · ");
      err.hidden = !e.error;
      err.textContent = e.error || "";
    },
    destroy() {},
  };
}

/* ---- compare ------------------------------------------------------------- */

/**
 * Pictures to compare: `module.value_key` of the newest frame holds `{columns: [step, ...], rows: [{label, title, cells: [{path, full} | null, ...]}]}`, one column
 * for every round of training samples and one row for every prompt and seed. It is drawn by an XYPlot the other way round: a header for every prompt across
 * the top (cut to a line, the whole text on hover) and a row for every step below, so the grid grows downward and the plot follows the newest round.
 * Nothing is rebuilt unless a column or a path changed.
 */
function compareDisplay({ module, state }) {
  const plot = new XYPlot({ cell: pictureCell });
  const empty = h("div", "bd-empty", "No pictures yet");
  const root = h("div", "bd-compare");
  root.append(empty, plot.el);
  let key = null;
  return {
    el: root,
    update() {
      const grid = readGrid(state.latestFrame, module.value_key);
      if (grid.signature === key) return;
      key = grid.signature;
      const any = grid.columns.length > 0 && grid.rows.length > 0;
      empty.hidden = any;
      plot.el.hidden = !any;
      if (any) plot.update(plotModel(grid)); else plot.clear();
    },
    destroy() { plot.destroy(); },
  };
}

/** One picture of the plot: the small one, a click opens the whole one. */
function pictureCell(picture) {
  if (typeof picture?.path !== "string") return h("div", "bd-cell is-missing");
  const link = document.createElement("a");
  link.className = "bd-cell";
  link.href = artifactUrl({ path: picture.full || picture.path });
  link.target = "_blank";
  link.rel = "noopener";
  const img = document.createElement("img");
  img.loading = "lazy";
  img.src = artifactUrl({ path: picture.path });
  img.alt = "";
  link.append(img);
  return link;
}

/* ---- dispatch ------------------------------------------------------------ */

const KINDS = {
  chart: chartDisplay, scalar: scalarDisplay, bars: barsDisplay,
  text: textDisplay, progress: progressDisplay, image: imageDisplay, compare: compareDisplay, status: statusDisplay,
  line: lineDisplay, result: resultDisplay,
};

export const KNOWN_KINDS = Object.keys(KINDS);

/** A display for `module` (a descriptor from /boards/modules), reading
    `state`. An unknown kind gets a placeholder that says so. */
export function createDisplay({ module, state, ctx }) {
  const make = KINDS[module.kind];
  if (!make) {
    const el = h("div", "bd-empty", `This page does not know how to draw a "${module.kind}" view.`);
    return { el, update() {}, destroy() {} };
  }
  return make({ module, state, ctx });
}
