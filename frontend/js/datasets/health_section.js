/* datasets/health_section.js -- "Files and caches": what /health finds broken in the dataset (picture files gone or changed,
   thumbnails, latent caches, hex pictures) and the repairs each finding offers. Nothing is checked until asked for. */

import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { datasets } from "./client.js";
import { icon } from "../lib/icons.js";
import { plural } from "../lib/format.js";
import { confirmDialog } from "../lib/dialog.js";

const TITLES = {
  "images:missing_file": "Picture files not found",
  "images:changed_file": "Picture files changed since they were added",
  "images:unreadable_file": "Picture files the disk could not read",
  "thumbnails:orphan": "Thumbnails of removed pictures",
  "thumbnails:stale": "Thumbnails of changed pictures",
  "thumbnails:wrong": "Wrong or damaged thumbnails",
  "thumbnails:unfinished_file": "Half-written thumbnails",
  "latents:unreadable_cache": "Damaged latent caches",
  "latents:lost_latents": "Latents whose file is missing or damaged",
  "latents:unused_latents": "Latents of removed pictures",
  "latents:unused_shard": "Latent files nothing uses",
  "latents:unfinished_file": "Half-written latent files",
  "hex:unreadable_folder": "Damaged hex folders",
  "hex:lost_picture": "Hex pictures without a file",
  "hex:unused_picture": "Hex pictures of removed pictures",
  "hex:unlisted_file": "Hex files nothing uses",
  "hex:unfinished_file": "Half-written hex files",
};
const ACTIONS = { relink: "Find moved files", adopt: "Use the new content", remove: "Remove from dataset", clean: "Clean up" };
const SHOWN = 4;

export class HealthSection {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state, redraw) {
    this.state = state;
    this.redraw = redraw;
    this.problems = null;  // null until the first check
    this.failed = [];
    this.deep = false;
    this.busy = false;
    this.error = "";
    this.folder = h("input", { class: "field-input", type: "text", placeholder: "Folder the files were moved to", "aria-label": "Folder to search for moved files", spellcheck: false });
  }

  render() {
    const check = (deep, label, title) => h("button", { class: "btn btn-secondary btn-small", text: label, title, disabled: this.busy, onclick: () => this.check(deep) });
    const out = [h("div", { class: "ov-row" }, check(false, "Check", "Look for missing files and broken caches"),
      check(true, "Check thoroughly", "Also read every picture file and compare its content; slower"))];
    if (this.busy) out.push(h("p", { class: "text-dim", text: "Working…" }));
    else if (this.error) out.push(h("p", { class: "error-inline", text: this.error }));
    else if (this.problems) out.push(...this.findings());
    return out;
  }

  findings() {
    const out = this.failed.length ? [h("div", { class: "ov-note warn", text: `${plural(this.failed.length, "item")} could not be repaired: ${this.failed[0].why}` })] : [];
    if (!this.problems.length) return [...out, h("div", { class: "ov-note good" }, icon("check", 14), "Nothing is broken.")];
    const groups = new Map();
    for (const p of this.problems) {
      const id = `${p.area}:${p.kind}`;
      if (!groups.has(id)) groups.set(id, []);
      groups.get(id).push(p);
    }
    for (const [id, found] of groups) out.push(this.group(id, found));
    const cleanable = this.problems.filter((p) => p.fixes.includes("clean"));
    if (cleanable.length > 1) out.push(h("button", { class: "btn btn-start btn-small", text: "Clean up everything derived", title: "Delete broken and unused caches, thumbnails and hex files; picture files are not touched", onclick: () => this.repair("clean", cleanable) }));
    return out;
  }

  group(id, found) {
    const total = found.reduce((n, p) => n + p.count, 0);
    const lines = found.slice(0, SHOWN).map((p) => h("div", { class: "ov-health-line text-dim", text: p.detail, title: p.detail }));
    if (found.length > SHOWN) lines.push(h("div", { class: "text-dim ov-hint", text: `and ${found.length - SHOWN} more` }));
    const fixes = [...new Set(found.flatMap((p) => p.fixes))];
    const buttons = fixes.map((action) => h("button", {
      class: `btn btn-small ${action === "remove" ? "btn-kill" : "btn-secondary"}`, text: ACTIONS[action] ?? action,
      onclick: () => this.repair(action, found.filter((p) => p.fixes.includes(action))),
    }));
    return h("div", { class: "ov-health" }, h("div", { class: "ov-note warn", text: `${TITLES[id] ?? id} · ${total}` }), ...lines,
      fixes.includes("relink") ? this.folder : "", h("div", { class: "ov-health-actions" }, ...buttons));
  }

  async check(deep) {
    this.deep = deep;
    this.failed = [];
    await this.during(async () => {});
  }

  async repair(action, problems) {
    const folder = this.folder.value.trim();
    if (action === "relink" && !folder) {
      this.state.note("Type the folder to search first.", "error");
      this.folder.focus();
      return;
    }
    if (action === "remove" && !(await confirmDialog({ title: `Remove ${plural(problems.length, "image")} from the dataset?`, text: "Their captions and sets go with them. No file is touched.", ok: "Remove" }))) return;
    await this.during(async () => {
      const done = await datasets.repair(this.state.name, { action, keys: problems.map((p) => p.key), folder, deep: this.deep });
      this.failed = done.failed;
      this.state.note(`${plural(done.fixed, "item")} repaired.`);
      await this.state.refresh();
    });
  }

  /** Do the work, then read the findings afresh; a failure is shown in the section. */
  async during(work) {
    this.busy = true;
    this.error = "";
    this.redraw();
    try {
      await work();
      this.problems = await datasets.health(this.state.name, this.deep);
    } catch (err) {
      this.error = errText(err);
    }
    this.busy = false;
    this.redraw();
  }
}
