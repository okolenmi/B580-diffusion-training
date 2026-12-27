/* datasets/batch_panel.js -- the inspector for SEVERAL selected images: edit one caption channel in bulk (with a
   preview of the result on the first image), file them into a set, or remove them. */

import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { applyEdit, EDITS } from "./caption_edit.js";
import { datasets } from "./client.js";
import { icon } from "../lib/icons.js";
import { RangeControl } from "./range_control.js";
import { fmtCount } from "../lib/format.js";
import { channelChoice } from "./channels.js";
import { setInput } from "./fields.js";

const STACK = 5;

export class BatchPanel {
  /** @param {import("./library_state.js").LibraryState} state  @param {{onRemove: () => void}} hooks */
  constructor(root, state, hooks) {
    this.state = state;
    this.stack = h("div", { class: "bp-stack" });
    this.title = h("div", { class: "bp-title" });
    this.mode = h("select", { "aria-label": "Edit kind", onchange: () => this.sync() }, ...EDITS.map(([v, t]) => h("option", { value: v, text: t })));
    this.find = h("input", { type: "text", placeholder: "Find", spellcheck: false, "aria-label": "Find" });
    this.text = h("input", { type: "text", placeholder: "Text", spellcheck: false, "aria-label": "Text" });
    for (const input of [this.find, this.text]) {
      input.addEventListener("input", () => this.preview());
      input.addEventListener("keydown", (e) => { if (e.key === "Enter") this.apply(); });
    }
    this.tabs = channelChoice(state, { label: "Caption to edit", tabs: true });
    this.before = h("div", { class: "bp-diff dim" });
    this.after = h("div", { class: "bp-diff" });
    this.diff = h("div", { class: "bp-preview" }, this.before, this.after);
    this.applyBtn = h("button", { class: "btn btn-start btn-small", text: "Apply to all", onclick: () => this.apply() });
    this.setInput = setInput("Set name", { placeholder: "Set name…", onEnter: (name) => this.addToSet(name) });
    this.addBtn = h("button", { class: "btn btn-secondary btn-small", text: "Add", onclick: () => this.takeSetName() });
    this.range = new RangeControl({ button: "Apply to all", onApply: (range) => this.applyRange(range) });
    this.leaveBtn = h("button", { class: "btn btn-secondary btn-small bp-wide", onclick: () => state.removeFromSet(state.selection.list(), state.view.set) });
    root.append(
      h("div", { class: "bp-head" }, this.stack, this.title),
      h("div", { class: "ip-block" }, this.tabs.el, this.mode, h("div", { class: "bp-pair" }, this.find, this.text), this.diff, this.applyBtn),
      h("div", { class: "ip-block" }, h("div", { class: "ip-label", text: "Noise range" }), this.range.root),
      h("div", { class: "ip-block" }, h("div", { class: "ip-label", text: "Set" }), h("div", { class: "bp-pair bp-set" }, this.setInput, this.addBtn), this.leaveBtn),
      h("button", { class: "btn btn-kill btn-small ip-remove", onclick: () => hooks.onRemove() }, icon("trash", 14), "Remove from dataset"));
    state.addEventListener("channel", () => this.sync());
    state.addEventListener("items", () => this.preview());
  }

  show() {
    const picked = this.state.selectedItems().slice(0, STACK);
    this.stack.replaceChildren(...picked.map((item, n) => {
      const img = h("img", { src: datasets.imageUrl(this.state.name, item.id, 128), alt: "" });
      img.style.setProperty("--n", n);
      return img;
    }));
    this.title.replaceChildren(h("strong", { text: `${fmtCount(this.state.selection.size)} images` }), h("span", { class: "text-dim", text: "selected" }));
    const ranges = new Set(this.state.selectedItems().map((i) => JSON.stringify(i.range)));
    this.range.set(ranges.size === 1 ? JSON.parse([...ranges][0]) : null);  // a mixed selection starts from the whole scale
    this.leaveBtn.hidden = this.state.view.set === "all";
    this.leaveBtn.textContent = `Take out of “${this.state.view.set}”`;
    this.sync();
  }

  sync() {
    const mode = this.mode.value;
    this.find.hidden = mode !== "replace";
    this.text.hidden = mode === "clear";
    this.preview();
  }

  preview() {
    const first = this.state.selectedItems()[0];
    const old = first?.captions[this.state.channel] || "";
    this.diff.hidden = !first;
    if (!first) return;
    this.before.textContent = old || "(empty)";
    this.after.textContent = applyEdit(old, this.mode.value, this.text.value, this.find.value) || "(empty)";
  }

  async apply() {
    const mode = this.mode.value;
    if (mode !== "clear" && mode !== "replace" && !this.text.value) return;
    if (mode === "replace" && !this.find.value) return;
    const ok = await this.state.editCaptions(this.state.selection.list(), { mode, text: this.text.value, find: this.find.value });
    if (ok) { this.text.value = ""; this.find.value = ""; }
  }

  async applyRange(range) {
    const ids = this.state.selection.list();
    try {
      await this.state.saveRanges(ids, range);
      this.state.note(range ? `${ids.length} images now train ${Math.round(range[0] * 100)}–${Math.round(range[1] * 100)}% clean.` : `${ids.length} images take the whole noise scale.`);
    } catch (err) {
      this.state.note(errText(err), "error");
    }
  }

  takeSetName() {
    const name = this.setInput.value.trim();
    this.setInput.value = "";
    if (name) this.addToSet(name);
  }

  addToSet(name) {
    return this.state.addToSet(this.state.selection.list(), name);
  }
}
