/* ---------------------------------------------------------------------------
   graph/starters.js -- "Quick workflow": the few choices made before a graph
   exists (checkpoint, dataset, output, length), drawn by the same controls a
   node port uses; the server returns the whole graph and the document loads it.
   The answers are kept per starter in this browser so the next graph starts
   from the last one.
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { errText } from "../lib/errors.js";
import { buildControl } from "../lib/controls.js";
import { isChannelPicker } from "../lib/picker_options.js";
import { h } from "../lib/dom.js";
import { Dialog, confirmDialog } from "../lib/dialog.js";
import { readJson, writeJson } from "../lib/storage.js";

const KEY = "g2.starter.v1";

const remembered = (name) => readJson(KEY, {})[name] || {};
const remember = (name, values) => writeJson(KEY, { ...readJson(KEY, {}), [name]: values });

/** Labels of the required fields that have no answer yet, in the order the dialog shows them. */
export function missingRequired(starter, values) {
  const empty = (v) => v === undefined || v === null || String(v).trim() === "";
  return starter.options.filter((o) => o.required && empty(values[o.name])).map((o) => o.label);
}

export class StarterDialog {
  constructor(doc, { options, note, onBuilt }) {
    this.doc = doc;
    this.options = options;
    this.note = note;
    this.onBuilt = onBuilt;
    this.dialog = new Dialog("Quick workflow");
    this._starters = null;
  }

  async open() {
    try {
      this._starters ||= (await api("/starters")).starters;
    } catch (err) {
      return this.note(`Starters unavailable: ${errText(err)}`, "error");
    }
    this._draw(this._starters[0]);
    this.dialog.open();
  }

  _draw(starter) {
    const known = new Set(starter.options.map((o) => o.name));
    const kept = Object.fromEntries(Object.entries(remembered(starter.name)).filter(([name]) => known.has(name)));  // a field the starter no longer has is not sent
    const values = { ...Object.fromEntries(starter.options.filter((o) => o.default !== undefined).map((o) => [o.name, o.default])), ...kept };
    this.problem = h("div", "error-box");
    this.problem.hidden = true;
    this.dialog.body.replaceChildren(this.dialog.title, this._chooser(starter), h("p", "g2-insp-doc", starter.doc));
    const channelFields = [];  // redrawn when the dataset changes: its channels are what they offer
    const control = (spec) => buildControl(spec, {
      value: values[spec.name],
      onDraft: () => {},
      onCommit: (value) => {
        values[spec.name] = value;
        if (spec.picker === "dataset") for (const field of channelFields) field.row.lastChild.replaceWith(control(field.spec));
      },
      options: () => this.options(spec, values),
      note: this.note,
    });
    for (const spec of starter.options) {
      const row = h("div", "g2-dialog-row");
      const label = h("label", "gs-label", spec.required ? `${spec.label} *` : spec.label);
      label.title = spec.doc || "";
      row.append(label, control(spec));
      if (isChannelPicker(spec)) channelFields.push({ spec, row });
      this.dialog.body.append(row);
    }
    this.dialog.body.append(this.problem);
    const create = h("button", { type: "button", class: "btn btn-start", text: "Create", onclick: () => this._create(starter, values) });
    this.dialog.buttons.replaceChildren(h("span", "dlg-gap"), this.dialog.closeButton("Cancel"), create);
  }

  _chooser(current) {
    const choose = h("select", "cfg-input");
    for (const starter of this._starters) {
      const option = h("option", "", starter.label);
      option.value = starter.name;
      option.selected = starter.name === current.name;
      choose.append(option);
    }
    choose.addEventListener("change", () => this._draw(this._starters.find((s) => s.name === choose.value)));
    return choose;
  }

  _say(message) {
    this.problem.textContent = message;
    this.problem.hidden = !message;
    if (message) this.problem.scrollIntoView({ block: "nearest" });  // a long form may have it below the fold
  }

  async _create(starter, values) {
    const missing = missingRequired(starter, values);
    if (missing.length) return this._say(`Still needed: ${missing.join(", ")}.`);
    this._say("");
    if (this.doc.nodes.size && !(await confirmDialog({ title: "Replace the current canvas with the new graph?", ok: "Replace" }))) return;
    try {
      const built = await api(`/starters/${encodeURIComponent(starter.name)}`, { method: "POST", body: { options: values } });
      remember(starter.name, values);
      this.doc.load(built);
      this.dialog.close();
      this.note(`${starter.label}: ${this.doc.nodes.size} nodes.`, "success");
      this.onBuilt?.();
    } catch (err) {
      this._say(errText(err));
      this.note(errText(err), "error");
    }
  }
}
