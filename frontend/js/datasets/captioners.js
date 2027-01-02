/* datasets/captioners.js -- the saved captioners and the form that adds or edits one. A captioner is a model type (a captioner node
   of the catalog, with its ports), where that model is and how it loads, under a name of its own; the server keeps them. What it
   writes is chosen at each captioning. The node's port groups say which value is which. */

import { api } from "../lib/api.js";
import { buildControl } from "../lib/controls.js";
import { confirmDialog } from "../lib/dialog.js";
import { h } from "../lib/dom.js";
import { fieldValues, isVisible } from "../lib/ports.js";
import { field, textInput } from "./fields.js";
import { FormDialog } from "./form_dialog.js";

const named = (name) => `/captioners/${encodeURIComponent(name)}`;

export const captioners = {
  list: async () => (await api("/captioners")).captioners,
  save: async (name, body) => (await api(named(name), { method: "PUT", body })).captioners,  // {node, params, replaces}
  remove: async (name) => (await api(named(name), { method: "DELETE" })).captioners,
  graph: (run) => api("/captioners/graph", { method: "POST", body: run }),
  /** The supported models: the captioner nodes of the catalog. */
  kinds: async () => (await api("/catalog")).nodes.filter((n) => n.category === "Captioners"),
};

const portsIn = (kind, groups) => kind.inputs.filter((p) => groups.includes(p.group));
/** What a saved captioner keeps of its model's ports. */
export const savedPorts = (kind) => portsIn(kind, ["model", "run"]);
/** What is chosen for each step of a captioning. */
export const stepPorts = (kind) => portsIn(kind, ["output", "more", "text"]);

/** The fields of `ports` under the groups their node declares. `params` is edited in place; `redraw` is called when a value decides
    which other fields show. */
export function portFields(kind, ports, params, { note, redraw }) {
  const values = fieldValues(ports, params);
  const gates = new Set(ports.map((p) => p.visible_when?.[0]));
  const row = (port) => {
    const set = (value) => { if (value === undefined) delete params[port.name]; else params[port.name] = value; };
    const control = buildControl(port, {
      value: params[port.name], onDraft: set, note,
      onCommit: (value) => { set(value); if (gates.has(port.name)) redraw(); },
    });
    const label = port.required ? `${port.label} *` : port.label;
    const wide = port.ui?.widget === "chips" || port.ui?.widget === "textarea";
    // chips are buttons of their own, which a <label> around them would press
    const el = wide ? h("div", "field cap-wide", h("span", { text: label }), control) : field(label, control);
    el.title = port.doc;
    return el;
  };
  return kind.groups.map((group) => {
    const rows = ports.filter((p) => p.group === group.id && isVisible(p, values)).map(row);
    if (!rows.length) return null;
    const grid = h("div", "cap-fields", ...rows);
    return group.collapsed ? h("details", "cap-group", h("summary", { text: group.label }), grid) : h("div", "cap-group", grid);
  }).filter(Boolean);
}

export class CaptionerEditor extends FormDialog {
  /** @param {(entries: object[], name: string) => void} onChange  the list after a save or a delete, and the name saved */
  constructor(onChange) {
    super({ title: "Captioner", action: "Save", glyph: "check", intro: "A captioner is one of the supported models and where it is, kept under a name you choose. What it writes is chosen when you caption." });
    this.onChange = onChange;
    this.kind = h("select", { "aria-label": "Model type", onchange: () => { this.params = {}; this.draw(); } });
    this.name = textInput("Captioner name", { placeholder: "For example: WD large" });
    this.settings = h("div", "cap-settings");
    this.remove = h("button", { type: "button", class: "btn btn-secondary", text: "Delete", onclick: () => this.forget() });
    this.buttons.insertBefore(this.remove, this.buttons.firstChild);
    this.fill(field("Model type", this.kind), field("Name", this.name), this.settings);
  }

  /** @param {object[]} kinds  @param {object|null} entry  the captioner to edit; null to add one */
  edit(kinds, entry = null) {
    this.kinds = kinds;
    this.entry = entry;
    this.params = { ...entry?.params };
    this.kind.replaceChildren(...kinds.map((k) => h("option", { value: k.class_name, text: k.display_name, title: k.doc })));
    this.kind.value = entry?.node ?? kinds[0]?.class_name ?? "";
    this.name.value = entry?.name ?? "";
    this.remove.hidden = !entry;
    this.start.disabled = false;
    this.say("");
    this.draw();
    this.open();
  }

  chosen() { return this.kinds.find((k) => k.class_name === this.kind.value); }

  draw() {
    const kind = this.chosen();
    this.settings.replaceChildren(...(kind ? portFields(kind, savedPorts(kind), this.params, { note: (text) => this.say(text, "bad"), redraw: () => this.draw() }) : []));
  }

  async act() {
    const name = this.name.value.trim();
    if (!name) { this.say("Give the captioner a name.", "bad"); return false; }
    const entries = await captioners.save(name, { node: this.kind.value, params: this.params, replaces: this.entry?.name ?? "" });
    this.close();
    this.onChange(entries, name);
    return false;
  }

  async forget() {
    const sure = await confirmDialog({ title: `Delete the captioner ${this.entry.name}?`, text: "Its settings are forgotten. Captions it wrote stay." });
    if (!sure) return;
    try {
      const entries = await captioners.remove(this.entry.name);
      this.close();
      this.onChange(entries, "");
    } catch (err) { this.say(String(err.message || err), "bad"); }
  }
}
