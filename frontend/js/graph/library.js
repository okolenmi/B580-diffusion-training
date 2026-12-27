/* ---------------------------------------------------------------------------
   graph/library.js -- saved graphs: list, save the open one, load, delete.

   The library stores the document as it is (graph-json.md); a saved graph of
   an older format is listed but loading it explains that the editor reads
   format 3 only -- there is no silent conversion.
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { errText } from "../lib/errors.js";
import { confirmDialog } from "../lib/dialog.js";
import { h } from "../lib/dom.js";

const button = (label, onClick, extra = "") => h("button", {
  type: "button", class: `btn btn-secondary btn-small g2-lib-btn ${extra}`.trim(), text: label,
  onclick: (e) => { e.stopPropagation(); onClick(); },
});

export class Library {
  constructor({ list, nameInput, saveBtn }, doc, { onNote, onLoaded }) {
    this.root = list;
    this.nameInput = nameInput;
    this.doc = doc;
    this.onNote = onNote;
    this.onLoaded = onLoaded;
    saveBtn.addEventListener("click", () => this.save());
    nameInput.addEventListener("keydown", (e) => { if (e.key === "Enter") this.save(); });
  }

  async refresh() {
    try {
      this.render((await api("/graphs/library")).graphs || []);
    } catch (err) {
      this.onNote(errText(err), "error");
    }
  }

  render(graphs) {
    this.root.replaceChildren();
    if (!graphs.length) {
      this.root.append(h("div", "console-line info", "No saved graphs."));
      return;
    }
    for (const g of graphs) {
      const actions = h("span", "g2-lib-actions", button("Load", () => this.load(g.name)), button("Del", () => this.remove(g.name), "btn-danger"));
      this.root.append(h("div", "exec-row",
        h("span", { text: g.name, title: g.description || g.name }), h("span", "exec-meta", `${g.node_count} nodes`), actions));
    }
  }

  async save() {
    const name = this.nameInput.value.trim();
    if (!name || name.length > 120) return this.onNote("Graph name must be 1-120 characters.", "warn");
    if (!this.doc.nodes.size) return this.onNote("Canvas is empty -- nothing to save.", "warn");
    try {
      const res = await api(`/graphs/library/${encodeURIComponent(name)}`, { method: "PUT", body: this.doc.toJSON() });
      this.onNote(`Saved "${res.name}" (${res.node_count} nodes).`, "success");
      this.nameInput.value = "";
      await this.refresh();
    } catch (err) {
      this.onNote(errText(err), "error");
    }
  }

  async load(name) {
    if (this.doc.nodes.size && !(await confirmDialog({ title: `Replace the current canvas with "${name}"?`, ok: "Replace" }))) return;
    try {
      const saved = await api(`/graphs/library/${encodeURIComponent(name)}`);
      this.doc.load(saved.graph || {});
      this.onNote(`Loaded "${name}" (${this.doc.nodes.size} nodes).`, "success");
      this.onLoaded?.();
    } catch (err) {
      this.onNote(`"${name}": ${errText(err)}`, "error");
    }
  }

  async remove(name) {
    if (!(await confirmDialog({ title: `Delete saved graph "${name}"?` }))) return;
    try {
      await api(`/graphs/library/${encodeURIComponent(name)}`, { method: "DELETE" });
      this.onNote(`Deleted "${name}".`, "warn");
      await this.refresh();
    } catch (err) {
      this.onNote(errText(err), "error");
    }
  }
}
