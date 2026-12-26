/* datasets/export_dialog.js -- write a set out as a kohya sd-scripts dataset: pictures with .txt captions of one channel,
   and a dataset.toml that points at them. */

import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { CHANNELS, datasets } from "./client.js";
import { icon } from "./icons.js";
import { plural } from "../lib/format.js";

export class ExportDialog {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state) {
    this.state = state;
    this.folder = h("input", { type: "text", placeholder: "/home/me/kohya/datasets/portraits", spellcheck: false, autocomplete: "off", "aria-label": "Output folder" });
    this.folder.addEventListener("keydown", (e) => { if (e.key === "Enter") this.begin(); });
    this.name = h("input", { type: "text", spellcheck: false, "aria-label": "Dataset name" });
    this.set = h("input", { type: "text", list: "ds-set-names", value: "all", spellcheck: false, "aria-label": "Set" });
    this.channel = h("select", { "aria-label": "Caption channel" }, ...CHANNELS.map((c) => h("option", { value: c, text: c })));
    this.repeats = h("input", { type: "number", min: 1, value: 1, "aria-label": "Repeats" });
    this.resolution = h("input", { type: "number", min: 64, step: 64, value: 1024, "aria-label": "Resolution" });
    this.link = h("input", { type: "checkbox" });
    this.status = h("div", { class: "imp-status" });
    this.start = h("button", { class: "btn btn-start", onclick: () => this.begin() }, icon("import"), "Export");
    this.dialog = h("dialog", { class: "dlg" },
      h("div", { class: "dlg-body" },
        h("h2", { class: "dlg-title", text: "Export for kohya" }),
        h("p", { class: "text-dim dlg-text", text: "Writes <repeats>_<name>/ with every picture and a .txt caption of the chosen channel (empty where the channel has none), and a dataset.toml for sd-scripts beside it. The folder must be new or empty." }),
        h("label", { class: "field" }, h("span", { text: "Output folder on this machine" }), this.folder),
        h("div", { class: "imp-opts" },
          h("label", { class: "field" }, h("span", { text: "Name" }), this.name),
          h("label", { class: "field" }, h("span", { text: "Set" }), this.set),
          h("label", { class: "field" }, h("span", { text: "Caption" }), this.channel)),
        h("div", { class: "imp-opts" },
          h("label", { class: "field" }, h("span", { text: "Repeats" }), this.repeats),
          h("label", { class: "field" }, h("span", { text: "Resolution" }), this.resolution),
          h("label", { class: "check" }, this.link, "Hard-link instead of copying")),
        this.status),
      h("div", { class: "dlg-foot" }, h("span", { class: "dlg-gap" }), h("button", { class: "btn btn-secondary", text: "Close", onclick: () => this.dialog.close() }), this.start));
    document.body.append(this.dialog);
  }

  open() {
    this.name.value ||= this.state.name;
    this.channel.value = this.state.channel;
    if (!this.dialog.open) this.dialog.showModal();
    this.folder.focus();
  }

  async begin() {
    const folder = this.folder.value.trim();
    if (!folder) { this.folder.focus(); return; }
    this.start.disabled = true;
    this.status.className = "imp-status";
    this.status.textContent = "Writing…";
    try {
      const done = await datasets.exportKohya(this.state.name, {
        folder, name: this.name.value.trim() || this.state.name, set: this.set.value.trim() || "all", channel: this.channel.value,
        repeats: Number(this.repeats.value) || 1, resolution: Number(this.resolution.value) || 1024, link: this.link.checked,
      });
      const empty = done.empty ? `, ${plural(done.empty, "caption")} empty` : "";
      this.status.textContent = `${plural(done.images, "picture")} written to ${done.folder}${empty}. Config: ${done.config}`;
    } catch (err) {
      this.status.className = "imp-status bad";
      this.status.textContent = errText(err);
    } finally {
      this.start.disabled = false;
    }
  }
}
