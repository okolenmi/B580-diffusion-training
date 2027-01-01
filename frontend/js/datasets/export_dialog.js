/* datasets/export_dialog.js -- write images out as a kohya sd-scripts dataset: pictures with .txt captions of one channel,
   and a dataset.toml that points at them. */

import { h } from "../lib/dom.js";
import { plural } from "../lib/format.js";
import { datasets } from "./client.js";
import { checkField, field, textInput } from "./fields.js";
import { FormDialog } from "./form_dialog.js";
import { ScopeChoice } from "./scope.js";

export class ExportDialog extends FormDialog {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state) {
    super({
      title: "Export for kohya", action: "Export", glyph: "import",
      intro: "Writes <repeats>_<name>/ with every picture and a .txt caption of the chosen channel (empty where the channel has none), and a dataset.toml for sd-scripts beside it. The folder must be new or empty.",
    });
    this.state = state;
    this.folder = textInput("Output folder", { placeholder: "/home/me/kohya/datasets/portraits" });
    this.name = textInput("Dataset name");
    this.scope = new ScopeChoice(state);
    this.channel = h("select", { "aria-label": "Caption channel" });
    this.repeats = h("input", { type: "number", min: 1, value: 1, "aria-label": "Repeats" });
    this.resolution = h("input", { type: "number", min: 64, step: 64, value: 1024, "aria-label": "Resolution" });
    this.link = h("input", { type: "checkbox" });
    this.fill(
      this.scope.el,
      field("Output folder on this machine", this.folder),
      h("div", "dlg-opts", field("Name", this.name, "dlg-grow"), field("Caption", this.channel)),
      h("div", "dlg-opts", field("Repeats", this.repeats), field("Resolution", this.resolution), checkField(this.link, "Hard-link instead of copying")));
  }

  /** @param {{kind?: string}} [ask]  which images to start from */
  open({ kind = "" } = {}) {
    this.scope.offer(kind);
    this.name.value ||= this.state.name;
    this.channel.replaceChildren(...this.state.channels().map((c) => h("option", { value: c, text: c })));
    this.channel.value = this.state.channel;
    super.open();
    this.folder.focus();
  }

  async act() {
    const folder = this.folder.value.trim();
    if (!folder) { this.folder.focus(); return false; }
    if (!this.channel.value) { this.say("This dataset has no caption channel to write."); return false; }
    this.say("Writing…");
    const done = await datasets.exportKohya(this.state.name, {
      folder, name: this.name.value.trim() || this.state.name, ...this.scope.value.body, channel: this.channel.value,
      repeats: Number(this.repeats.value) || 1, resolution: Number(this.resolution.value) || 1024, link: this.link.checked,
    });
    const empty = done.empty ? `, ${plural(done.empty, "caption")} empty` : "";
    this.say(`${plural(done.images, "picture")} written to ${done.folder}${empty}. Config: ${done.config}`);
    return false;
  }
}
