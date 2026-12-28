/* datasets/files_dialog.js -- what a dataset has on disk besides its pictures: the latent caches runs built for it, and the
   check for broken files and caches. */

import { h } from "../lib/dom.js";
import { Dialog, confirmDialog } from "../lib/dialog.js";
import { fmtBytes, plural } from "../lib/format.js";
import { icon } from "../lib/icons.js";
import { section } from "./fields.js";
import { HealthSection } from "./health_section.js";

export class FilesDialog extends Dialog {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state) {
    super("Files and caches");
    this.state = state;
    this.health = new HealthSection(state, () => this.draw());
    this.content = h("div", "ds-files");
    this.body.append(this.content);
    this.buttons.append(this.closeButton());
    state.addEventListener("summary", () => this.isOpen && this.draw());
  }

  open() {
    this.draw();
    super.open();
  }

  draw() {
    this.content.replaceChildren(this.caches(), section("Broken files", ...this.health.render()));
  }

  caches() {
    const rows = (this.state.summary?.caches ?? []).map((c) => {
      const label = c.label || c.vae;
      return h("div", { class: "ov-row" },
        h("span", { class: "ov-name", text: label, title: c.label ? `${c.label} (${c.vae})` : c.vae }),
        h("span", { class: "ov-val ov-grow ov-right", text: `${plural(c.files, "file")} · ${fmtBytes(c.bytes)}` }),
        h("button", { class: "icon-btn", title: "Delete this cache", "aria-label": `Delete cache ${label}`, onclick: () => this.removeCache(c.vae, label) }, icon("trash", 14)));
    });
    if (!rows.length) return section("Latent caches", h("p", { class: "text-dim", text: "None yet. A run that trains on this dataset builds one per VAE." }));
    return section("Latent caches", ...rows, h("p", { class: "text-dim", text: "Rebuilt by the next run; delete one after changing the images or the bucket settings." }));
  }

  async removeCache(vae, label) {
    if (await confirmDialog({ title: `Delete the cache for ${label}?`, text: "The next run that trains on this dataset builds it again." })) this.state.deleteCache(vae);
  }
}
