/* datasets/import_dialog.js -- read a folder of pictures (and their caption files) into the open dataset. */

import { h } from "../lib/dom.js";
import { fmtCount, percent, plural } from "../lib/format.js";
import { datasets } from "./client.js";
import { checkField, field, setInput, textInput } from "./fields.js";
import { JobDialog } from "./job_dialog.js";

const SHOWN_SKIPPED = 8;

export class ImportDialog extends JobDialog {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state) {
    super(state, {
      title: "Import images", action: "Import", glyph: "import", pillTitle: "Show the import",
      intro: "Pictures are read where they are, not copied. A caption file beside a picture (name.txt, name.tags.txt, name.desc.txt) is imported with it; a picture already in the dataset keeps its captions unless a caption file exists.",
    });
    this.watching = null;  // the job this page saw running, whose end it announces
    this.folder = textInput("Folder", { placeholder: "/home/me/pictures/portraits" });
    this.recursive = h("input", { type: "checkbox", checked: true });
    this.into = setInput("Also add to set", { placeholder: "none" });
    this.fill(
      field("Folder on this machine", this.folder),
      h("div", "dlg-opts", checkField(this.recursive, "Include subfolders"), field("Also add to set", this.into, "dlg-grow")));
    this.follow();
  }

  open() {
    this.into.value = this.state.view.set === "all" ? "" : this.state.view.set;  // a set being looked at is where new pictures are wanted
    super.open();
    this.folder.focus();
  }

  async act() {
    const folder = this.folder.value.trim();
    if (!folder) { this.folder.focus(); return false; }
    this.watching = (await datasets.startImport(this.state.name, folder, this.recursive.checked, this.into.value.trim() || "all")).id;
    await this.follow();
    return true;
  }

  /** The newest job; also one that was already running when the page opened. */
  async read() {
    let job;
    try { job = (await datasets.imports(this.state.name))[0]; } catch { return null; }
    if (!job) return null;
    if (job.state === "running") {
      this.watching = job.id;
      return {
        running: true, fraction: job.total ? job.done / job.total : 0, pill: job.total ? `${percent(job.done, job.total)}%` : "…",
        text: job.total ? `Reading ${fmtCount(job.done)} of ${fmtCount(job.total)} pictures…` : "Looking for pictures…",
      };
    }
    const watched = this.watching === job.id;
    this.watching = null;
    const ok = job.state !== "failed";
    return {
      running: false, tone: ok ? "ok" : "bad",
      text: ok ? `Last import: ${plural(job.added, "picture")} added, ${job.known} already in the dataset.` : `The last import failed: ${job.error}`,
      pill: ok ? `${job.added} added` : "Import failed",
      note: watched ? (ok ? `Import finished: ${job.added} added, ${job.known} already known.` : `Import failed: ${job.error}`) : null,
      details: ok && job.skipped?.length ? [this.skipped(job.skipped)] : [],
    };
  }

  skipped(files) {
    return h("details", "imp-skipped", h("summary", { text: `${plural(files.length, "file")} skipped` }),
      ...files.slice(0, SHOWN_SKIPPED).map(([path, why]) => h("div", "imp-skip text-dim", h("code", { text: path.split("/").pop() }), ` — ${why}`)));
  }
}
