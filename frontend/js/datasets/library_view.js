/* datasets/library_view.js -- one dataset as a workbench: a toolbar and set tabs over the image mosaic, the selection's actions
   under it, an inspector beside it, and in the page header what is done to the dataset as a whole. This class only assembles the
   parts and answers the few requests that span them. */

import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { datasets } from "./client.js";
import { Lightbox } from "./dialogs.js";
import { CaptionDialog } from "./caption_dialog.js";
import { ExportDialog } from "./export_dialog.js";
import { ImportDialog } from "./import_dialog.js";
import { FilesDialog } from "./files_dialog.js";
import { deleteDataset } from "./delete_dataset.js";
import { icon } from "../lib/icons.js";
import { Inspector } from "./inspector.js";
import { LibraryState } from "./library_state.js";
import { Mosaic } from "./mosaic.js";
import { SelectionBar } from "./selection_bar.js";
import { SetTabs } from "./set_tabs.js";
import { Toolbar } from "./toolbar.js";
import { fmtBytes, plural } from "../lib/format.js";
import { confirmDialog } from "../lib/dialog.js";
import { Menu } from "../lib/menu.js";
import { SET_LIST_ID } from "./fields.js";

export class LibraryView {
  /** @param {HTMLElement} root  @param {{name: string, note: Function, sub: HTMLElement, actions: HTMLElement}} page */
  constructor(root, { name, note, sub, actions }) {
    this.state = new LibraryState(name, note);
    this.sub = sub;
    const lightbox = new Lightbox({ name, url: (id) => datasets.imageUrl(name, id), channel: () => this.state.channel });
    this.importer = new ImportDialog(this.state);
    this.captioner = new CaptionDialog(this.state);
    this.exporter = new ExportDialog(this.state);
    this.files = new FilesDialog(this.state);
    const hooks = {
      lightbox, onRemove: () => this.removeSelected(), onImport: () => this.importer.open(),
      onCaption: (ask) => this.captioner.open(ask), onExport: (ask) => this.exporter.open(ask),
    };

    const toolbarRoot = h("div", { class: "ds-toolbar" });
    const setsRoot = h("div", { class: "settabs", role: "tablist", "aria-label": "Sets", hidden: true });
    const stage = h("div", { class: "ds-stage" });
    const barRoot = h("div", { class: "selbar", role: "toolbar", "aria-label": "Selected images" });
    const inspectorRoot = h("aside", { class: "ds-inspector", "aria-label": "Inspector" });
    const setList = h("datalist", { id: SET_LIST_ID });
    root.append(h("div", { class: "ds-work" }, h("div", { class: "ds-main" }, toolbarRoot, setsRoot, stage, barRoot), inspectorRoot), setList);

    this.mosaic = new Mosaic(stage, this.state, hooks);
    this.toolbar = new Toolbar(toolbarRoot, this.state, this.mosaic);
    this.tabs = new SetTabs(setsRoot, this.state);
    this.selectionBar = new SelectionBar(barRoot, this.state, hooks);
    this.inspector = new Inspector(inspectorRoot, this.state, hooks);
    this.header(actions);
    this.state.addEventListener("summary", () => this.drawSub());
    this.state.addEventListener("summary", () => setList.replaceChildren(...this.state.setNames().map((n) => h("option", { value: n }))));
    this.state.start().then(() => this.mosaic.scroller.focus({ preventScroll: true }), (err) => this.fail(err));
  }

  header(actions) {
    const more = new Menu(h("button", { type: "button", class: "btn btn-secondary btn-small", title: "More actions", "aria-label": "More actions" }, icon("more", 16)), () => [
      { label: "Export for kohya…", glyph: "layers", onPick: () => this.exporter.open() },
      { label: "Files and caches…", glyph: "database", onPick: () => this.files.open() },
      { label: "Delete dataset…", glyph: "trash", danger: true, onPick: () => this.deleteAll() },
    ]);
    actions.append(this.importer.pill, this.captioner.pill,
      h("button", { class: "btn btn-secondary btn-small", onclick: () => this.captioner.open() }, icon("sparkle", 14), "Caption images…"),
      h("button", { class: "btn btn-start btn-small", onclick: () => this.importer.open() }, icon("import", 14), "Import images"),
      more.el);
  }

  drawSub() {
    const me = this.state.summary;
    const sets = Object.keys(me.sets).length - 1;
    this.sub.textContent = [plural(me.images, "image"), fmtBytes(me.bytes), sets ? plural(sets, "set") : ""].filter(Boolean).join(" · ");
  }

  fail(err) {
    this.state.note(errText(err), "error");
    this.mosaic.empty.hidden = false;
    this.mosaic.empty.replaceChildren(h("h3", { text: "This dataset could not be opened" }), h("p", { class: "text-dim", text: errText(err) }),
      h("a", { class: "btn btn-secondary", href: "/datasets", text: "Back to datasets" }));
  }

  async deleteAll() {
    if (this.state.summary && await deleteDataset(this.state.summary, this.state.note)) location.href = "/datasets";
  }

  async removeSelected() {
    const ids = this.state.selection.list();
    if (!ids.length) return;
    const ok = await confirmDialog({
      title: `Remove ${plural(ids.length, "image")} from the dataset?`,
      text: "Their captions and set memberships are deleted. The picture files on disk are not touched, and importing the folder again brings them back (without these captions).",
      ok: "Remove",
    });
    if (ok) await this.state.removeImages(ids);
  }
}
