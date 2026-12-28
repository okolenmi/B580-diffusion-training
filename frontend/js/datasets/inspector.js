/* datasets/inspector.js -- the panel beside the mosaic. It shows what the selection is about: the dataset when nothing is
   selected, one image's editor, or the bulk editor for several. */

import { h } from "../lib/dom.js";
import { BatchPanel } from "./batch_panel.js";
import { ImagePanel } from "./image_panel.js";
import { OverviewPanel } from "./overview_panel.js";

export class Inspector {
  /** @param {import("./library_state.js").LibraryState} state
   *  @param {{lightbox: import("./dialogs.js").Lightbox, onCaption: (ask: object) => void}} hooks */
  constructor(root, state, hooks) {
    this.state = state;
    this.imageRoot = h("div", { class: "ins-pane" });
    this.batchRoot = h("div", { class: "ins-pane" });
    this.overviewRoot = h("div", { class: "ins-pane" });
    this.image = new ImagePanel(this.imageRoot, state, hooks);
    this.batch = new BatchPanel(this.batchRoot, state);
    this.overview = new OverviewPanel(this.overviewRoot, state, hooks);
    root.append(h("div", { class: "ins-body" }, this.imageRoot, this.batchRoot, this.overviewRoot));
    state.addEventListener("selection", () => this.draw());
    state.addEventListener("items", () => { if (this.state.selection.size === 1) this.image.sync(); });
    this.draw();
  }

  draw() {
    const { selection } = this.state;
    this.imageRoot.hidden = selection.size !== 1;
    this.batchRoot.hidden = selection.size < 2;
    this.overviewRoot.hidden = selection.size > 0;
    if (!selection.size) return this.overview.show();
    this.overview.hide();
    const one = selection.single && this.state.find(selection.single);
    if (one) this.image.show(one);
    else if (selection.size > 1) this.batch.show();
  }
}
