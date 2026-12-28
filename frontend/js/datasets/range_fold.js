/* datasets/range_fold.js -- the noise range of the selected images, folded away until it is wanted: most datasets never give an
   image one. The fold's title says what is set, and it opens by itself on images that have a range. */

import { h } from "../lib/dom.js";
import { RangeControl } from "./range_control.js";

export class RangeFold {
  /** @param {ConstructorParameters<typeof RangeControl>[0]} options */
  constructor(options) {
    this.control = new RangeControl({ ...options, onApply: (range) => { this.name(range); options.onApply(range); } });
    this.title = h("summary", "ip-label");
    this.el = h("details", "ip-fold", this.title, this.control.root);
  }

  /** Another selection: open or closed by what it has. */
  show(range) {
    this.el.open = Boolean(range);
    this.set(range);
  }

  /** Fresh values of the same selection: the fold stays as the person left it. */
  set(range) {
    this.control.set(range);
    this.name(range);
  }

  name(range) {
    this.title.textContent = range ? `Noise range · ${Math.round(range[0] * 100)}–${Math.round(range[1] * 100)}% clean` : "Noise range · whole scale";
  }
}
