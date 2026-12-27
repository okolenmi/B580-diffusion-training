/* datasets/meter.js -- a thin progress bar, green once everything is done. */

import { h } from "../lib/dom.js";

export class Meter {
  constructor(fraction = 0) {
    this.fill = h("i", "meter-fill");
    this.el = h("div", "meter", this.fill);
    this.set(fraction);
  }

  /** @param {number} fraction  0..1 */
  set(fraction) {
    const part = Math.min(Math.max(fraction || 0, 0), 1);
    this.fill.style.width = `${Math.round(100 * part)}%`;
    this.el.classList.toggle("full", part === 1);
  }
}
