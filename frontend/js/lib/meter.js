/* lib/meter.js -- a thin horizontal bar showing how much of something there is. Its size and track colour come from the page's CSS
   (`--meter-h`, `--meter-track`). */

import { h } from "./dom.js";

export class Meter {
  /**
   * @param {number} fraction  0..1
   * @param {{goal?: boolean, color?: string}} options  `goal`: the bar runs toward something and turns green on reaching it.
   */
  constructor(fraction = 0, { goal = false, color = "" } = {}) {
    this.goal = goal;
    this.fill = h("i", "meter-fill");
    if (color) this.fill.style.background = color;
    this.el = h("div", "meter", this.fill);
    this.set(fraction);
  }

  /** @param {boolean} [done]  Show it as finished; a `goal` bar works this out from the fraction. */
  set(fraction, done = this.goal && fraction >= 1) {
    const part = Math.min(Math.max(fraction || 0, 0), 1);
    this.fill.style.width = `${Math.round(1000 * part) / 10}%`;
    this.el.classList.toggle("done", done);
  }
}
