/* datasets/range_control.js -- the noise range of images: the part of the noise scale a run lets them teach, 0 pure noise to
   100 a clean picture. Two thumbs on one track; the whole scale means "no range". Used by the one-image inspector (saves
   when a thumb is released) and the bulk inspector (applies on the button, like the caption edit next to it). */

import { h } from "../lib/dom.js";

const SCALE = 100;
const STEP = 5;

export class RangeControl {
  /** @param {{onApply: (range: [number, number] | null) => void, button?: string}} options
   *  `button` set: changes wait for a button with that label instead of applying on release. */
  constructor({ onApply, button = "" }) {
    this.onApply = onApply;
    this.low = h("input", { type: "range", min: 0, max: SCALE, step: STEP, value: 0, "aria-label": "Noise range from" });
    this.high = h("input", { type: "range", min: 0, max: SCALE, step: STEP, value: SCALE, "aria-label": "Noise range to" });
    this.fill = h("i", { class: "rc-fill" });
    this.read = h("span", { class: "rc-read" });
    this.resetBtn = h("button", { class: "link", text: "Whole scale", onclick: () => { this.set(null); this.commit(); } });
    this.applyBtn = button ? h("button", { class: "btn btn-secondary btn-small", text: button, onclick: () => this.commit() }) : null;
    this.root = h("div", { class: "rc" },
      h("div", { class: "rc-track" }, h("i", { class: "rc-rail" }), this.fill, this.low, this.high),
      h("div", { class: "rc-scale text-dim" }, h("span", { text: "noise" }), h("span", { text: "clean" })),
      h("div", { class: "rc-foot" }, this.read, this.resetBtn, ...(this.applyBtn ? [this.applyBtn] : [])));
    this.low.addEventListener("input", () => this.moved(this.low));
    this.high.addEventListener("input", () => this.moved(this.high));
    for (const input of [this.low, this.high]) input.addEventListener("change", () => { if (!this.applyBtn) this.commit(); });
  }

  /** Show a range ([low, high] in 0..1) or none (null = the whole scale). */
  set(range) {
    this.low.value = range ? Math.round(range[0] * SCALE) : 0;
    this.high.value = range ? Math.round(range[1] * SCALE) : SCALE;
    this.paint();
  }

  /** The range as the API takes it; null when it is the whole scale. */
  value() {
    const [low, high] = [Number(this.low.value), Number(this.high.value)];
    return low <= 0 && high >= SCALE ? null : [low / SCALE, high / SCALE];
  }

  /** A thumb never passes the other one: the range keeps at least one step. */
  moved(thumb) {
    const low = Number(this.low.value);
    const high = Number(this.high.value);
    if (low > high - STEP) {
      if (thumb === this.low) this.low.value = high - STEP; else this.high.value = low + STEP;
    }
    this.paint();
  }

  paint() {
    const [low, high] = [Number(this.low.value), Number(this.high.value)];
    this.fill.style.left = `${low}%`;
    this.fill.style.width = `${high - low}%`;
    const whole = this.value() === null;
    this.read.textContent = whole ? "Whole scale" : `${low}–${high}% clean`;
    this.resetBtn.hidden = whole;
  }

  commit() {
    this.onApply(this.value());
  }
}
