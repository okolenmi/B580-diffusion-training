/* lib/popover.js -- a small panel beside the button that asks for it. The browser's own popover opens it, and puts it away on a
   click elsewhere or Esc; this class places it beside its button and says on the button whether it is open. */

import { h } from "./dom.js";

const GAP = 6;
const EDGE = 8;

let made = 0;

export class Popover {
  /** Put `el` (button and panel) where the button should be; fill `panel`.
   *  @param {HTMLElement} button  @param {{className?: string, up?: boolean}} [how]  `up`: open above the button when there is room. */
  constructor(button, { className = "", up = false } = {}) {
    this.button = button;
    this.up = up;
    this.panel = h("div", { class: `pop ${className}`.trim(), popover: "auto", id: `pop-${++made}` });
    button.popoverTargetElement = this.panel;
    button.setAttribute("aria-expanded", "false");
    this.panel.addEventListener("toggle", (e) => this.toggled(e.newState === "open"));
    this.el = h("span", "pop-wrap", button, this.panel);
  }

  close() {
    if (this.panel.matches(":popover-open")) this.panel.hidePopover();
  }

  toggled(open) {
    this.button.setAttribute("aria-expanded", String(open));
    if (open) this.place();
    this.panel.classList.toggle("placed", open);
  }

  /** Right edges aligned, inside the window; on the other side of the button when the wanted one has no room. */
  place() {
    const at = this.button.getBoundingClientRect();
    const { offsetWidth: width, offsetHeight: height } = this.panel;
    const below = at.bottom + GAP;
    const above = at.top - GAP - height;
    const fitsBelow = below + height <= window.innerHeight - EDGE;
    const top = above >= EDGE && (this.up || !fitsBelow) ? above : below;
    this.panel.style.left = `${Math.max(EDGE, Math.min(at.right - width, window.innerWidth - width - EDGE))}px`;
    this.panel.style.top = `${top}px`;
  }
}
