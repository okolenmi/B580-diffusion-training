/* ---------------------------------------------------------------------------
   board/live_text.js -- a block of text a node keeps rewriting (a status line, a log) that can still be read and copied while it changes:
   an update that arrives while the reader has some of it selected waits until the selection is let go (rewriting the text would drop it),
   and a Copy button puts the newest text on the clipboard. The text reaches the DOM through textContent only.
   --------------------------------------------------------------------------- */

import { h } from "../lib/dom.js";
import { copyText } from "../lib/export.js";

/**
 * @param {string} className  class of the text element (it keeps the look the display had)
 * @param {string} initial
 * @returns {{el: HTMLElement, text: HTMLElement, set(value: string): void, value(): string, destroy(): void}}
 */
export function liveText(className, initial = "—") {
  const text = h("div", className, initial);
  const copy = h("button", { type: "button", class: "bd-copy", text: "Copy", title: "Copy this text" });
  const el = h("div", "bd-copyable");
  el.append(text, copy);

  let shown = initial;
  let waiting = null; // the newest text that came while the reader held a selection

  const held = () => {
    const selection = document.getSelection();
    return !!selection && !selection.isCollapsed && selection.rangeCount > 0 && text.contains(selection.anchorNode);
  };
  const set = (value) => {
    if (value === shown) { waiting = null; return; }
    if (held()) { waiting = value; return; }
    waiting = null;
    shown = value;
    text.textContent = value;
  };
  const release = () => {
    if (waiting !== null && !held()) set(waiting);
  };
  document.addEventListener("selectionchange", release);

  let flash = 0;
  copy.addEventListener("click", async () => {
    const ok = await copyText(waiting ?? shown);
    copy.textContent = ok ? "Copied" : "Not copied";
    clearTimeout(flash);
    flash = setTimeout(() => { copy.textContent = "Copy"; }, 1200);
  });

  return {
    el, text, set,
    value: () => waiting ?? shown,
    destroy() { document.removeEventListener("selectionchange", release); clearTimeout(flash); },
  };
}
