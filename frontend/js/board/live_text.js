/* ---------------------------------------------------------------------------
   board/live_text.js -- a block of text a node keeps rewriting (a status line, a log) that can still be read and copied while it changes:
   an update that arrives while the reader has some of it selected waits until the selection is let go (rewriting the text would drop it),
   and a Copy button puts the newest text on the clipboard. The text reaches the DOM through textContent only.
   --------------------------------------------------------------------------- */

/** Copies `text`; the clipboard API needs a secure page, so a hidden textarea is the fallback. Resolves to whether it worked. */
export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.cssText = "position:fixed;opacity:0;pointer-events:none";
    document.body.append(area);
    area.select();
    let done = false;
    try { done = document.execCommand("copy"); } catch { /* refused */ }
    area.remove();
    return done;
  }
}

/**
 * @param {string} className  class of the text element (it keeps the look the display had)
 * @param {string} initial
 * @returns {{el: HTMLElement, text: HTMLElement, set(value: string): void, value(): string, destroy(): void}}
 */
export function liveText(className, initial = "—") {
  const el = document.createElement("div");
  el.className = "bd-copyable";
  const text = document.createElement("div");
  text.className = className;
  text.textContent = initial;
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "bd-copy";
  copy.textContent = "Copy";
  copy.title = "Copy this text";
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
