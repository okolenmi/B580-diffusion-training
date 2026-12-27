// @ts-check
/* ---------------------------------------------------------------------------
   lib/dom.js -- the two element helpers every view had its own copy of.

   `el` is one line, in six files, and was six chances to spell it
   differently. The message-box helper was two lines copied four times
   under three names (`showError` twice, `showState` once), and one view
   forgetting `hidden = false` would leave a stale error on screen after
   the user fixed the problem.

   Both take elements rather than ids where they can, so the caller
   decides what "this error box" means.
   --------------------------------------------------------------------------- */

import { markParts } from "./search.js";

/**
 * @param {string} id
 * @returns {HTMLElement}
 */
export function el(id) {
  const node = document.getElementById(id);
  // A null here would fail later, at the point of use, with a message
  // about whatever property was being set. Saying so at the boundary is
  // both truer and cheaper to debug.
  if (node === null) throw new Error(`no element with id "${id}"`);
  return node;
}

/**
 * Show or clear a message box. An empty message hides the box, so the
 * call site does not have to remember to hide it -- which is the part
 * that was being forgotten, and a stale error left on screen after the
 * user fixed the problem reads as "still broken".
 *
 * Takes an id or an element. Both spellings were in use (config.js passed
 * an element, datasets.js an id, and `showState` in datasets.js was a
 * third copy of this body under another name), and consolidating meant
 * choosing. Accepting both keeps 35 call sites readable -- the ids are
 * literal strings next to the markup they name -- while leaving one
 * definition of the behaviour.
 *
 * @param {HTMLElement|string} target
 * @param {string} message  "" clears
 */
export function showMessage(target, message) {
  const box = typeof target === "string" ? el(target) : target;
  box.textContent = message || "";
  box.hidden = !message;
}
/**
 * Build an element: `h("div", "card")`, `h("span", "name", text)`, `h("button", {class: "btn", text: "Go", onclick: fn}, ...children)`.
 * A string in the attributes' place is the class. An attribute that is null or undefined is left out. Text only ever goes in through
 * `text` or text nodes, never innerHTML, because captions and paths are arbitrary.
 * @param {string} tag
 * @param {Record<string, any> | string} [attrs]
 * @param {...any} children
 * @returns {HTMLElement}
 */
export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  if (typeof attrs === "string") attrs = { class: attrs };
  attrs ||= {};
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node && typeof value !== "string") /** @type {any} */ (node)[key] = value;
    else if (value !== false) node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(3)) if (child != null && child !== false && child !== "") node.append(child);
  return node;
}

/**
 * An SVG element with these attributes: `h()` for the drawing namespace, where an element only takes attributes.
 * @param {string} tag
 * @param {Record<string, any>} [attrs]
 * @param {...any} children
 * @returns {SVGElement}
 */
export function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) if (value !== undefined && value !== null) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

/** A button that shows only a glyph; `title` says what it does, to a pointer and to a screen reader. */
export function iconButton(glyph, title, attrs = {}) {
  return h("button", { type: "button", title, "aria-label": title, text: glyph, ...attrs });
}

/**
 * `text` as nodes with every occurrence of `words` (lower case) inside a `<mark>`; plain strings elsewhere.
 * @param {string} text
 * @param {string[]} words
 * @param {string} [className]
 * @returns {(string|HTMLElement)[]}
 */
export function highlighted(text, words, className = "") {
  return markParts(text, words).map((part) => (part.hit ? h("mark", { class: className, text: part.text }) : part.text));
}

/* Replace what the root holds with these children, skipping nullish ones. Replacing, not appending: the install screen
   redraws every second while pip runs. `Node.append` also
   renders a null argument as the text "null", and several pieces of the screens are conditional, so the skipping has to
   happen here rather than being remembered at each call site. */
export function mount(root, ...children) {
  root.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
}
