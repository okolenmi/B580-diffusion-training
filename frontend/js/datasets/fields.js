/* datasets/fields.js -- the small form pieces the dataset page repeats. */

import { h } from "../lib/dom.js";

/** The id of the list of set names the inspector keeps filled; inputs that take a set name offer it. */
export const SET_LIST_ID = "ds-set-names";

export const field = (label, control, className = "") => h("label", { class: `field ${className}`.trim() }, h("span", { text: label }), control);

/** A titled block of a side panel or a dialog. */
export const section = (title, ...children) => h("section", { class: "ov-section" }, h("h3", { class: "ov-title", text: title }), ...children);

export const checkField = (control, label) => h("label", { class: "check" }, control, label);

/** A line of text that names something on disk or in the dataset: never spell-checked or auto-filled. */
export const textInput = (label, { placeholder = "", value = "" } = {}) =>
  h("input", { type: "text", placeholder, value, spellcheck: false, autocomplete: "off", "aria-label": label });

/** A set name, with the existing ones offered. `onEnter(name)` is called with what was typed, and the box is emptied. */
export function setInput(label, { placeholder = "", value = "", onEnter = null } = {}) {
  const input = textInput(label, { placeholder, value });
  input.setAttribute("list", SET_LIST_ID);
  if (onEnter) {
    input.addEventListener("keydown", (e) => {
      const name = input.value.trim();
      if (e.key !== "Enter" || !name) return;
      input.value = "";
      onEnter(name);
    });
  }
  return input;
}
