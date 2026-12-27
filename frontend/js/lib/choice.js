/* One of several: segmented switches and tab strips. Whatever a page makes them look like, the chosen button carries the class
   "active" and the state a screen reader needs (aria-selected on a tab, aria-pressed on a switch). */

import { h } from "./dom.js";

/** Mark the chosen button(s) of a group. `isChosen(button)` decides, so markup written in a page works too. */
export function markChoice(buttons, isChosen) {
  for (const button of buttons) {
    const on = !!isChosen(button);
    button.classList.toggle("active", on);
    button.setAttribute(button.getAttribute("role") === "tab" ? "aria-selected" : "aria-pressed", String(on));
  }
}

/**
 * The buttons of one group, the chosen one marked. Each carries its option's id as `data-id`.
 * @param {{id: string, label: any, title?: string}[]} options  `label` is text, a node or a list of them
 * @param {{itemClass: string, onPick: (id: string) => void, chosen?: string|null, tabs?: boolean}} how
 * @returns {HTMLElement[]}
 */
export function choiceButtons(options, { itemClass, onPick, chosen = null, tabs = false }) {
  const buttons = options.map((option) => h("button",
    { type: "button", class: itemClass, role: tabs ? "tab" : null, title: option.title, "data-id": option.id, onclick: () => onPick(option.id) },
    option.label));
  markChoice(buttons, (button) => button.getAttribute("data-id") === chosen);
  return buttons;
}

/** A group that stays on the page: its box, and marking another option as chosen. Picking one does not mark it: the owner of
 *  the value calls `select`, so a refused or cancelled change never shows as made. */
export class Choice {
  /**
   * @param {{id: string, label: any, title?: string}[]} options
   * @param {{className: string, itemClass: string, label: string, onPick: (id: string) => void, chosen?: string|null, tabs?: boolean}} how
   */
  constructor(options, { className, label, ...how }) {
    this.buttons = choiceButtons(options, how);
    this.el = h("div", { class: className, role: how.tabs ? "tablist" : "group", "aria-label": label }, ...this.buttons);
  }

  button(id) {
    return this.buttons.find((button) => button.getAttribute("data-id") === id);
  }

  select(id) {
    markChoice(this.buttons, (button) => button.getAttribute("data-id") === id);
  }
}
