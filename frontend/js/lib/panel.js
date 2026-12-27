/* lib/panel.js -- the titled block and the "name: value" line that the start and settings pages are made of (pages.css). */

import { h } from "./dom.js";

/** @param {{title: string, desc?: string|null, id?: string|null, aside?: Node|null, body: any, foot?: any}} options  `aside` sits beside the title. */
export function panel({ title, desc = null, id = null, aside = null, body, foot = null }) {
  return h("section", { class: "panel", id },
    h("div", { class: "panel-head" }, h("div", {}, h("div", { class: "panel-title" }, title), desc ? h("div", { class: "panel-desc" }, desc) : null), aside),
    h("div", { class: "panel-body" }, body),
    foot ? h("div", { class: "panel-foot" }, foot) : null);
}

/** One line of a `.kv` list. */
export const kvRow = (key, value, { action = null, note = null } = {}) => h("div", { class: "kv-row" },
  h("span", { class: "kv-key" }, key), h("span", { class: "kv-value" }, value),
  action ? h("span", {}, action) : null, note ? h("span", { class: "kv-note" }, note) : null);
