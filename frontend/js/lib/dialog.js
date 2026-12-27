/* The page's modal dialogs: one frame (a titled body over a row of buttons) and the two questions that are asked in it. */

import { h } from "./dom.js";

export class Dialog {
  /** @param {string} title  @param {{small?: boolean}} [opts] */
  constructor(title, { small = false } = {}) {
    this.title = h("h2", "dlg-title", title);
    this.body = h("div", "dlg-body", this.title);
    this.buttons = h("div", "dlg-foot", h("span", "dlg-gap"));
    this.el = h("dialog", small ? "dlg dlg-small" : "dlg", this.body, this.buttons);
    document.body.append(this.el);
  }

  get isOpen() { return this.el.open; }

  open() {
    if (!this.el.open) this.el.showModal();
  }

  close() { this.el.close(); }

  /** A button that only closes the dialog. */
  closeButton(label = "Close") {
    return h("button", { type: "button", class: "btn btn-secondary", text: label, onclick: () => this.close() });
  }
}

/** Ask one question and take the dialog away: resolves with what `answer()` returns on OK, else with `refused`. */
function ask({ title, content, ok, kind, answer, refused, focus }) {
  return new Promise((resolve) => {
    const dialog = new Dialog(title, { small: true });
    const settle = (value) => { dialog.close(); dialog.el.remove(); resolve(value); };
    const cancel = h("button", { type: "button", class: "btn btn-secondary", text: "Cancel", onclick: () => settle(refused) });
    const accept = h("button", { type: "button", class: `btn ${kind}`, text: ok, onclick: () => settle(answer()) });
    dialog.body.append(...content);
    dialog.buttons.append(cancel, accept);
    dialog.el.addEventListener("cancel", (event) => { event.preventDefault(); settle(refused); });
    dialog.el.addEventListener("keydown", (event) => { if (event.key === "Enter" && event.target.tagName === "INPUT") settle(answer()); });
    dialog.open();
    (focus || cancel).focus();
  });
}

/** Ask before something that cannot be undone. Resolves true on confirm. */
export function confirmDialog({ title, text = "", ok = "Delete", danger = true }) {
  return ask({ title, content: text ? [h("p", "dlg-text", text)] : [], ok, kind: danger ? "btn-danger" : "btn-start", answer: () => true, refused: false });
}

/** Ask for one line of text. Resolves with it, or null when the person cancels. */
export function promptDialog({ title, value = "", ok = "Save" }) {
  const input = h("input", { type: "text", class: "cfg-input", "aria-label": title });
  input.value = value;
  return ask({ title, content: [input], ok, kind: "btn-start", answer: () => input.value, refused: null, focus: input });
}
