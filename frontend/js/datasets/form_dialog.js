/* datasets/form_dialog.js -- a dialog that asks for a few answers and then does one thing: an explanation, the fields, a
   line that says how it went, and Close beside the action button. Enter in a field does the action too. */

import { h } from "../lib/dom.js";
import { Dialog } from "../lib/dialog.js";
import { errText } from "../lib/errors.js";
import { icon } from "../lib/icons.js";

export class FormDialog extends Dialog {
  /** @param {{title: string, intro: string, action: string, glyph: string}} texts  `glyph` names the action's icon. */
  constructor({ title, intro, action, glyph }) {
    super(title);
    this.glyph = glyph;
    this.status = h("div", "dlg-status");
    this.start = h("button", { type: "button", class: "btn btn-start", onclick: () => this.submit() }, icon(glyph), action);
    this.body.append(h("p", "text-dim dlg-text", intro));
    this.body.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.tagName === "INPUT") this.submit(); });
    this.buttons.append(this.closeButton(), this.start);
  }

  /** Put the fields in, above whatever reports the outcome. */
  fill(...fields) {
    this.body.append(...fields, ...this.report());
  }

  report() { return [this.status]; }

  say(text, tone = "") {
    this.status.className = `dlg-status ${tone}`.trim();
    this.status.textContent = text;
  }

  /** The action button is off while the action runs; a failure is shown in the status line. */
  async submit() {
    if (this.start.disabled) return;
    this.start.disabled = true;
    try {
      if (!(await this.act())) this.start.disabled = false;
    } catch (err) {
      this.say(errText(err), "bad");
      this.start.disabled = false;
    }
  }

  /** What the dialog does; each kind overrides it. True when the work goes on in the background and the button stays off.
   *  @returns {Promise<boolean>} */
  async act() { return false; }
}
