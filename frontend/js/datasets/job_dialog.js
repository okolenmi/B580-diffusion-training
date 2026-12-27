/* datasets/job_dialog.js -- a form whose action is a job the server does in the background. The dialog follows the job
   with a progress bar; a pill in the page header keeps showing it after the dialog is closed, then says how it ended until
   it is clicked or a while has passed.

   A kind says what it knows about its job in `read()`: null when there is none, else
   {running: true, text, fraction, pill} while it runs and
   {running: false, text, tone, pill, note, details} once it has ended. `note` is what the page's console is told; it is
   null for a job that ended before this page was watching, which is only shown in the dialog. */

import { h } from "../lib/dom.js";
import { FormDialog } from "./form_dialog.js";
import { icon } from "../lib/icons.js";
import { Meter } from "../lib/meter.js";
import { Delayed } from "../lib/delayed.js";

const POLL_MS = 900;
const RESULT_MS = 20000;

export class JobDialog extends FormDialog {
  /**
   * @param {import("./library_state.js").LibraryState} state
   * @param {{title: string, intro: string, action: string, glyph: string, pillTitle: string}} texts
   */
  constructor(state, { pillTitle, ...texts }) {
    super(texts);
    this.state = state;
    this.nextRead = new Delayed(() => this.follow(), POLL_MS);
    this.fade = new Delayed(() => this.clearPill(), RESULT_MS);
    this.meter = new Meter(0, { goal: true });
    this.meter.el.hidden = true;
    this.details = h("div", "dlg-details");
    this.pill = h("button", { type: "button", class: "job-pill", hidden: true, title: pillTitle, onclick: () => { this.pill.hidden = true; this.open(); } });
    // what is running or has just ended stays in view
    this.el.addEventListener("close", () => { this.pill.hidden = !this.pill.firstChild; });
  }

  report() { return [this.meter.el, this.status, this.details]; }

  /** @returns {Promise<object|null>} */
  async read() { return null; }

  /** Read the job and draw it, again and again until it ends. */
  async follow() {
    this.nextRead.cancel();
    const job = await this.read();
    if (!job) { this.start.disabled = false; return; }
    this.start.disabled = job.running;
    this.meter.el.hidden = !job.running;
    if (!job.running) return this.finish(job);
    this.fade.cancel();
    this.progress(job);
    this.nextRead.restart();
  }

  progress({ text, fraction, pill }) {
    this.say(text);
    this.meter.set(fraction);
    this.showPill("", this.glyph, pill);
  }

  finish({ text, tone, pill, note, details = [] }) {
    this.say(text, tone);
    this.details.replaceChildren(...details);
    if (!note) return this.clearPill();
    const ok = tone === "ok";
    this.showPill(ok ? "ok" : "bad", ok ? "check" : "x", pill);
    this.fade.restart();
    this.state.note(note, ok ? "success" : "error");
    this.state.refresh();
  }

  showPill(tone, glyph, label) {
    this.pill.className = `job-pill ${tone}`.trim();
    this.pill.replaceChildren(icon(glyph, 13), label);
    this.pill.hidden = this.isOpen;
  }

  clearPill() {
    this.pill.replaceChildren();
    this.pill.hidden = true;
  }
}
