/* datasets/caption_dialog.js -- caption the open dataset with the tagger and the describer. The server writes the graph (the
   `caption-dataset` starter) and runs it like any run, so memory admission, Stop and the console work as they do there; this fills in
   the form, follows the run, and keeps a pill in the page header like the import's. Only images without that caption are captioned
   (unless "Replace" is on), so a stopped run is continued by running it again. */

import { api } from "../api.js";
import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { icon } from "./icons.js";
import { TaskProgress, describe } from "../lib/task_progress.js";

const FORM_KEY = "ds.caption.form.v1";
const RUN_KEY = "ds.caption.run.v1";
const POLL_MS = 1500;
const RESULT_MS = 20000;
const ACTIVE = new Set(["planned", "queued", "running"]);
const STEP_NAMES = { DatasetLibraryNode: "Reading the dataset", AutoTagNode: "Tagging", AutoDescribeNode: "Describing" };
const STYLES = ["descriptive", "casual", "sd_prompt", "booru_tags"];

const stored = (key) => { try { return JSON.parse(localStorage.getItem(key)) || {}; } catch { return {}; } };
const store = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* a convenience only */ } };

export class CaptionDialog {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state) {
    this.state = state;
    this.timer = null;
    this.fading = null;
    this.runId = null;
    const saved = stored(FORM_KEY);
    const text = (value, placeholder, label) => h("input", { type: "text", value: value ?? "", placeholder, spellcheck: false, autocomplete: "off", "aria-label": label });
    this.tagsOn = h("input", { type: "checkbox", checked: saved.tagsOn ?? true });
    this.tagsFolder = text(saved.tagsFolder, "Folder with the tagger model (.onnx) and selected_tags.csv", "Tagger folder");
    this.threshold = h("input", { type: "number", min: 0, max: 1, step: 0.01, value: saved.threshold ?? 0.4, "aria-label": "Tag threshold" });
    this.descOn = h("input", { type: "checkbox", checked: saved.descOn ?? true });
    this.descFolder = text(saved.descFolder, "Folder of the downloaded JoyCaption model", "Describer folder");
    this.style = h("select", { "aria-label": "Description style" }, ...STYLES.map((s) => h("option", { value: s, text: s, selected: s === (saved.style ?? "descriptive") })));
    this.set = h("input", { type: "text", list: "ds-set-names", spellcheck: false, "aria-label": "Set" });
    this.limit = h("input", { type: "number", min: 0, step: 1, value: saved.limit ?? 0, "aria-label": "Limit" });
    this.replace = h("input", { type: "checkbox", checked: saved.replace ?? false });
    this.start = h("button", { class: "btn btn-start", onclick: () => this.begin() }, icon("sparkle"), "Caption");
    this.stop = h("button", { class: "btn btn-secondary", text: "Stop", hidden: true, onclick: () => this.halt() });
    this.fill = h("i", { class: "meter-fill" });
    this.meter = h("div", { class: "meter", hidden: true }, this.fill);
    this.status = h("div", { class: "imp-status" });
    this.details = h("div", { class: "cap-details" });
    const field = (label, input) => h("label", { class: "field" }, h("span", { text: label }), input);
    this.dialog = h("dialog", { class: "dlg" },
      h("div", { class: "dlg-body" },
        h("h2", { class: "dlg-title", text: "Caption images" }),
        h("p", { class: "text-dim dlg-text", text: "Each step fills its own caption channel (tags, desc) and only for images that have none, so a stopped run continues when started again. Models are read from folders on this machine; they load one after the other." }),
        h("div", { class: "cap-step" }, h("label", { class: "check" }, this.tagsOn, "Tags"), this.tagsFolder, field("Threshold", this.threshold)),
        h("div", { class: "cap-step" }, h("label", { class: "check" }, this.descOn, "Description"), this.descFolder, field("Style", this.style)),
        h("div", { class: "imp-opts" }, field("Set", this.set), field("Limit (0 = all)", this.limit), h("label", { class: "check" }, this.replace, "Replace existing captions")),
        this.meter, this.status, this.details),
      h("div", { class: "dlg-foot" }, h("span", { class: "dlg-gap" }), this.stop, h("button", { class: "btn btn-secondary", text: "Close", onclick: () => this.dialog.close() }), this.start));
    this.pill = h("button", { class: "imp-pill", hidden: true, title: "Show the captioning", onclick: () => { this.pill.hidden = true; this.open(); } });
    this.dialog.addEventListener("close", () => { this.pill.hidden = !this.pill.firstChild; });  // what is running or just ended stays in view
    document.body.append(this.dialog);
    const last = stored(RUN_KEY);
    if (last.dataset === state.name && last.id) this.follow(last.id);
  }

  open() {
    this.set.value = this.state.view.set === "all" ? "" : this.state.view.set;
    this.set.placeholder = "all images";
    if (!this.dialog.open) this.dialog.showModal();
  }

  values() {
    return {
      dataset: this.state.name, set: this.set.value.trim() || "all",
      tags_folder: this.tagsOn.checked ? this.tagsFolder.value.trim() : "", describe_folder: this.descOn.checked ? this.descFolder.value.trim() : "",
      threshold: Number(this.threshold.value), style: this.style.value, limit: Math.max(0, Math.floor(Number(this.limit.value) || 0)), overwrite: this.replace.checked,
    };
  }

  async begin() {
    const values = this.values();
    if (!values.tags_folder && !values.describe_folder) {
      this.say("Tick a step and give the folder of its model.", "bad");
      return;
    }
    store(FORM_KEY, { tagsOn: this.tagsOn.checked, tagsFolder: this.tagsFolder.value.trim(), descOn: this.descOn.checked, descFolder: this.descFolder.value.trim(),
                      threshold: values.threshold, style: values.style, limit: values.limit, replace: values.overwrite });
    this.start.disabled = true;
    try {
      const built = await api("/starters/caption-dataset", { method: "POST", body: { options: values } });
      const run = await api("/graphs/run", { method: "POST", body: { graph: built, name: `Caption ${this.state.name}`, mode: "queue" } });
      store(RUN_KEY, { id: run.execution_id, dataset: this.state.name });
      this.details.replaceChildren();
      this.follow(run.execution_id);
    } catch (err) {
      this.start.disabled = false;
      this.say(errText(err), "bad");
    }
  }

  async halt() {
    this.stop.disabled = true;
    try { await api(`/graphs/executions/${this.runId}/stop`, { method: "POST" }); } catch (err) { this.say(errText(err), "bad"); }
  }

  say(text, tone = "") {
    this.status.className = `imp-status ${tone}`.trim();
    this.status.textContent = text;
  }

  /** Follow one run to its end (also one that was started before this page was opened). */
  async follow(id) {
    clearTimeout(this.timer);
    this.runId = id;
    let run;
    try { run = await api(`/graphs/executions/${id}`); } catch { store(RUN_KEY, {}); return; }
    const nodes = run.graph?.nodes ?? [];
    const finished = new Set((run.results ?? []).map((r) => r.node_id));
    const active = ACTIVE.has(run.status);
    this.start.disabled = active;
    this.stop.hidden = !active;
    this.stop.disabled = false;
    this.meter.hidden = !active;
    this.fill.style.width = `${nodes.length ? Math.round((100 * finished.size) / nodes.length) : 0}%`;
    if (active) {
      const current = nodes.find((n) => !finished.has(n.uid));
      this.current = { uid: current?.uid, label: STEP_NAMES[current?.class_name] ?? "Working", waiting: run.status !== "running", shared: nodes.length ? finished.size / nodes.length : 0 };
      this.watch(id);
      clearTimeout(this.fading);
      this.pill.className = "imp-pill";
      this.pill.hidden = this.dialog.open;
      this.draw();
      this.timer = setTimeout(() => this.follow(id), POLL_MS);
      return;
    }
    this.unwatch();
    store(RUN_KEY, {});
    this.drawResult(run);
  }

  /** The words, the bar and the pill of a run in progress, from the current step and what its node last said about how far it is. */
  draw() {
    const now = this.current;
    if (!now) return;
    const progress = this.tasks?.of(now.uid) ?? null;
    this.say(now.waiting ? "Waiting for the card to be free…" : describe(progress, now.label));
    const fraction = progress?.total ? Math.min(progress.done / progress.total, 1) : now.shared;
    this.fill.style.width = `${Math.round(100 * fraction)}%`;
    this.pill.replaceChildren(icon("sparkle", 13), progress?.total ? `${now.label} ${Math.round(100 * fraction)}%` : now.label);
  }

  /** Listen to the run's `task` frames (the server replays what was said before this page connected). */
  watch(id) {
    if (this.watched === id) return;
    this.unwatch();
    this.watched = id;
    this.tasks = new TaskProgress();
    try {
      this.source = new EventSource(`/api/v1/monitor/${encodeURIComponent(`run:${id}:task`)}/stream`);
      this.source.onmessage = (event) => {
        try { this.tasks.apply(JSON.parse(event.data)); } catch { /* a frame that is not JSON says nothing */ }
        this.draw();
      };
    } catch { /* without the stream the bar still follows the steps */ }
  }

  unwatch() {
    this.source?.close();
    this.source = null;
    this.watched = null;
    this.current = null;
  }

  drawResult(run) {
    const ok = run.status === "finished";
    const lines = (run.results ?? []).filter((r) => typeof r.outputs?.summary === "string").map((r) => r.outputs.summary);
    const failed = (run.results ?? []).find((r) => r.error);
    this.say(ok ? "Done." : run.status === "stopped" ? "Stopped. Start again to continue with the images still without captions." : `Failed: ${failed?.error ?? run.error ?? "see the console"}`,
      ok ? "ok" : run.status === "stopped" ? "" : "bad");
    this.details.replaceChildren(...lines.map((l) => h("div", { class: "text-dim cap-line", text: l })),
      ...(ok ? [] : [h("a", { href: `/api/v1/graphs/executions/${run.execution_id}/log`, target: "_blank", rel: "noopener", text: "Full log" })]));
    this.pill.className = `imp-pill ${ok ? "ok" : "bad"}`;
    this.pill.replaceChildren(icon(ok ? "check" : "x", 13), ok ? "Captioned" : run.status === "stopped" ? "Stopped" : "Captioning failed");
    this.pill.hidden = this.dialog.open;
    clearTimeout(this.fading);
    this.fading = setTimeout(() => { this.pill.hidden = true; }, RESULT_MS);
    this.state.note(ok ? `Captioning finished${lines.length ? `: ${lines[lines.length - 1]}` : ""}` : `Captioning ${run.status}.`, ok ? "success" : "error");
    this.state.refresh();
    this.meter.hidden = true;
    this.stop.hidden = true;
    this.start.disabled = false;
  }
}
