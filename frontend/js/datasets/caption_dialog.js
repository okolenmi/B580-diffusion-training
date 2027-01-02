/* datasets/caption_dialog.js -- write captions for the open dataset with saved captioners, one after another, each into a
   channel of its own. The work is an ordinary graph run, so it waits for the card like any other run and can be stopped and started again. */

import { buildControl } from "../lib/controls.js";
import { h } from "../lib/dom.js";
import { icon } from "../lib/icons.js";
import { errText } from "../lib/errors.js";
import { openMonitor } from "../lib/monitor_stream.js";
import { isActive } from "../lib/run_status.js";
import { readJson, writeJson } from "../lib/storage.js";
import { TaskProgress, describe } from "../lib/task_progress.js";
import { captionPlan } from "./caption_edit.js";
import { CaptionerManager, captioners, portFields, stepPorts } from "./captioners.js";
import { datasets } from "./client.js";
import { checkField, field } from "./fields.js";
import { ScopeChoice } from "./scope.js";
import { JobDialog } from "./job_dialog.js";
import { executions, logUrl } from "../lib/executions.js";

const FORM_KEY = "ds.caption.steps.v1";
const RUN_KEY = "ds.caption.run.v1";

export class CaptionDialog extends JobDialog {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state) {
    super(state, {
      title: "Caption images", action: "Caption", glyph: "sparkle", pillTitle: "Show the captioning",
      intro: "Writes captions only where there are none yet, so a stopped run continues when started again.",
    });
    this.runId = null;
    this.entries = [];  // the saved captioners
    this.kinds = [];
    const saved = readJson(FORM_KEY, {});
    this.steps = saved.steps?.[state.name] ?? [];  // {captioner, model, channel, options}; each dataset has channels of its own
    this.manager = new CaptionerManager((entries) => { this.say(""); this.listed(entries); });
    this.opened = new WeakMap();  // step -> the folded groups that are open in it
    this.list = h("div", "cap-steps");
    this.another = h("button", { type: "button", class: "btn btn-secondary btn-small cap-another", onclick: () => this.add() }, icon("plus", 13), "Fill another channel too");
    this.scope = new ScopeChoice(state, () => this.preview());
    this.plan = h("div", "cap-plan text-dim");
    this.asked = 0;
    this.limit = h("input", { type: "number", min: 0, step: 1, value: saved.limit ?? 0, "aria-label": "Limit" });
    this.replace = h("input", { type: "checkbox", checked: saved.replace ?? false });
    this.stop = h("button", { type: "button", class: "btn btn-secondary", text: "Stop", hidden: true, onclick: () => this.halt() });
    this.buttons.insertBefore(this.stop, this.start.previousSibling);
    this.fill(
      this.scope.el,
      h("div", "dlg-opts", field("Limit (0 = all)", this.limit), checkField(this.replace, "Replace existing captions")),
      this.list, this.another,
      this.plan);
    for (const input of [this.replace, this.limit]) input.addEventListener("change", () => this.preview());
    let had = state.channels();
    state.addEventListener("summary", () => {
      this.forgetChannels(had.filter((name) => !state.channels().includes(name)));
      had = state.channels();
      this.draw();
      if (this.isOpen) this.preview();
    });
    const last = readJson(RUN_KEY, {});
    if (last.dataset === state.name && last.id) {
      this.runId = last.id;
      this.follow();
    }
  }

  /** @param {{kind?: string}} [ask]  which images to start from */
  open({ kind = "" } = {}) {
    this.scope.offer(kind);
    super.open();
    this.load();
  }

  async load() {
    try {
      [this.kinds, this.entries] = await Promise.all([captioners.kinds(), captioners.list()]);
    } catch (err) { return this.say(errText(err), "bad"); }
    this.listed(this.entries);
  }

  /** A channel that was just deleted or renamed must not come back by itself with the next run. */
  forgetChannels(gone) {
    for (const step of this.steps) if (gone.includes(step.channel)) delete step.channel;
  }

  /** The saved captioners changed: a step that names a deleted one goes, and there is a step whenever there is a captioner. */
  listed(entries) {
    this.entries = entries;
    const known = new Set(entries.map((e) => e.name));
    this.steps = this.steps.filter((step) => known.has(step.captioner));
    if (!this.steps.length && entries.length) this.steps = [{ captioner: entries[0].name }];
    this.draw();
    this.preview();
  }

  entry(name) { return this.entries.find((e) => e.name === name); }

  kindOf(step) { return this.kinds.find((k) => k.class_name === this.entry(step.captioner)?.node); }

  /** Where a step writes: the channel chosen, else the one its model usually fills. */
  channelOf(step) {
    return step.channel || this.kindOf(step)?.inputs.find((p) => p.name === "channel")?.default || "";
  }

  add() {
    const used = new Set(this.steps.map((s) => s.captioner));
    this.steps.push({ captioner: (this.entries.find((e) => !used.has(e.name)) ?? this.entries[0]).name });
    this.draw();
    this.preview();
  }

  draw() {
    this.another.hidden = !this.entries.length;
    if (!this.entries.length) {
      const first = h("button", { type: "button", class: "btn btn-secondary btn-small cap-another", onclick: () => this.manager.add(this.kinds, this.entries) }, icon("plus", 13), "Add a captioner…");
      this.list.replaceChildren(h("p", { class: "text-dim", text: "No captioners yet. Add one: a model type, where the model is, and a name." }), first);
      return;
    }
    this.list.replaceChildren(...this.steps.map((step, index) => this.row(step, index)));
  }

  row(step, index) {
    const who = h("select", { "aria-label": "Captioner" },
      ...this.entries.map((e) => h("option", { value: e.name, text: e.name })),
      h("hr"), h("option", { value: "", text: "Manage captioners…" }));  // no captioner has an empty name
    who.value = step.captioner;
    who.addEventListener("change", () => {
      if (!who.value) {
        who.value = step.captioner;
        return this.manager.show(this.kinds, this.entries);
      }
      step.captioner = who.value;
      this.draw();
      this.preview();
    });
    const kind = this.kindOf(step);
    if (step.model !== kind?.class_name) Object.assign(step, { model: kind?.class_name, options: {} });  // another model has other options
    step.options ??= {};
    const usual = this.channelOf({ captioner: step.captioner });
    const channel = buildControl({ name: "channel", picker: "new_channel", default: usual, doc: "The caption channel this captioner writes into" }, {
      value: step.channel, onDraft: () => {}, options: () => this.state.channels(), note: (text) => this.say(text, "bad"),
      onCommit: (name) => { step.channel = name; this.preview(); },
    });
    const head = h("div", "cap-step-head", field("Captioner", who), field("Writes into", channel));
    if (this.steps.length > 1) {
      head.append(h("button", { type: "button", class: "btn btn-secondary btn-small", title: "Do not run this one", "aria-label": "Do not run this one",
        onclick: () => { this.steps.splice(index, 1); this.draw(); this.preview(); } }, icon("x", 13)));
    }
    if (!this.opened.has(step)) this.opened.set(step, new Set());
    const fields = kind ? portFields(kind, stepPorts(kind), step.options, { note: (text) => this.say(text, "bad"), redraw: () => this.draw(), opened: this.opened.get(step) }) : [];
    return h("div", "cap-step", head, ...fields);
  }

  /** The options of a step that its model still has: a remembered step may be older than the model's ports. */
  optionsOf(step) {
    const names = new Set(stepPorts(this.kindOf(step)).map((p) => p.name));
    return Object.fromEntries(Object.entries(step.options ?? {}).filter(([name]) => names.has(name)));
  }

  /** Say what the run would write before it is started. */
  async preview() {
    const asked = ++this.asked;
    const steps = this.steps.map((step) => ({ name: step.captioner, channel: this.channelOf(step) }));
    let lines;
    try {
      const counts = await datasets.scope(this.state.name, this.scope.value.body);
      lines = captionPlan(counts, { steps, replace: this.replace.checked, limit: this.limitValue() });
    } catch (err) { lines = [errText(err)]; }
    if (asked === this.asked) this.plan.replaceChildren(...lines.map((text) => h("div", { text })));
  }

  limitValue() { return Math.max(0, Math.floor(Number(this.limit.value) || 0)); }

  async act() {
    if (!this.steps.length) {
      this.say("Add a captioner first.", "bad");
      return false;
    }
    const saved = readJson(FORM_KEY, {});
    writeJson(FORM_KEY, { steps: { ...saved.steps, [this.state.name]: this.steps }, limit: this.limitValue(), replace: this.replace.checked });
    const built = await captioners.graph({
      dataset: this.state.name, ...this.scope.value.options, limit: this.limitValue(), overwrite: this.replace.checked,
      steps: this.steps.map((step) => ({ captioner: step.captioner, channel: this.channelOf(step), options: this.optionsOf(step) })),
    });
    const run = await executions.start(built, { name: `Caption ${this.state.name}`, mode: "queue" });
    writeJson(RUN_KEY, { id: run.execution_id, dataset: this.state.name });
    this.details.replaceChildren();
    this.runId = run.execution_id;
    await this.follow();
    return true;
  }

  async halt() {
    this.stop.disabled = true;
    try { await executions.stop(this.runId); } catch (err) { this.say(errText(err), "bad"); }
  }

  /** The run being followed, which may be one that was started before this page was opened. */
  async read() {
    const id = this.runId;
    let run;
    try { run = await executions.get(id); } catch { writeJson(RUN_KEY, {}); return null; }
    const nodes = run.graph?.nodes ?? [];
    const finished = new Set((run.results ?? []).map((r) => r.node_id));
    const active = isActive(run.status);
    this.stop.hidden = !active;
    this.stop.disabled = false;
    if (active) {
      const current = nodes.find((n) => !finished.has(n.uid));
      this.watch(id);
      const label = current?.class_name === "DatasetLibraryNode" ? "Reading the dataset" : current?.title ?? "Working";
      this.current = { uid: current?.uid, label, waiting: run.status !== "running", shared: nodes.length ? finished.size / nodes.length : 0 };
      return { running: true, ...this.reading() };
    }
    this.unwatch();
    writeJson(RUN_KEY, {});
    return this.outcome(run);
  }

  /** The words, the bar and the pill of a run in progress, from the current step and what its node last said about how far it is. */
  reading() {
    const now = this.current;
    const progress = this.tasks?.of(now.uid) ?? null;
    const fraction = progress?.total ? Math.min(progress.done / progress.total, 1) : now.shared;
    return {
      fraction,
      text: now.waiting ? "Waiting for the card to be free…" : describe(progress, now.label),
      pill: progress?.total ? `${now.label} ${Math.round(100 * fraction)}%` : now.label,
    };
  }

  /** Listen to the run's `task` frames (the server replays what was said before this page connected). */
  watch(id) {
    if (this.watched === id) return;
    this.unwatch();
    this.watched = id;
    this.tasks = new TaskProgress();
    try {
      this.source = openMonitor(`run:${id}:task`, { onFrame: (frame) => { this.tasks.apply(frame); if (this.current) this.progress(this.reading()); } });
    } catch { /* without the stream the bar still follows the steps */ }
  }

  unwatch() {
    this.source?.close();
    this.source = null;
    this.watched = null;
    this.current = null;
  }

  outcome(run) {
    const ok = run.status === "finished";
    const stopped = run.status === "stopped";
    const lines = (run.results ?? []).filter((r) => typeof r.outputs?.summary === "string").map((r) => r.outputs.summary);
    const failed = (run.results ?? []).find((r) => r.error);
    return {
      running: false, tone: ok ? "ok" : stopped ? "" : "bad",
      text: ok ? "Done." : stopped ? "Stopped. Start again to continue with the images still without captions." : `Failed: ${failed?.error ?? run.error ?? "see the console"}`,
      pill: ok ? "Captioned" : stopped ? "Stopped" : "Captioning failed",
      note: ok ? `Captioning finished${lines.length ? `: ${lines[lines.length - 1]}` : ""}` : `Captioning ${run.status}.`,
      details: [...lines.map((l) => h("div", "text-dim cap-line", l)),
        ...(ok ? [] : [h("a", { href: logUrl(run.execution_id), target: "_blank", rel: "noopener", text: "Full log" })])],
    };
  }
}
