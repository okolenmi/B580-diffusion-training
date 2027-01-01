/* datasets/caption_dialog.js -- write captions for the open dataset with models on this machine: tags from a tagger,
   descriptions from a describer. The work is an ordinary graph run (the "caption-dataset" starter), so it waits for the
   card like any other run and can be stopped and started again. */

import { api } from "../lib/api.js";
import { buildControl } from "../lib/controls.js";
import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { openMonitor } from "../lib/monitor_stream.js";
import { isActive } from "../lib/run_status.js";
import { readJson, writeJson } from "../lib/storage.js";
import { TaskProgress, describe } from "../lib/task_progress.js";
import { captionPlan } from "./caption_edit.js";
import { datasets } from "./client.js";
import { checkField, field, textInput } from "./fields.js";
import { ScopeChoice } from "./scope.js";
import { JobDialog } from "./job_dialog.js";
import { executions, logUrl } from "../lib/executions.js";

const FORM_KEY = "ds.caption.form.v1";
const RUN_KEY = "ds.caption.run.v1";
const STEP_NAMES = { DatasetLibraryNode: "Reading the dataset", AutoTagNode: "Tagging", AutoDescribeNode: "Describing" };
const STYLES = ["descriptive", "casual", "sd_prompt", "booru_tags"];
const STEP_CHANNELS = { tags: "tags", desc: "desc" };  // where a step writes unless another channel is chosen

export class CaptionDialog extends JobDialog {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state) {
    super(state, {
      title: "Caption images", action: "Caption", glyph: "sparkle", pillTitle: "Show the captioning",
      intro: "Each step writes into the caption channel you choose, and only for images that have nothing there, so a stopped run continues when started again. Models are read from folders on this machine; they load one after the other.",
    });
    this.runId = null;
    const saved = readJson(FORM_KEY, {});
    this.tagsOn = h("input", { type: "checkbox", checked: saved.tagsOn ?? true });
    this.tagsFolder = textInput("Tagger folder", { placeholder: "Folder with the tagger model (.onnx) and selected_tags.csv", value: saved.tagsFolder ?? "" });
    this.threshold = h("input", { type: "number", min: 0, max: 1, step: 0.01, value: saved.threshold ?? 0.4, "aria-label": "Tag threshold" });
    this.descOn = h("input", { type: "checkbox", checked: saved.descOn ?? true });
    this.descFolder = textInput("Describer folder", { placeholder: "Folder of the downloaded JoyCaption model", value: saved.descFolder ?? "" });
    this.style = h("select", { "aria-label": "Description style" }, ...STYLES.map((s) => h("option", { value: s, text: s, selected: s === (saved.style ?? "descriptive") })));
    this.channels = { ...saved.channels?.[state.name] };  // by step; an unset step writes its usual channel
    this.channelFields = { tags: h("div", "cap-channel"), desc: h("div", "cap-channel") };
    this.drawChannels();
    this.scope = new ScopeChoice(state, () => this.preview());
    this.plan = h("div", "cap-plan text-dim");
    this.asked = 0;
    this.limit = h("input", { type: "number", min: 0, step: 1, value: saved.limit ?? 0, "aria-label": "Limit" });
    this.replace = h("input", { type: "checkbox", checked: saved.replace ?? false });
    this.stop = h("button", { type: "button", class: "btn btn-secondary", text: "Stop", hidden: true, onclick: () => this.halt() });
    this.buttons.insertBefore(this.stop, this.start.previousSibling);
    this.fill(
      this.scope.el,
      h("div", "cap-step", checkField(this.tagsOn, "Tags"), this.tagsFolder, this.channelFields.tags, field("Threshold", this.threshold)),
      h("div", "cap-step", checkField(this.descOn, "Description"), this.descFolder, this.channelFields.desc, field("Style", this.style)),
      h("div", "dlg-opts", field("Limit (0 = all)", this.limit), checkField(this.replace, "Replace existing captions")),
      this.plan);
    for (const input of [this.tagsOn, this.descOn, this.replace, this.limit]) input.addEventListener("change", () => this.preview());
    state.addEventListener("summary", () => {
      this.drawChannels();
      if (this.isOpen) this.preview();
    });
    const last = readJson(RUN_KEY, {});
    if (last.dataset === state.name && last.id) {
      this.runId = last.id;
      this.follow();
    }
  }

  /** @param {{kind?: string, step?: "tags"|"desc"}} [ask]  which images to start from, and the one step to tick */
  open({ kind = "", step = "" } = {}) {
    if (step) {
      this.tagsOn.checked = step === "tags";
      this.descOn.checked = step === "desc";
    }
    this.scope.offer(kind);
    super.open();
  }

  channelOf(step) { return this.channels[step] || STEP_CHANNELS[step]; }

  /** Each step's channel choice, offering what the dataset has now. */
  drawChannels() {
    for (const [step, holder] of Object.entries(this.channelFields)) {
      const control = buildControl({ name: `${step}_channel`, picker: "new_channel", default: STEP_CHANNELS[step], doc: "The caption channel this step writes into" }, {
        value: this.channels[step], onDraft: () => {}, options: () => this.state.channels(), note: (text) => this.say(text, "bad"),
        onCommit: (channel) => { this.channels[step] = channel; this.preview(); },
      });
      holder.replaceChildren(field("Channel", control));
    }
  }

  /** Say what the run would write before it is started. */
  async preview() {
    const asked = ++this.asked;
    const steps = [this.tagsOn.checked && "tags", this.descOn.checked && "desc"].filter(Boolean).map((step) => ({ step, channel: this.channelOf(step) }));
    let lines;
    try {
      const counts = await datasets.scope(this.state.name, this.scope.value.body);
      lines = captionPlan(counts, { steps, replace: this.replace.checked, limit: this.values().limit });
    } catch (err) { lines = [errText(err)]; }
    if (asked === this.asked) this.plan.replaceChildren(...lines.map((text) => h("div", { text })));
  }

  values() {
    return {
      dataset: this.state.name, ...this.scope.value.options,
      tags_folder: this.tagsOn.checked ? this.tagsFolder.value.trim() : "", describe_folder: this.descOn.checked ? this.descFolder.value.trim() : "",
      tags_channel: this.channelOf("tags"), describe_channel: this.channelOf("desc"),
      threshold: Number(this.threshold.value), style: this.style.value, limit: Math.max(0, Math.floor(Number(this.limit.value) || 0)), overwrite: this.replace.checked,
    };
  }

  async act() {
    const values = this.values();
    if (!values.tags_folder && !values.describe_folder) {
      this.say("Tick a step and give the folder of its model.", "bad");
      return false;
    }
    const channels = { ...readJson(FORM_KEY, {}).channels, [this.state.name]: this.channels };  // per dataset: each has its own
    writeJson(FORM_KEY, { channels, tagsOn: this.tagsOn.checked, tagsFolder: this.tagsFolder.value.trim(), descOn: this.descOn.checked, descFolder: this.descFolder.value.trim(),
      threshold: values.threshold, style: values.style, limit: values.limit, replace: values.overwrite });
    const built = await api("/starters/caption-dataset", { method: "POST", body: { options: values } });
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
      this.current = { uid: current?.uid, label: STEP_NAMES[current?.class_name] ?? "Working", waiting: run.status !== "running", shared: nodes.length ? finished.size / nodes.length : 0 };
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
