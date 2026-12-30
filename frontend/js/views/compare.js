/* ---------------------------------------------------------------------------
   views/compare.js -- Compare runs: the same prompts and seeds of several picture folders side by side, or two of them voted on blind.

   The folder to look under and the folders chosen are remembered. Votes are kept by the server, tied to the two pictures.
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { allSteps, blindQueue, pictureUrl, plotModel, rowLabel, tally, verdict } from "../lib/compare_model.js";
import { h, mount } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { panel } from "../lib/panel.js";
import { pictureCell } from "../lib/picture_cell.js";
import { readJson, writeJson } from "../lib/storage.js";
import { XYPlot } from "../lib/xy_plot.js";

const KEY = "compare.v1";

class ComparePage {
  constructor(root) {
    this.page = root;
    const kept = readJson(KEY, {});
    this.chosen = new Set(Array.isArray(kept.folders) ? kept.folders : []);
    this.step = "";
    this.view = null;
    this.queue = null;        // the blind rounds still to vote, or null outside a blind session
    this.revealed = false;

    this.folder = h("input", { class: "cmp-root", type: "text", value: kept.root || "output", spellcheck: "false", "aria-label": "Output folder",
      onkeydown: (event) => { if (event.key === "Enter") this.find(); } });
    this.list = h("div", { class: "cmp-folders" });
    this.stepChoice = h("select", { "aria-label": "Step", onchange: () => { this.step = this.stepChoice.value; this.load(); } });
    this.blindButton = h("button", { class: "btn btn-secondary", type: "button", onclick: () => this.startBlind() }, "Blind vote");
    this.status = h("div", { class: "cmp-status", role: "status" });
    this.stage = h("div", { class: "cmp-stage" });
    this.plot = new XYPlot({ follow: false, cell: (picture) => pictureCell(picture && pictureUrl(this.root, picture)) });
    mount(root,
      panel({ id: "choose", title: "Runs", desc: "Each run that draws Training Samples has a folder of pictures under its output folder. Give runs you want to compare their own names.",
        body: [h("div", { class: "cmp-row" }, this.folder, h("button", { class: "btn btn-secondary", type: "button", onclick: () => this.find() }, "Find runs")), this.list],
        foot: [h("label", { class: "cmp-row" }, "Step ", this.stepChoice), this.blindButton, this.status] }),
      this.stage);
    document.addEventListener("keydown", (event) => this.key(event));
    this.find();
  }

  remember() {
    writeJson(KEY, { root: this.folder.value, folders: [...this.chosen] });
  }

  say(text) {
    this.status.textContent = text;
  }

  async find() {
    this.root = this.folder.value.trim();
    let folders;
    try {
      ({ folders } = await api(`/compare/folders?${new URLSearchParams({ root: this.root })}`));
    } catch (error) {
      this.say(errText(error));
      return;
    }
    this.chosen = new Set([...this.chosen].filter((f) => folders.includes(f)));
    mount(this.list, folders.length ? folders.map((folder) => h("label", { class: "cmp-folder" },
      h("input", { type: "checkbox", value: folder, checked: this.chosen.has(folder) ? "" : null, onchange: (event) => this.toggle(folder, event.target.checked) }),
      h("span", {}, folder))) : h("div", { class: "cmp-empty" }, "No pictures under this folder yet. Set “Draw samples every” in a run, then look again."));
    this.remember();
    this.load();
  }

  toggle(folder, on) {
    if (on) this.chosen.add(folder); else this.chosen.delete(folder);
    this.step = "";
    this.remember();
    this.load();
  }

  async load() {
    this.queue = null;
    this.revealed = false;
    const request = (this.request = Symbol("load"));
    let view = null;
    if (this.chosen.size) {
      const query = new URLSearchParams({ root: this.root });
      for (const folder of this.chosen) query.append("folder", folder);
      if (this.step !== "") query.set("step", this.step);
      try {
        view = await api(`/compare/pictures?${query}`);
      } catch (error) {
        this.say(errText(error));
        return;
      }
    }
    if (request !== this.request) return;  // another choice was made meanwhile
    this.view = view;
    this.render();
  }

  render() {
    const view = this.view;
    const two = !!view && view.columns.length === 2 && tally(view).total > 0;
    this.blindButton.disabled = !two;
    this.blindButton.title = two ? "" : "Choose two runs that have pictures of the same prompts and seeds";
    mount(this.stepChoice, h("option", { value: "" }, "each run's latest"),
      (view ? allSteps(view) : []).map((step) => h("option", { value: String(step) }, `step ${step}`)));
    this.stepChoice.value = this.step;
    this.page.classList.toggle("is-blind", !!(view && this.queue));
    this.say(view && view.differing.length ? `These runs were also drawn with different ${view.differing.join(", ")}: their pictures differ by more than the training.` : "");
    if (!view) { mount(this.stage); return; }
    if (this.queue) { this.renderBlind(); return; }
    mount(this.stage, this.score(), this.plot.el);
    this.plot.update(plotModel(view));
  }

  /** The result of the votes so far: hidden while any have been cast and it has not been asked for, so that it cannot steer the next one. */
  score() {
    if (!this.view || this.view.columns.length !== 2) return null;
    const count = tally(this.view);
    if (!count.voted) return null;
    const names = this.view.columns.map((c) => c.folder);
    if (!this.revealed && count.voted < count.total) {
      return h("div", { class: "cmp-score" }, `${count.voted} of ${count.total} voted. `,
        h("button", { class: "btn btn-small", type: "button", onclick: () => { this.revealed = true; this.render(); } }, "Show the result"));
    }
    return h("div", { class: "cmp-score" },
      h("div", { class: "cmp-score-line" }, `${names[0]}: ${count.first} · ${names[1]}: ${count.second} · neither: ${count.neither} (${count.voted} of ${count.total} voted)`),
      h("div", {}, verdict(count.first, count.second)),
      h("button", { class: "btn btn-small", type: "button", onclick: () => this.forget() }, "Forget these votes"));
  }

  startBlind() {
    this.queue = blindQueue(this.view);
    this.revealed = false;
    if (!this.queue.length) { this.queue = null; this.revealed = true; }
    this.render();
  }

  stopBlind() {
    this.queue = null;
    this.render();
  }

  renderBlind() {
    const round = this.queue[0];
    if (!round) { this.stopBlind(); return; }
    const count = tally(this.view);
    const side = (name, picture) => h("button", { class: "cmp-side", type: "button", "data-side": name, onclick: () => this.vote(picture.id) },
      h("img", { src: pictureUrl(this.root, picture), alt: `${name} picture` }), h("span", {}, `${name} is better`));
    mount(this.stage, h("div", { class: "cmp-blind" },
      h("div", { class: "cmp-prompt" }, rowLabel(round.row)),
      h("div", { class: "cmp-pair" }, side("Left", round.left), side("Right", round.right)),
      h("div", { class: "cmp-row" },
        h("button", { class: "btn btn-secondary", type: "button", onclick: () => this.vote("") }, "No difference"),
        h("button", { class: "btn btn-secondary", type: "button", onclick: () => this.stopBlind() }, "Stop"),
        h("span", { class: "cmp-status" }, `${count.voted + 1} of ${count.total} · keys: ← → and ↓`))));
  }

  async vote(better) {
    const round = this.queue[0];
    if (!round || this.voting) return;
    this.voting = true;
    try {
      await api("/compare/votes", { method: "POST", body: { pair: [round.left.id, round.right.id], better } });
      round.row.vote = better;
      this.queue.shift();
      this.render();
    } catch (error) {
      this.say(errText(error));
    } finally {
      this.voting = false;
    }
  }

  async forget() {
    try {
      for (const row of this.view.rows.filter((r) => r.vote !== null)) {
        await api("/compare/votes", { method: "POST", body: { pair: row.pictures.map((p) => p.id), better: null } });
      }
    } catch (error) {
      this.say(errText(error));
    }
    this.load();
  }

  key(event) {
    const round = this.queue && this.queue[0];
    if (!round || event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
    const better = { ArrowLeft: round.left.id, ArrowRight: round.right.id, ArrowDown: "" }[event.key];
    if (better === undefined) return;
    event.preventDefault();
    this.vote(better);
  }
}

new ComparePage(document.getElementById("page-content"));
