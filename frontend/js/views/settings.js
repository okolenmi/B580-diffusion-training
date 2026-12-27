/* ---------------------------------------------------------------------------
   views/settings.js -- Settings: folders, the Python environment (with a live check), interface, housekeeping and the server.

   Each section is a class that owns its panel and its own requests, so a failing source breaks only its panel. The side menu
   follows the scroll position, and `/settings#environment` opens at that section (the start page links there).
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { h, mount } from "../lib/dom.js";
import { checkEnvironment, venvFolder } from "../lib/environment_check.js";
import { errText } from "../lib/errors.js";
import { fmtMb, fmtTime } from "../lib/format.js";
import { nodeHealth } from "../lib/home_model.js";
import { logError, quiet } from "../lib/log.js";
import { kvRow, panel } from "../lib/panel.js";
import { followScroll } from "../lib/side_nav.js";
import { SettingsForm } from "../lib/settings_form.js";
import { isActive } from "../lib/run_status.js";
import { forget } from "../lib/storage.js";
import { executions } from "../lib/executions.js";

const CONSOLE_KEY = "shell.console.v1";
/* ---- Folders ------------------------------------------------------------- */

class FoldersSection {
  constructor() {
    this.form = new SettingsForm([
      { key: "models_dir", label: "Models folder", hint: "Checkpoints are read from <folder>/checkpoints and trained LoRAs are saved to <folder>/loras. A ComfyUI `models` folder works as it is." },
      { key: "checkpoints_dir", label: "Checkpoints folder", hint: "Only when checkpoints live somewhere other than <models folder>/checkpoints." },
      { key: "loras_dir", label: "LoRA folder", hint: "Only when trained LoRAs should go somewhere other than <models folder>/loras." },
      { key: "comfy_dir", label: "ComfyUI folder", hint: "Optional. Lets the app reuse a ComfyUI installation's models; nothing needs ComfyUI to run." },
    ], () => this.refreshCounts());
    this.counts = h("div", { class: "kv" });
    this.view = null;
  }

  async refreshCounts() {
    const [checkpoints, loras] = await Promise.all([quiet(api("/catalog/models/checkpoints")), quiet(api("/catalog/models/loras"))]);
    const resolved = this.view ? this.view.resolved : {};
    const found = (key, list, noun) => {
      if (!resolved[key]) return h("span", { class: "chip chip-bad" }, "folder missing: saving creates it");
      return list ? h("span", { class: `chip ${list.files.length ? "chip-ok" : ""}` }, `${list.files.length} ${noun}${list.files.length === 1 ? "" : "s"} found`) : null;
    };
    mount(this.counts,
      kvRow("Checkpoints are read from", h("span", { class: "mono" }, resolved.checkpoints_dir || "not set"), { action: found("checkpoints_dir", checkpoints, "checkpoint") }),
      kvRow("LoRAs are saved to", h("span", { class: "mono" }, resolved.loras_dir || "not set"), { action: found("loras_dir", loras, "LoRA") }));
  }

  load(view) {
    this.view = view;
    this.form.fill(view);
    this.refreshCounts();
  }

  render() {
    const f = this.form;
    return panel({ id: "folders", title: "Folders", desc: "Where models are read from and trained LoRAs are written. Leave a field empty to detect it.",
      body: [f.field("models_dir"), this.counts,
        h("details", { class: "advanced" }, h("summary", {}, "Use different folders for checkpoints, LoRAs or ComfyUI"),
          f.field("checkpoints_dir"), f.field("loras_dir"), f.field("comfy_dir"))],
      foot: [f.saveButton, f.revertButton, f.status] });
  }
}

/* ---- Environment --------------------------------------------------------- */

class EnvironmentSection {
  constructor() {
    this.form = new SettingsForm([
      { key: "venv_python", label: "Python interpreter", hint: "The python file of the virtualenv that trains (venv/bin/python, venv\\Scripts\\python.exe on Windows). Training runs use it at once; the server itself moves into it the next time it starts." },
    ], (view) => { this.settings = view; this.check(); });
    this.settings = null;
    this.report = h("div", { class: "kv" });
    this.checkButton = h("button", { class: "btn btn-secondary", type: "button", onclick: () => this.check() }, "Check again");
    this.tokenizers = null;
    this.health = null;
    this.catalog = null;
  }

  load(view) {
    this.settings = view;
    this.form.fill(view);
    return this.check();
  }

  async check() {
    const python = this.settings ? this.settings.resolved.venv_python : null;
    this.checkButton.disabled = true;
    mount(this.report, kvRow("Checking", h("span", { class: "say" }, "PyTorch is being asked in that environment…"), { action: h("span", { class: "dot dot-busy" }) }));
    const [env, health, catalog, tokenizers] = await Promise.all([
      checkEnvironment(python), quiet(api("/health")), quiet(api("/catalog")), quiet(api("/installer/tokenizers"))]);
    Object.assign(this, { health, catalog, tokenizers });
    this.paint(python, env);
    this.checkButton.disabled = false;
  }

  paint(python, env) {
    const nodes = nodeHealth(this.catalog);
    const serverFolder = this.health ? venvFolder(this.health.interpreter) : null;
    const same = serverFolder && env.folder ? serverFolder === env.folder : null;
    const serverRow = this.health
      ? kvRow("Server runs in", h("span", { class: "mono" }, this.health.interpreter), {
        action: same == null ? null : h("span", { class: `chip ${same ? "chip-ok" : "chip-bad"}` }, same ? "same environment" : "different environment"),
        note: same === false ? "The nodes load PyTorch inside the server, so they cannot until the server runs in the chosen environment. Stop it and start it with the launcher." : null })
      : kvRow("Server runs in", "unknown");
    mount(this.report,
      kvRow("Interpreter in use", h("span", { class: "mono" }, python || "none"), {
        action: this.settings && this.settings.exists.venv_python === false ? h("span", { class: "chip chip-bad" }, "file does not exist") : null,
        note: env.folder ? null : env.reason }),
      serverRow,
      kvRow("PyTorch", env.torchVersion || "not found", { action: h("span", { class: `chip ${env.torchVersion ? "chip-ok" : "chip-bad"}` }, env.torchVersion ? "found" : "missing"), note: env.torchVersion ? null : env.reason }),
      kvRow("Graphics card", env.present ? `${env.name}, ${fmtMb(env.totalMemoryMb)}` : "not seen by PyTorch", { action: h("span", { class: `chip ${env.present ? "chip-ok" : "chip-bad"}` }, env.present ? "ready" : "not ready") }),
      kvRow("Node library", nodes.state === "ok" ? "all modules loaded" : nodes.state === "bad" ? `${nodes.failed} modules failed to load` : "unknown", { action: h("span", { class: `chip ${nodes.state === "ok" ? "chip-ok" : nodes.state === "bad" ? "chip-bad" : ""}` }, nodes.state), note: nodes.reason }),
      (this.tokenizers || []).map((set) => this.tokenizerRow(set)));
  }

  tokenizerRow(set) {
    const button = set.complete ? null : h("button", { class: "btn btn-secondary btn-small", type: "button", onclick: async (e) => {
      e.target.disabled = true; e.target.textContent = "Downloading…";
      try { await api(`/installer/tokenizers/${set.key}`, { method: "POST" }); } catch (err) { logError(err); }
      this.check();
    } }, "Download");
    return kvRow(set.label, `for ${set.needed_for}`, { action: button || h("span", { class: "chip chip-ok" }, "present") });
  }

  render() {
    const f = this.form;
    return panel({ id: "environment", title: "Python environment", desc: "Training runs in a virtualenv with the Intel XPU build of PyTorch.",
      body: [f.field("venv_python"), h("div", { class: "panel-sub-title" }, ""), this.report,
        h("div", { class: "callout", style: "margin-top:14px" },
          "To rebuild a broken environment, delete its folder: setup opens again by itself and rebuilds it. ", h("a", { href: "/help#reinstall" }, "How that works"))],
      foot: [f.saveButton, f.revertButton, f.status, h("span", { class: "spacer" }), this.checkButton] });
  }
}

/* ---- Interface ----------------------------------------------------------- */

class InterfaceSection {
  render() {
    const say = h("span", { class: "say" });
    const reset = h("button", { class: "btn btn-secondary", type: "button", onclick: () => {
      say.textContent = forget(CONSOLE_KEY) ? "Done. The console returns to its default place when a page opens." : "This browser does not let the page store anything.";
    } }, "Reset the console window");
    return panel({ id: "interface", title: "Interface", desc: "How the app looks in this browser.",
      body: [h("div", { class: "field-label", style: "margin-bottom:8px" }, "Theme"),
        h("div", { class: "theme-options", role: "radiogroup", "aria-label": "Design theme" },
          h("label", { class: "theme-option" }, h("input", { type: "radio", name: "theme", value: "dark", checked: true }),
            h("span", { class: "theme-swatch theme-swatch-dark", "aria-hidden": "true" }), h("span", { class: "theme-name" }, "Dark"), h("span", { class: "chip chip-accent" }, "current")),
          h("label", { class: "theme-option theme-option-disabled" }, h("input", { type: "radio", name: "theme", value: "light", disabled: true }),
            h("span", { class: "theme-swatch theme-swatch-light", "aria-hidden": "true" }), h("span", { class: "theme-name" }, "Light"), h("span", { class: "chip" }, "planned"))),
        h("p", { class: "field-hint", style: "margin-top:10px" }, "Every color comes from shared tokens, so Light is a token set, not a redesign. It is not built yet."),
        h("div", { class: "kv", style: "margin-top:12px" },
          kvRow("Console window", "The log window in the corner remembers its position and size in this browser.", { action: reset })),
        h("div", { style: "margin-top:8px" }, say)] });
  }
}

/* ---- Maintenance --------------------------------------------------------- */

class MaintenanceSection {
  constructor() {
    this.body = h("div", { class: "kv" });
    this.note = h("div", { style: "margin-top:10px" });
    this.armed = false;
    this.said = "";
  }

  async load() {
    const [runs, graphs, datasets] = await Promise.all([
      quiet(executions.list({ limit: 500 })), quiet(api("/graphs/library")), quiet(api("/datasets"))]);
    const active = runs ? runs.executions.filter((r) => isActive(r.status)).length : 0;
    const say = h("span", { class: "say", text: this.said });
    const wipe = h("button", { class: `btn ${this.armed ? "btn-danger" : "btn-secondary"}`, type: "button", disabled: !runs || !runs.count || active > 0, onclick: async () => {
      if (!this.armed) { this.armed = true; wipe.textContent = `Really delete ${runs.count} runs?`; wipe.classList.replace("btn-secondary", "btn-danger"); return; }
      try { const done = await executions.wipe(); this.armed = false; this.said = `Deleted ${done.deleted} runs.`; } catch (err) { this.said = errText(err); }
      this.load();
    } }, this.armed && runs ? `Really delete ${runs.count} runs?` : "Delete run history");
    mount(this.body,
      kvRow("Run history", runs ? `${runs.count} run${runs.count === 1 ? "" : "s"}${active ? `, ${active} still active` : ""}` : "could not be read", { action: wipe,
        note: active ? "Stop the active runs first; deleting history would stop them." : "Removes every finished run with its charts. Trained LoRAs are files in your LoRA folder and stay." }),
      kvRow("Saved graphs", graphs ? `${graphs.count}` : "could not be read", { action: h("a", { class: "btn btn-secondary btn-link", href: "/graph" }, "Open editor") }),
      kvRow("Datasets", datasets ? `${datasets.datasets.length}` : "could not be read", { action: h("a", { class: "btn btn-secondary btn-link", href: "/datasets" }, "Open datasets") }),
    );
    mount(this.note, say);
  }

  render() {
    return panel({ id: "maintenance", title: "Housekeeping", desc: "What the app keeps for you, and how to clear it.", body: [this.body, this.note] });
  }
}

/* ---- Server -------------------------------------------------------------- */

class ServerSection {
  constructor() { this.body = h("div", { class: "kv" }); }

  async load() {
    const health = await quiet(api("/health"));
    if (!health) { mount(this.body, h("div", { class: "callout callout-bad" }, "The server did not answer.")); return; }
    mount(this.body,
      kvRow("Version", health.version),
      kvRow("Started", health.started_at ? fmtTime(health.started_at) : "unknown"),
      kvRow("Python", `${health.python || "?"}`),
      kvRow("Address", h("span", { class: "mono" }, window.location.host)),
      kvRow("Start id", h("span", { class: "mono" }, (health.boot_id || "").slice(0, 8)), { note: "Changes every time the server restarts." }));
  }

  render() {
    return panel({ id: "server", title: "Server", desc: "The process serving this page.", body: [this.body,
      h("p", { class: "field-hint", style: "margin-top:12px" }, "To restart the server, stop it and start it with the launcher (run_server_linux.sh, or run_server_windows.bat).")] });
  }
}

/* ---- page ---------------------------------------------------------------- */

const SECTIONS = [["folders", "Folders"], ["environment", "Python environment"], ["interface", "Interface"], ["maintenance", "Housekeeping"], ["server", "Server"]];

async function boot() {
  const folders = new FoldersSection();
  const environment = new EnvironmentSection();
  const maintenance = new MaintenanceSection();
  const server = new ServerSection();
  const nav = document.getElementById("settings-nav");
  mount(nav, h("div", { class: "side-nav-title" }, "Sections"), SECTIONS.map(([id, label]) => h("a", { href: `#${id}` }, label)));
  mount(document.getElementById("settings-root"), folders.render(), environment.render(), new InterfaceSection().render(), maintenance.render(), server.render());
  followScroll(nav, SECTIONS.map(([id]) => id));
  if (window.location.hash) document.getElementById(window.location.hash.slice(1))?.scrollIntoView();

  const view = await api("/settings");
  folders.load(view);
  maintenance.load();
  server.load();
  await environment.load(view);
}

boot().catch((err) => {
  logError(err);
  mount(document.getElementById("settings-root"), h("div", { class: "error-box" }, errText(err)));
});
