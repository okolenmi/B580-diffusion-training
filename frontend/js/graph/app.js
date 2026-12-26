/* ---------------------------------------------------------------------------
   graph/app.js -- the page: builds the document, the shape store and the
   canvas, and connects them to the side panels and the server. Nothing here
   holds graph state of its own; each part listens to the document.
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { pickerOptions } from "../lib/picker_options.js";
import { el } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { subscribeEvents } from "../lib/events.js";
import { log, logError } from "../lib/log.js";
import { AppSession, renderAppLinks } from "./app_session.js";
import { Canvas } from "./canvas.js";
import { DraftSaver, readDraft } from "./draft.js";
import { FileIO } from "./file_io.js";
import { arrange, isUnplaced } from "./layout.js";
import { GraphDoc, endpointHost } from "./doc.js";
import { Inspector } from "./inspector.js";
import { GraphChecker } from "./issues.js";
import { Library } from "./library.js";
import { Monitor } from "./monitor.js";
import { NodePreviews } from "./node_preview.js";
import { NodeRunState } from "./node_run.js";
import { Views } from "./views.js";
import { LiveStreams } from "../board/live.js";
import { InstanceView } from "./instance.js";
import { Palette, QuickAdd, compatibleClasses, offered } from "./palette.js";
import { IssuesPanel, MemoryPanel } from "./panels.js";
import { Runs } from "./runs.js";
import { SettingsGear } from "./settings_gear.js";
import { ShapeStore } from "./shapes.js";
import { StarterDialog } from "./starters.js";

const LAYOUT_KEY = "g2.layout.v1";
const MODE_KEY = "g2.mode";
const WATCH_KEY = "g2.watch"; // the tab Watch was left on
const WATCH_TABS = ["monitor", "views", "runs"];

/** Both side panels start closed on a screen too narrow to leave the canvas any room; a kept choice wins. */
function readLayout() {
  const roomy = window.innerWidth >= 900;
  try {
    return { left: roomy, right: roomy, ...JSON.parse(localStorage.getItem(LAYOUT_KEY)) };
  } catch {
    return { left: roomy, right: roomy };
  }
}

/** Build or Watch: which of the two jobs the whole window is given to. ``?mode=watch`` opens a window straight into Watch
 *  (the other window can stay in Build); editing an app's graph starts in Build, since that is what the person came to do; otherwise the choice
 *  of this browser is kept. */
function startMode() {
  const params = new URLSearchParams(location.search);
  const asked = params.get("mode");
  if (asked === "watch" || asked === "build") return asked;
  if (params.has("app")) return "build";
  try {
    return localStorage.getItem(MODE_KEY) === "watch" ? "watch" : "build";
  } catch {
    return "build";
  }
}

function bindLayout(onMode) {
  const layout = readLayout();
  let mode = startMode();
  let tab = (() => { try { const t = localStorage.getItem(WATCH_KEY); return WATCH_TABS.includes(t) ? t : "monitor"; } catch { return "monitor"; } })();
  const apply = () => {
    document.body.dataset.watch = tab;
    for (const b of document.querySelectorAll(".watch-tab")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
    const watching = mode === "watch";
    document.body.classList.toggle("mode-watch", watching);
    document.body.classList.toggle("mode-build", !watching);
    document.body.classList.toggle("ed-left-off", watching || !layout.left);
    document.body.classList.toggle("ed-right-off", watching || !layout.right);
    el("btn-toggle-left").setAttribute("aria-pressed", String(layout.left));
    el("btn-toggle-right").setAttribute("aria-pressed", String(layout.right));
    for (const [id, on] of [["mode-build", !watching], ["mode-watch", watching]]) {
      el(id).classList.toggle("active", on);
      el(id).setAttribute("aria-selected", String(on));
    }
    // Watch gives every section the whole window, so none of them is folded.
    for (const id of ["monitor-section", "views-section", "exec-section"]) el(id).open = watching;
  };
  const keep = () => {
    apply();
    try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout)); } catch { /* a convenience only */ }
  };
  const setMode = (next) => {
    mode = next;
    if (!new URLSearchParams(location.search).get("mode")) {
      try { localStorage.setItem(MODE_KEY, mode); } catch { /* not remembered */ }
    }
    apply();
    onMode?.(mode);
  };
  for (const b of document.querySelectorAll(".watch-tab")) {
    b.addEventListener("click", () => {
      tab = b.dataset.tab;
      try { localStorage.setItem(WATCH_KEY, tab); } catch { /* not remembered */ }
      apply();
      onMode?.(mode);
    });
  }
  el("btn-toggle-left").addEventListener("click", () => { layout.left = !layout.left; keep(); });
  el("btn-toggle-right").addEventListener("click", () => { layout.right = !layout.right; keep(); });
  el("mode-build").addEventListener("click", () => setMode("build"));
  el("mode-watch").addEventListener("click", () => setMode("watch"));
  apply();
  return { mode: () => mode };
}

async function boot() {
  let monitor = null;
  let views = null;
  const layout = bindLayout((mode) => { if (mode === "watch") { monitor?.shown(); views?.shown(); } else monitor?.hidden(); });
  const doc = new GraphDoc({ shapeOf: (node) => shapes.shapeOf(node), addonKind: (kind) => shapes.addonKinds.get(kind) });
  const researching = () => doc.settings["graph.research"] === true;
  const shapes = new ShapeStore({
    resolve: (className, body) => api(`/graphs/nodes/${encodeURIComponent(className)}/resolve`, { method: "POST", body }),
    settings: () => doc.settings,
    wiredOf: (node) => {
      const ports = shapes.info(node.class_name)?.dynamic?.wired || [];
      return Object.fromEntries(ports.map((p) => [p, doc.edgesInto(node.uid, p).map((e) => e.from_port)]));
    },
  });

  let catalog;
  try {
    catalog = await api("/catalog");
  } catch (err) {
    logError(err);
    el("palette").replaceChildren(Object.assign(document.createElement("div"), { className: "console-line error", textContent: `Catalog failed to load: ${errText(err)}` }));
    return;
  }
  shapes.setCatalog(catalog);

  const memory = new MemoryPanel(el("memory"), doc, { onNote: log });
  let canvas = null;
  let inspector = null;
  let quick = null;

  const addAt = (className, point) => {
    const { uid } = doc.addNode(className, { x: point.x, y: point.y });
    for (const kind of shapes.info(className)?.default_addons || []) doc.addAddon(uid, kind);
    canvas.select([uid]);
    return uid;
  };
  let cascade = 0;
  const addAtCenter = (className) => {
    const c = canvas.viewCenter();
    const step = cascade++;
    return addAt(className, { x: c.x - 340 + (step % 3) * 320, y: c.y - 120 + (Math.floor(step / 3) % 3) * 200 });
  };

  const live = new LiveStreams();
  canvas = new Canvas({
    root: el("g2-canvas"),
    doc,
    shapes,
    previews: new NodePreviews({ live, shapes }),
    options: pickerOptions,
    note: log,
    hooks: {
      onSelect: (uids) => {
        inspector.show(uids.length === 1 ? uids[0] : null);
        el("ed-selection").textContent = uids.length > 1 ? `${uids.length} nodes selected` : "";
      },
      onQuickAdd: (point, event) => quick.open({ x: event.clientX, y: event.clientY }, null, "Add node"),
      onNodeStatus: (uid) => inspector?.statusChanged(uid),
      onDropEmpty: ({ from, reverse, events, point, client }) => {
        if (events) return;
        const shape = shapes.shapeOf(doc.nodes.get(from.uid));
        const port = (reverse ? shape?.inputs : shape?.outputs)?.find((p) => p.name === from.port);
        if (!port) return;
        quick.open(client, compatibleClasses(offered(catalog.nodes, researching()), port, !reverse), "Add and connect");
        quick.pending = { from, reverse, point };
      },
    },
  });
  inspector = new Inspector(el("inspector"), { doc, shapes, views: canvas.views });

  quick = new QuickAdd({
    shapes,
    research: researching,
    onPick: (className, port, possible) => {
      const where = quick.pending?.point || canvas.viewCenter();
      const uid = addAt(className, where);
      if (possible && quick.pending) log(`${port.label || port.name} exists once the node is set up, so the node was added unconnected.`);
      else if (port && quick.pending) {
        const { from, reverse } = quick.pending;
        const [source, target] = reverse ? [{ uid, port: port.name }, from] : [from, { uid, port: port.name }];
        doc.connect(source.uid, source.port, target.uid, target.port);
      }
      quick.pending = null;
    },
  });

  const palette = new Palette(el("palette"), el("palette-search"), { shapes, onAdd: addAtCenter, research: researching });
  palette.render();
  doc.on("settings", (e) => { if (e.key === "graph.research") palette.render(); });
  doc.on("reset", () => palette.render());
  new SettingsGear(el("graph-gear"), doc, catalog.settings || [], { note: log });

  const issues = new IssuesPanel(el("issues"), {
    onFocus: (issue) => canvas.focusIssue(issue),
    labelOf: (uid) => { const node = doc.nodes.get(uid); return node ? node.title || shapes.info(node.class_name)?.display_name || node.class_name : uid; },
  });
  const checker = new GraphChecker({ doc, onResult: (list) => { issues.show(list); canvas.setIssues(list); } });
  const runState = new NodeRunState({
    onChange: (uid) => canvas.setRunInfo(uid, runState.of(uid)),
    onReset: () => { for (const uid of canvas.views.keys()) canvas.setRunInfo(uid, null); },
    // Run following keeps its own per-stream connections: its wanted set churns on every node transition, and
    // reopening the shared multiplexer then would replay every bus's history into a closing socket.
  });
  monitor = new Monitor(el("monitor"), doc, shapes, { live });
  let runs = null;
  let saver = null;
  let session = null;
  const appName = new URLSearchParams(location.search).get("app");
  const instance = new InstanceView({
    doc, canvas,
    saver: { hold: (on) => saver?.hold(on || Boolean(session?.active)), flush: () => saver?.flush() },
    bar: el("instance-bar"), title: el("instance-title"), copyBtn: el("instance-copy"), backBtn: el("instance-back"),
    onNote: log,
    onChange: (open) => {
      document.body.classList.toggle("is-instance", open);
      el("btn-run").disabled = open || !doc.nodes.size;
    },
    onLeave: () => runs.deselect(),
  });
  const modeBox = el("run-mode");
  const RUN_MODE_KEY = "graph2.runMode";
  try { modeBox.value = localStorage.getItem(RUN_MODE_KEY) || "auto"; } catch { /* private window: the default stays */ }
  modeBox.addEventListener("change", () => { try { localStorage.setItem(RUN_MODE_KEY, modeBox.value); } catch { /* not remembered */ } });
  const startRun = () => {
    if (instance.open) return log("This is a frozen run. Copy it to the editor to run it again.", "warn");
    if (!doc.nodes.size) return log("Canvas is empty.", "warn");
    return runs.run(doc.toJSON(), modeBox.value, el("lib-name").value.trim() || null);
  };
  views = new Views(el("views"), doc, live, { onRun: startRun, onStop: () => runs.stop(), onNote: log, execution: () => runs?.current() ?? null });
  el("views-section").addEventListener("toggle", () => views.shown());
  if (layout.mode() === "watch") { monitor.shown(); views.shown(); } // the sections opened before the page could listen
  el("monitor-section").addEventListener("toggle", () => { if (el("monitor-section").open) monitor.shown(); else monitor.hidden(); });
  runs = new Runs(el("exec-list"), canvas, {
    onNote: log,
    onIssues: (list) => checker.show(list),
    onStatusRun: (id, active) => { runState.follow(id); if (!active) runState.finish(); canvas.setRunActive(id !== null && active); },
    onMemoryRefusal: (details, reason) => memory.refusal(details, reason),
    onSelect: (id, active) => { live.setScope(id); if (id === null) monitor.showLive(); else monitor.showRun(id, active); },
    onOpen: (detail) => instance.enter(detail),
    onRunState: (running) => {
      el("btn-stop").hidden = !running;
      el("mode-watch").classList.toggle("running", running);
      views.running(running);
      memory.refreshLater();
    },
  });
  const library = new Library(
    { list: el("lib-list"), nameInput: el("lib-name"), saveBtn: el("lib-save") },
    doc,
    { onNote: log, onLoaded: () => canvas.fit() },
  );

  const arrangeAll = () => {
    const wires = [...doc.edges, ...doc.eventEdges].map((e) => [endpointHost(e.from_node), endpointHost(e.to_node)]);
    const place = arrange([...doc.nodes.keys()], wires, (uid) => canvas.views.get(uid)?.el.offsetHeight || 240, (uid) => canvas.views.get(uid)?.el.offsetWidth || 280);
    for (const [uid, at] of place) doc.moveNode(uid, at.x, at.y);
    canvas.fit();
  };
  // A graph from the command line has no positions: place it when it arrives.
  doc.on("reset", () => { if (isUnplaced([...doc.nodes.values()])) arrangeAll(); });
  new FileIO(
    { importBtn: el("file-import"), exportBtn: el("file-export"), input: el("file-input"), nameInput: el("lib-name") },
    doc,
    { onNote: log, onLoaded: () => canvas.fit() },
  );
  const starters = new StarterDialog(doc, { options: pickerOptions, note: log, onBuilt: () => canvas.fit() });
  el("btn-starter").addEventListener("click", () => starters.open());
  // the "More" menu closes after an action, on Escape and on a click anywhere else
  const more = el("ed-more");
  more.addEventListener("click", (event) => { if (event.target.closest(".ed-more-item")) more.open = false; });
  document.addEventListener("click", (event) => { if (!more.contains(event.target)) more.open = false; });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") more.open = false; });
  el("btn-arrange").addEventListener("click", arrangeAll);

  // A class with dynamic ports is asked for its shape when it appears, when the document is replaced,
  // and (debounced) when one of the params it depends on changes. The canvas owns the first three
  // (it creates and drops the views); settings are the graph's, so they are re-resolved here.
  const resolveAll = () => { for (const node of doc.nodes.values()) shapes.resolveNow(node); };
  doc.on("settings", () => resolveAll());
  // A background tab can have its timers and requests frozen mid-resolve. Asking
  // again for the nodes that never got an answer is what lets the card recover
  // without a reload. Ready nodes are left alone: a resolve can be costly.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState !== "visible") return;
    for (const node of doc.nodes.values()) {
      const { state } = shapes.stateOf(node.uid, node.class_name);
      if (state === "error" || state === "resolving") shapes.resolveNow(node);
    }
  });
  doc.on("change", () => {
    el("btn-run").disabled = instance.open || !doc.nodes.size;
    memory.refreshLater();
    checker.refreshLater();
  });
  doc.on("reset", () => setTimeout(() => { for (const uid of canvas.views.keys()) canvas.setRunInfo(uid, runState.of(uid)); }, 0));

  const restoreDraft = () => {
    const draft = readDraft();
    if (!draft) return;
    try {
      doc.load(draft);
      canvas.fit();
      log(`Restored your last canvas (${doc.nodes.size} nodes) from this browser.`);
    } catch (err) {
      log(`The kept canvas could not be restored: ${errText(err)}`, "warn");
    }
  };
  if (!appName) restoreDraft();
  saver = new DraftSaver(doc);
  window.addEventListener("pagehide", () => saver.flush());
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") saver.flush(); });
  el("btn-run").disabled = !doc.nodes.size;
  if (appName) {
    session = new AppSession({
      name: appName, doc, canvas, saver, bar: el("app-bar"), title: el("app-bar-title"), saveBtn: el("app-save"), backLink: el("app-back"),
      onNote: log,
    });
    if (!(await session.open())) { session = null; restoreDraft(); }
    el("btn-run").disabled = !doc.nodes.size;
  }
  if (!session) renderAppLinks(el("app-links"), { onNote: log });

  el("btn-validate").addEventListener("click", async () => {
    if (!doc.nodes.size) return log("Canvas is empty.", "warn");
    try {
      const answer = await api("/graphs/validate", { method: "POST", body: { graph: doc.runPayload() } });
      checker.show(answer.issues || []);
      await memory.refresh();
      log(answer.ok ? "Validation passed." : `Validation: ${answer.issues.length} issue(s).`, answer.ok ? "success" : "warn");
    } catch (err) {
      logError(err);
    }
  });
  el("btn-run").addEventListener("click", startRun);
  el("btn-stop").addEventListener("click", () => runs.stop());
  el("btn-wipe-exec").addEventListener("click", () => runs.wipe());
  el("btn-fit").addEventListener("click", () => canvas.fit());
  el("btn-clear").addEventListener("click", () => {
    if (!doc.nodes.size || !window.confirm("Clear the canvas?")) return;
    doc.clear();
    log("Canvas cleared.", "warn");
  });

  subscribeEvents({
    onEvent: (event) => runs.onEvent(event),
    onResync: (reason, first) => { if (!first) log(reason); runs.resync(); },
    onNotice: (message) => log(message, "error"),
    onError: (message) => log(message, "warn"),
  });

  runs.refresh();
  library.refresh();
  memory.refresh();
  checker.refreshLater();
  log("Graph editor (new) ready.");
}

boot();
