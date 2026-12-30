/* ---------------------------------------------------------------------------
   shell.js -- mounts the application shell on EVERY page:
     * the icon rail (logo + Graph Editor / Dataset manager / Apps /
       System tracker / Help, Settings pinned at the
       bottom) -- icon-only, names ride along as hover tips;
     * the floating system console: a single resizable + draggable window
       that follows you across tabs, minimizable into a FAB at the bottom
       right corner. Its geometry and minimized state persist in
       localStorage, so all tabs agree on it. What it shows is the
       server's journal (console/), the same on every page and across
       reloads.

   Contract with pages:
     * load this module FIRST (before the page's view module): it starts
       the journal client that log() writes through.
     * body gets the `has-rail` class; layout offset is pure CSS
       (shell.css), pages never hardcode rail dimensions.
     * active rail item is derived from location.pathname -- no page
       passes anything.

   Imports: only the console and lib/, which need nothing of any page.
--------------------------------------------------------------------------- */

import { ConsoleView } from "./console/console_view.js";
import { h } from "./lib/dom.js";
import { icon } from "./lib/icons.js";
import { CONSOLE_ATTENTION, journal } from "./lib/journal_client.js";
import { readJson, writeJson } from "./lib/storage.js";
import { api } from "./lib/api.js";

/* ---- rail --------------------------------------------------------------- */

/* Order is the product spec (M8d): main tabs top, Settings at the end. */
const MAIN_ITEMS = [
  { id: "graph", href: "/graph", label: "Graph Editor", icon: "graph" },
  { id: "datasets", href: "/datasets", label: "Dataset manager", icon: "layers" },
  { id: "apps", href: "/apps", label: "Apps", icon: "template" },
  { id: "compare", href: "/compare", label: "Compare runs", icon: "compare" },
  { id: "tracker", href: "/", label: "System tracker", icon: "pulse" },
  { id: "help", href: "/help", label: "Help", icon: "help" },
];
/* Shown first, only while the installation is not finished. */
const SETUP_ITEM = { id: "setup", href: "/setup", label: "Setup", icon: "setup" };
/* What stays usable until setup is finished: setup itself, and the page that explains things. Nothing else can work without the packages. */
const OPEN_BEFORE_SETUP = new Set(["setup", "help"]);
const BOTTOM_ITEMS = [
  { id: "settings", href: "/settings", label: "Settings", icon: "sliders" },
];

function activeRailId() {
  const path = location.pathname;
  if (path === "/") return "tracker";
  if (path.startsWith("/graph")) return "graph";
  if (path.startsWith("/apps")) return "apps";
  if (path.startsWith("/datasets")) return "datasets";
  if (path.startsWith("/compare")) return "compare";
  if (path.startsWith("/help")) return "help";
  if (path.startsWith("/settings")) return "settings";
  if (path.startsWith("/setup")) return "setup";
  return null; // sub-pages (run detail, monitor, config) have no rail entry
}

/* Line weight of the rail's icons: they are drawn larger than a page's, so a lighter line reads the same. */
const railIcon = (name) => icon(name, 21, 1.75);

function railItem(item, activeId, locked) {
  const tip = (text) => h("span", { class: "rail-tip", text });
  if (locked && !OPEN_BEFORE_SETUP.has(item.id)) {
    return h("span", { class: "rail-item locked", "data-rail": item.id, "aria-disabled": "true", "aria-label": `${item.label} (locked until setup is finished)` },
      railIcon(item.icon), tip(`${item.label} -- locked until setup is finished`));
  }
  const active = item.id === activeId;
  return h("a", { class: active ? "rail-item active" : "rail-item", "data-rail": item.id, href: item.href, "aria-label": item.label, "aria-current": active ? "page" : null },
    railIcon(item.icon), tip(item.label));
}

/* ``setup`` is the installer's state as the server reports it: null until known, which renders the ordinary rail. */
function railParts(setup) {
  const activeId = activeRailId();
  const needsSetup = Boolean(setup) && setup.setup_open;
  const group = (items, extra = "") => h("div", `rail-group${extra}`, items.map((item) => railItem(item, activeId, needsSetup)));
  const logo = needsSetup
    ? h("span", { class: "rail-logo", "aria-hidden": "true" }, icon("bolt", 20))
    : h("a", { class: "rail-logo", href: "/", "aria-label": "Distillation -- home" }, icon("bolt", 20));
  return [logo, group(needsSetup ? [SETUP_ITEM, ...MAIN_ITEMS] : MAIN_ITEMS), group(BOTTOM_ITEMS, " rail-bottom")];
}

/* While setup is unfinished every page but Setup and Help sends the visitor to Setup, and the rail follows the server, so the lock
   lifts and the Setup entry disappears without a reload. */
async function syncRail(nav) {
  let setup = null;
  try {
    setup = await api("/installer/state");
  } catch (err) {
    console.warn("shell: installer state unavailable, showing the ordinary rail", err);
  }
  if (setup && setup.setup_open && !OPEN_BEFORE_SETUP.has(activeRailId())) {
    window.location.replace("/setup");
    return;
  }
  nav.replaceChildren(...railParts(setup));
  if (setup && setup.setup_open) setTimeout(() => syncRail(nav), 3000);
}

function mountRail() {
  const nav = h("nav", { class: "rail", "aria-label": "Main navigation" }, railParts(null));
  document.body.prepend(nav);
  document.body.classList.add("has-rail");
  syncRail(nav);
}

/* ---- floating console ---------------------------------------------------- */

const STORE_KEY = "shell.console.v1";

const loadGeometry = () => readJson(STORE_KEY);

const saveGeometry = (state) => writeJson(STORE_KEY, state);

/** The console window and the button it docks into; returns the parts the code works with. */
function consoleParts() {
  const filter = h("select", { class: "fconsole-filter", id: "fconsole-filter", "aria-label": "Show" });
  const copy = h("button", { class: "fconsole-text-btn", id: "fconsole-copy", type: "button", title: "Copy the lines shown" }, "Copy");
  const clear = h("button", { class: "fconsole-text-btn", id: "fconsole-clear", type: "button", title: "Hide what is shown now; the history stays on the server" }, "Clear");
  const minBtn = h("button", { class: "fconsole-btn", id: "fconsole-min", type: "button", "aria-label": "Minimize console" }, "–");
  const head = h("div", { class: "fconsole-head", id: "fconsole-head" }, h("span", { class: "fconsole-title" }, "System console"), filter, copy, clear, minBtn);
  const lines = h("div", { class: "console-lines", id: "console-output" });
  const win = h("div", { class: "fconsole", id: "fconsole", role: "log", "aria-label": "System console" }, head, lines);
  const fab = h("button", { class: "fconsole-fab", id: "fconsole-fab", type: "button", "aria-label": "Show system console", hidden: true }, icon("terminal", 22, 1.75));
  return { win, head, lines, filter, copy, clear, minBtn, fab };
}

function mountConsole() {
  const { win, head, lines, filter, copy, clear, minBtn, fab } = consoleParts();
  document.body.append(win, fab);

  const view = new ConsoleView(
    { lines, filter, clear, copy },
    { isOpen: () => !win.hidden, onUnread: (n) => { fab.dataset.unread = n ? String(Math.min(n, 99)) : ""; } },
  );
  journal.subscribe((batch, info) => view.add(batch, info));

  const state = Object.assign(
    { w: 440, h: 250, x: null, y: null, min: true },
    loadGeometry() || {},
  );

  const clamp = () => {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    state.w = Math.min(Math.max(state.w, 260), Math.max(vw - 80, 260));
    state.h = Math.min(Math.max(state.h, 130), Math.max(vh - 60, 130));
    if (state.x === null || state.y === null) {
      // default: bottom-right, clear of the rail
      state.x = vw - state.w - 16;
      state.y = vh - state.h - 16;
    }
    state.x = Math.min(Math.max(state.x, 0), Math.max(vw - state.w, 0));
    state.y = Math.min(Math.max(state.y, 0), Math.max(vh - state.h, 0));
  };

  const apply = () => {
    win.style.left = `${state.x}px`;
    win.style.top = `${state.y}px`;
    win.style.width = `${state.w}px`;
    win.style.height = `${state.h}px`;
    win.hidden = state.min;
    fab.hidden = !state.min;
  };

  clamp();
  apply();

  const persist = () => saveGeometry(state);

  /* minimize <-> FAB: the console never disappears, it docks. Docked on a first visit so it does not cover the inspector. */
  minBtn.addEventListener("click", () => {
    state.min = true;
    apply();
    persist();
  });
  const open = () => {
    state.min = false;
    apply();
    persist();
    view.seen();
  };
  fab.addEventListener("click", open);
  // An error line opens the docked console; an open one is left alone.
  window.addEventListener(CONSOLE_ATTENTION, () => { if (state.min) open(); });

  /* drag by the header (the minimize button stays clickable).
     Start from the element's LIVE position, not persisted state: stored
     geometry can go stale after a native resize, and starting from a stale
     state made the window jump on the first move. */
  head.addEventListener("pointerdown", (ev) => {
    if (ev.target.closest("button")) return;
    const grabX = ev.clientX;
    const grabY = ev.clientY;
    const startX = win.offsetLeft;
    const startY = win.offsetTop;
    head.setPointerCapture(ev.pointerId);
    const move = (e2) => {
      state.x = startX + (e2.clientX - grabX);
      state.y = startY + (e2.clientY - grabY);
      clamp();
      apply();
    };
    const up = () => {
      head.removeEventListener("pointermove", move);
      head.removeEventListener("pointerup", up);
      persist();
    };
    head.addEventListener("pointermove", move);
    head.addEventListener("pointerup", up);
  });

  /* native CSS resize (resize: both) -- keep state in sync.
     Read BORDER-BOX metrics (offset*): apply() writes border-box
     width/height, so reading clientWidth (which excludes the border) and
     writing it back shrank the window by 2px on every observer/move
     round-trip -- the window visibly shrank each time it was dragged.
     No clamping here: clamping stored x without moving the element made
     the next move() snap; the drag path clamps on its own. */
  new ResizeObserver(() => {
    if (state.min) return;
    const width = win.offsetWidth;
    const height = win.offsetHeight;
    if (width && height && (width !== state.w || height !== state.h)) {
      state.w = width;
      state.h = height;
      persist();
    }
  }).observe(win);

  /* keep a moved/resized window reachable after viewport changes */
  window.addEventListener("resize", () => {
    clamp();
    apply();
  });
}

/* ---- boot ---------------------------------------------------------------- */

mountRail();
mountConsole();
journal.start();
