/* The library of apps (/apps): the "new app" form (empty, or a copy of a saved graph) and the grid of existing apps. */

import { api } from "../lib/api.js";
import { el, h, showMessage } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { plural } from "../lib/format.js";

const enc = encodeURIComponent;

export async function showList() {
  el("view-list").hidden = false;
  el("view-page").hidden = true;
  try {
    const [apps, library] = await Promise.all([api("/apps"), api("/graphs/library")]);
    renderNewForm(library.graphs || [], new Set((apps.apps || []).map((t) => t.name)));
    renderCards(apps.apps || []);
  } catch (err) {
    const box = el("list-state");
    box.hidden = false;
    box.textContent = `Could not load apps: ${errText(err)}`;
  }
}

function renderNewForm(graphs, taken) {
  const select = el("new-graph");
  select.replaceChildren(h("option", { value: "", text: "An empty app" }),
    ...graphs.map((g) => h("option", { value: g.name, text: `A copy of ${g.name} (${g.node_count} nodes)` })));
  const create = el("btn-new");

  const go = () => {
    const nm = el("new-name").value.trim();
    if (!nm) return showMessage("new-error", "Give it a name.");
    if (taken.has(nm)) return showMessage("new-error", `"${nm}" already exists — pick another name or open the existing one.`);
    showMessage("new-error", "");
    location.href = `/apps/${enc(nm)}?new=1${select.value ? `&graph=${enc(select.value)}` : ""}`;
  };
  create.onclick = go;
  el("new-name").onkeydown = (e) => { if (e.key === "Enter") go(); };
}

function renderCards(items) {
  el("list-state").hidden = items.length > 0;
  el("list-state").textContent = "Nothing here yet — create an app above.";
  el("list-apps").hidden = items.length === 0;
  const grid = el("grid-apps");
  grid.replaceChildren(...items.map((t) => h("a", { class: "app-card", href: `/apps/${enc(t.name)}` },
    h("div", { class: "app-card-name", text: t.name }),
    h("div", { class: "app-card-desc", text: t.description || "" }),
    h("div", { class: "app-card-meta", text: `v${t.version} · ${plural(t.card_count, "card")} · ${t.node_count ? plural(t.node_count, "node") : "no graph yet"} · ${new Date(t.updated_at).toLocaleDateString()}` }))));
}
