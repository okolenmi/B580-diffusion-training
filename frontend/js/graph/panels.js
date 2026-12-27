/* ---------------------------------------------------------------------------
   graph/panels.js -- the two read-only side panels: what the server found
   wrong with the graph (issues) and whether it will fit the card (memory).
   Every string reaches the DOM through textContent: holder names and
   messages come from a running graph and are never markup.
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { errText } from "../lib/errors.js";
import { describeRefusal, panelModel } from "../lib/memory_panel.js";
import { h } from "../lib/dom.js";

const pair = (label, value) => h("div", "mem-row", h("span", "text-dim", label), h("span", { text: value }));

export class IssuesPanel {
  /** @param {{onFocus: (issue: object) => void, labelOf?: (uid: string) => string}} hooks  `onFocus` gets the issue itself, to go to the node and the tab. */
  constructor(root, { onFocus, labelOf = (uid) => uid }) {
    this.root = root;
    this.onFocus = onFocus;
    this.labelOf = labelOf;
  }

  show(issues) {
    this.root.replaceChildren();
    if (!issues.length) return void this.root.append(h("div", "console-line success", "Graph is valid."));
    for (const issue of issues) {
      const line = h("div", `issue ${issue.severity === "error" ? "error" : "warn"}`, "");
      if (issue.node_id) {
        const chip = h("div", "issue-node", this.labelOf(issue.node_id));
        chip.title = "Go to this node";
        line.classList.add("clickable");
        line.addEventListener("click", () => this.onFocus(issue));
        line.append(chip);
      }
      line.append(h("span", { text: issue.message + (issue.param ? ` [${issue.param}]` : "") }));
      this.root.append(line);
    }
  }
}

export class MemoryPanel {
  constructor(root, doc, { onNote, wait = 400 }) {
    this.root = root;
    this.doc = doc;
    this.onNote = onNote;
    this.wait = wait;
    this._timer = null;
    this._seq = 0;
  }

  /** The answer depends on the live ledger, so it is asked again after every change and every run. */
  refreshLater() {
    clearTimeout(this._timer);
    this._timer = setTimeout(() => this.refresh(), this.wait);
  }

  async refresh() {
    if (!this.doc.nodes.size) return void this.root.replaceChildren(h("div", "console-line info", "Empty graph."));
    const seq = ++this._seq;
    try {
      const preview = await api("/graphs/memory-preview", { method: "POST", body: { graph: this.doc.runPayload() } });
      if (seq === this._seq) this.show(preview);
    } catch (err) {
      if (seq !== this._seq) return;
      this.show(null);
      this.onNote(`Memory preview unavailable: ${errText(err)}`, "warn");
    }
  }

  show(preview) {
    const model = panelModel(preview);
    this.root.replaceChildren();
    for (const [label, value] of model.settings) this.root.append(pair(label, value));
    this.root.append(h("div", `issue ${model.fit.level === "bad" ? "error" : model.fit.level}`, model.fit.headline));
    // the verdict's detail already says so when nothing has been measured: the peak line is shown only where it adds something
    const repeats = model.fit.verdict === "exploratory" && /^Never measured/.test(model.peak);
    this.root.append(h("div", "console-line info", model.fit.detail));
    if (!repeats) this.root.append(h("div", "console-line info", model.peak));
    for (const holder of model.holders) this.root.append(pair(holder.owner, `holds ${holder.mb}`));
  }

  refusal(details, reason) {
    const refusal = describeRefusal(details, reason);
    this.root.replaceChildren(h("div", "issue error", "Run refused"), h("div", "console-line info", refusal.headline));
    for (const [label, value] of refusal.rows) this.root.append(h("div", "mem-row", `${label}: ${value}`));
    for (const holder of refusal.holders) this.root.append(h("div", "mem-row", `${holder.owner} holds ${holder.mb}`));
  }
}
