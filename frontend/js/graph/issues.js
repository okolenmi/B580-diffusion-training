/* ---------------------------------------------------------------------------
   graph/issues.js -- what the server's validation says, asked again after every change and sorted for the cards.

   `GraphChecker` keeps the list current (a short pause after the last edit, the newest answer wins). `groupByNode` and
   `tabOf` are the pure parts: which issues belong to which card, and which of its tabs holds the thing at fault.
   --------------------------------------------------------------------------- */

import { api } from "../lib/api.js";
import { tabOfHidden } from "./node_tabs.js";

/** `Map<uid, issue[]>`: errors first, so a card's first message is the worst one. */
export function groupByNode(issues) {
  const out = new Map();
  for (const issue of issues) {
    if (!issue.node_id) continue;
    if (!out.has(issue.node_id)) out.set(issue.node_id, []);
    out.get(issue.node_id).push(issue);
  }
  for (const list of out.values()) list.sort((a, b) => (b.severity === "error") - (a.severity === "error"));
  return out;
}

/** The tab of a node that holds what an issue points at (`param`: an addon id, an addon's `id.param`, or one of the node's own ports); null for a node-wide issue. */
export function tabOf(issue, shape, node) {
  if (!issue.param) return null;
  if (node.addons.some((a) => a.id === issue.param)) return "addons";
  return tabOfHidden(issue.param, shape, node);
}

export class GraphChecker {
  /** @param {{doc, onResult: (issues: object[]) => void, request?: Function, wait?: number}} deps */
  constructor({ doc, onResult, request = api, wait = 700 }) {
    this.doc = doc;
    this.onResult = onResult;
    this._request = request;
    this.wait = wait;
    this.issues = [];
    this._timer = null;
    this._seq = 0;
  }

  refreshLater() {
    clearTimeout(this._timer);
    this._timer = setTimeout(() => this.refresh(), this.wait);
  }

  async refresh() {
    clearTimeout(this._timer);
    const seq = ++this._seq;
    if (!this.doc.nodes.size) return this.show([]);
    try {
      const answer = await this._request("/graphs/validate", { method: "POST", body: { graph: this.doc.runPayload() } });
      if (seq === this._seq) this.show(answer.issues || []);
    } catch { /* the last list stays; the Validate button and a run say what went wrong with the request */ }
  }

  /** A list that came from elsewhere (the Validate button, a refused run) replaces the current one. */
  show(issues) {
    this._seq++;
    this.issues = issues;
    this.onResult(issues);
  }
}
