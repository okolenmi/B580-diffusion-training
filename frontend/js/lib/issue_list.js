/* lib/issue_list.js -- one line per thing the server found wrong with a graph, for the editor's Issues panel and an app's page.
   Messages come from a running graph, so they only ever reach the page as text. */

import { h } from "./dom.js";

/**
 * @param {{severity: string, message: string, node_id?: string, param?: string}} issue
 * @param {{labelOf?: (uid: string) => string, onFocus?: (issue: object) => void}} options  `onFocus` makes a node's line lead to it.
 */
export function issueLine(issue, { labelOf = (uid) => uid, onFocus = null } = {}) {
  const line = h("div", `issue ${issue.severity === "error" ? "error" : "warn"}`);
  if (issue.node_id) {
    const chip = h("div", "issue-node", labelOf(issue.node_id));
    line.append(chip);
    if (onFocus) {
      chip.title = "Go to this node";
      line.classList.add("clickable");
      line.addEventListener("click", () => onFocus(issue));
    }
  }
  line.append(h("span", { text: issue.message + (issue.param ? ` [${issue.param}]` : "") }));
  return line;
}
