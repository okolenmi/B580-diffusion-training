/* ---------------------------------------------------------------------------
   graph/list_row.js -- one row of a list control, laid out to stay readable in a narrow node.

   A row has a lead (a switch), a title with a dimmer detail under it, fields (a strength) and actions (move, remove). The parts sit
   in a grid that keeps the title at the full width of the row whatever the width of the node: wide, the fields sit under the title
   and the actions beside it; narrow, the actions drop under it too (css/style.css `.lr`, by the width of the list, not of the page).
   Controls that list things (adapters now; layers, tags, prompts later) build their rows from this instead of laying out their own.
   --------------------------------------------------------------------------- */

const make = (tag, className, attrs = {}) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  Object.assign(node, attrs);
  return node;
};

/** A small square button for a row's actions. */
export function actionButton(glyph, title, onClick, { disabled = false } = {}) {
  const button = make("button", "lr-btn", { type: "button", textContent: glyph, title, disabled });
  button.setAttribute("aria-label", title);
  button.addEventListener("click", onClick);
  return button;
}

/** A number field with a prefix glyph (`×0.80`), committing on change. `parse` gives the number or null to refuse the text. */
export function numberField({ value, step = 0.05, title, prefix = "×", onCommit, onRefuse }) {
  const wrap = make("label", "lr-field", { title });
  const input = make("input", "cfg-input lr-number", { type: "number", step: String(step), value: String(value) });
  input.addEventListener("change", () => {
    const n = parseFloat(input.value);
    if (Number.isNaN(n)) { input.value = String(value); onRefuse?.(); return; }
    onCommit(n);
  });
  wrap.append(make("span", "lr-prefix", { textContent: prefix }), input);
  return wrap;
}

/**
 * @param {{lead?: HTMLElement, title: string, detail?: string, fields?: HTMLElement[], actions?: HTMLElement[], off?: boolean, hint?: string}} parts
 * @returns {HTMLElement}
 */
export function listRow({ lead, title, detail = "", fields = [], actions = [], off = false, hint }) {
  const row = make("div", `lr${off ? " is-off" : ""}`);
  if (hint) row.title = hint;
  const parts = {
    lead: lead || make("span", "lr-lead"),
    title: make("div", "lr-title", { textContent: title }),
    detail: make("div", "lr-detail", { textContent: detail }),
    fields: make("div", "lr-fields"),
    actions: make("div", "lr-actions"),
  };
  parts.fields.append(...fields);
  parts.actions.append(...actions);
  for (const [area, node] of Object.entries(parts)) { node.classList.add(`lr-${area}-area`); row.append(node); }
  return row;
}
