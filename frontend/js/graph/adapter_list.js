/* ---------------------------------------------------------------------------
   graph/adapter_list.js -- the control of a list of adapters (`ui.widget: "adapter_list"`): one row per adapter with an on/off box,
   its name, a strength and move/remove buttons, and an **Add** button that opens a SearchPicker over the files the server lists,
   so no file name is ever typed. The value is [{file, strength, on}] (lib/adapter_rows.js).
   The rows are `listRow`s: they keep the name readable at any width of the node.
   --------------------------------------------------------------------------- */

import { addRow, moveBy, patchAt, removeAt, rowsOf, splitName } from "../lib/adapter_rows.js";
import { actionButton, listRow, numberField } from "./list_row.js";
import { SearchPicker } from "./search_picker.js";

const make = (tag, className, attrs = {}) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  Object.assign(node, attrs);
  return node;
};

export function adapterListControl(spec, { value, onCommit, options, note }) {
  let rows = rowsOf(value);
  const root = make("div", "adl");
  const list = make("div", "adl-rows");
  const add = make("button", "btn btn-secondary btn-small adl-add", { type: "button", textContent: "+ Add adapter" });
  const picker = new SearchPicker({
    placeholder: "Search the adapters folder…",
    load: () => (options ? options() : []),
    describe: (file) => { const { folder, base } = splitName(file); return { title: base, detail: folder }; },
    skip: () => rows.map((r) => r.file),
    empty: "No adapter files found",
    pick: (file) => commit(addRow(rows, file)),
  });
  root.append(list, add, picker.el);

  const commit = (next) => {
    rows = next;
    onCommit(rows.length ? rows : undefined);
    draw();
  };

  function drawRow(r, i) {
    const on = make("input", "", { type: "checkbox", checked: r.on, title: "Use this adapter" });
    on.addEventListener("change", () => commit(patchAt(rows, i, { on: on.checked })));
    const { folder, base } = splitName(r.file);
    return listRow({
      lead: on, title: base, detail: folder, off: !r.on, hint: r.file,
      fields: [numberField({ value: r.strength, title: "Strength", onCommit: (n) => commit(patchAt(rows, i, { strength: n })),
                             onRefuse: () => note?.("Strength must be a number.", "warn") })],
      actions: [
        actionButton("↑", "Move up", () => commit(moveBy(rows, i, -1)), { disabled: i === 0 }),
        actionButton("↓", "Move down", () => commit(moveBy(rows, i, 1)), { disabled: i === rows.length - 1 }),
        actionButton("✕", "Remove", () => commit(removeAt(rows, i))),
      ],
    });
  }

  function draw() {
    list.replaceChildren(...(rows.length ? rows.map(drawRow) : [make("div", "adl-empty", { textContent: "No adapters" })]));
    if (picker.isOpen) picker.draw();
  }

  add.addEventListener("click", () => picker.toggle());
  draw();
  return root;
}
