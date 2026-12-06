/* ---------------------------------------------------------------------------
   board/monitor_plan.js -- the starting layout of a monitor view. Pure.

   Every display that is on by default, grouped (looks.js GROUPS), each group under a one-line heading, cards in the order of the
   graph's nodes and then of their declarations, sized by what their kind needs. Cards fill a row from the left and the next
   one that does not fit starts a new row; a group always starts on a fresh row. The result is a flat list of cards for a view
   (a view holds no containers), the same for the same graph every time.
   --------------------------------------------------------------------------- */

import { nodeRef, noteRef } from "./doc.js";
import { gridMetrics } from "./grid.js";
import { GROUPS, groupOf, minRows } from "./looks.js";
import { resolve } from "./layout.js";

/** The displays a new monitor starts with: those of the graph's nodes that are on by default, [{ref, descriptor, group}] in plan order. */
export function monitorDisplays(modules) {
  const found = [];
  for (const node of (modules && modules.nodes) || []) {
    if (!node.known) continue;
    for (const d of node.displays || []) {
      if (d.on_by_default !== false) found.push({ ref: nodeRef(node.id, "display", d.name), descriptor: d, group: groupOf(d) });
    }
  }
  return GROUPS.flatMap(([key]) => found.filter((f) => f.group === key));
}

/**
 * The cards of a new monitor view.
 * @param modules what POST /boards/modules returns  @param {{columns?: number, grid?: number}} board the view's grid
 * @param used ids already taken (the view's other cards)
 */
export function planMonitor(modules, { columns = 12, grid = 1 } = {}, used = new Set()) {
  const { rowPx, gapPx } = gridMetrics(grid);
  const taken = new Set(used);
  const mint = () => {
    let n = taken.size + 1;
    while (taken.has(`b${n}`)) n++;
    taken.add(`b${n}`);
    return `b${n}`;
  };
  const cards = [];
  let y = 0;
  let x = 0;
  let rowH = 0;
  let current = null;
  for (const { ref, descriptor, group } of monitorDisplays(modules)) {
    if (group !== current) {
      y += rowH;
      x = rowH = 0;
      current = group;
      cards.push({ id: mint(), ref: noteRef(`group-${group}`), x: 0, y, w: columns, h: grid, collapsed: false, title: null, style: "bare",
        options: { text: GROUPS.find(([key]) => key === group)[1], look: "heading" } });
      y += grid;
    }
    const w = Math.min(columns, Math.max(1, Math.round(((descriptor.size || [6, 4])[0] * columns) / 12)));
    const h = Math.max(((descriptor.size || [6, 4])[1]) * grid, minRows(descriptor, rowPx, gapPx));
    if (x + w > columns) {
      y += rowH;
      x = rowH = 0;
    }
    cards.push({ id: mint(), ref, x, y, w, h, collapsed: false, title: null, options: {} });
    x += w;
    rowH = Math.max(rowH, h);
  }
  return resolve(cards, columns);
}
