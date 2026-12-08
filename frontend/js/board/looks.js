/* ---------------------------------------------------------------------------
   board/looks.js -- how a display should look: the group it belongs to and the room its kind needs. Pure.

   A display module declares a `group` (backend graph/modules.py GROUPS), a `kind` and a `size` in grid units. The size says how
   much room the author wants; the kind says how little still reads: a chart squeezed under a few hundred pixels is a flat line
   once its controls and legend have taken their share. Every place that gives a display room (the node monitor, a new monitor
   view, a card added from the tray) asks this file, so the answer is the same everywhere.
   --------------------------------------------------------------------------- */

/** The groups, in the order a monitor lists them: [key, title]. The keys are backend/graph/modules.py GROUPS. */
export const GROUPS = [["overview", "Overview"], ["loss", "Loss"], ["speed", "Speed"], ["memory", "Memory"], ["pictures", "Pictures"], ["files", "Files"]];

const KEYS = new Set(GROUPS.map(([key]) => key));

/** The group of a display descriptor; a descriptor without a known one is part of the overview. */
export const groupOf = (descriptor) => (descriptor && KEYS.has(descriptor.group) ? descriptor.group : "overview");

/** The least height, in pixels, a card of this kind is useful at (controls and legend included). */
const MIN_PX = { chart: 340, bars: 200, scalar: 84, progress: 64, line: 40, result: 110, image: 300, compare: 340, text: 160, status: 110, history: 220, queue: 110 };

/** Whether a display's card grows with what it holds (a picture, a grid of them) instead of keeping the height its size asks for. */
export const flows = (descriptor) => descriptor.kind === "image" || descriptor.kind === "compare";

/** Pixels the node monitor gives one grid row, and what each cell spends on its own title and padding. */
const MONITOR_ROW_PX = 36;
const MONITOR_CHROME_PX = 30;

/** The height in pixels of a display's cell in the node monitor: what its size asks for, never less than its kind needs. */
export function monitorPx(descriptor) {
  const asked = (descriptor.size ? descriptor.size[1] : 4) * MONITOR_ROW_PX + MONITOR_CHROME_PX;
  return Math.max(asked, MIN_PX[descriptor.kind] || 0);
}

/** The rows a display needs on a board whose rows are `rowPx` tall with `gapPx` between them (grid.js gridMetrics). */
export function minRows(descriptor, rowPx, gapPx) {
  const px = MIN_PX[descriptor.kind] || 0;
  return Math.max(1, Math.ceil((px + gapPx) / (rowPx + gapPx)));
}
