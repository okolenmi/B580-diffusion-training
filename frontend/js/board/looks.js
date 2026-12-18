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

/**
 * What each kind of display is made of and how much room it takes when its author says nothing: the container it sits in, its width in
 * the 12 columns, and the least height (px) it reads at. A `fit` container takes the height of its content; the others keep `px`.
 *   meter    a bar or a number: compact, packs beside others
 *   readout  a list of values: content height, its name above
 *   plot     a chart: needs height to read, can be dragged taller
 *   console  text a node writes (a status sentence, a log): a dark monospace box; its name runs in line with the text; a long log keeps its
 *            height and scrolls
 *   picture  images at their real size: the full row, grows with what it holds
 */
export const LOOKS = {
  progress: { container: "meter", span: 12, px: 56, fit: true },
  scalar: { container: "meter", span: 3, px: 84, fit: true },
  line: { container: "console", span: 12, px: 40, fit: true },
  result: { container: "readout", span: 4, px: 110, fit: true },
  status: { container: "console", span: 12, px: 110, fit: true },
  queue: { container: "readout", span: 6, px: 110, fit: true },
  history: { container: "readout", span: 12, px: 220, fit: false },
  text: { container: "console", span: 12, px: 200, fit: false },
  chart: { container: "plot", span: 6, px: 340, fit: false },
  bars: { container: "plot", span: 6, px: 200, fit: false },
  image: { container: "picture", span: 12, px: 300, fit: true },
  compare: { container: "picture", span: 12, px: 340, fit: true },
};
/** The title tab and padding of a board card around a display. */
const BOARD_CHROME_PX = 40;
const UNKNOWN = { container: "readout", span: 6, px: 174, fit: false };

/** The look of a display's kind. */
export const lookOf = (descriptor) => LOOKS[descriptor && descriptor.kind] || UNKNOWN;

/** The least height, in pixels, a card of this kind is useful at (controls and legend included). */
const minPx = (descriptor) => lookOf(descriptor).px;

/** Whether a display's card grows with what it holds (a picture, a grid of them) instead of keeping a fixed height. */
export const flows = (descriptor) => lookOf(descriptor).container === "picture";

/** Whether a display's name runs in line with its content (a bar, a console) instead of sitting above it. */
export const inlineLabel = (descriptor) => descriptor?.kind === "progress" || containerOf(descriptor) === "console";

/** The container a display sits in: meter, readout, plot, console or picture. */
export const containerOf = (descriptor) => lookOf(descriptor).container;

/** [columns of 12, rows] a display asks for: its author's `size` when given, else what its kind takes (rows from the kind's height). */
export function sizeOf(descriptor) {
  if (descriptor && Array.isArray(descriptor.size)) return descriptor.size;
  return [lookOf(descriptor).span, Math.max(1, Math.ceil((lookOf(descriptor).px - MONITOR_CHROME_PX) / MONITOR_ROW_PX))];
}

/** Pixels the node monitor gives one grid row, and what each cell spends on its own title and padding. */
const MONITOR_ROW_PX = 36;
const MONITOR_CHROME_PX = 30;

/** The height in pixels of a display's cell in the node monitor: what its size asks for, never less than its kind needs; a `fit` kind needs no more than its minimum and grows with its content. */
export function monitorPx(descriptor) {
  const asked = sizeOf(descriptor)[1] * MONITOR_ROW_PX + MONITOR_CHROME_PX;
  return lookOf(descriptor).fit ? minPx(descriptor) : Math.max(asked, minPx(descriptor));
}

/** The rows a display needs on a board whose rows are `rowPx` tall with `gapPx` between them (grid.js gridMetrics). */
export function minRows(descriptor, rowPx, gapPx) {
  // a bar or a sentence is given its content's height; on a board the card's title tab and padding come on top of it
  const px = minPx(descriptor) + (lookOf(descriptor).fit && !flows(descriptor) ? BOARD_CHROME_PX : 0);
  return Math.max(1, Math.ceil((px + gapPx) / (rowPx + gapPx)));
}
