/* ---------------------------------------------------------------------------
   board/fit_grid.js -- how many columns a grid of equal pictures needs to look largest in a box of a given size.
   --------------------------------------------------------------------------- */

/**
 * @param {{count: number, aspect: number, width: number, height: number, gap?: number, caption?: number}} box
 *   `aspect` is width / height of one picture; `caption` is the height of the line under each one.
 * @returns {{cols: number, rows: number, size: number}} the columns (fewer on a tie), the rows they make and the width a picture gets.
 */
export function fitColumns({ count, aspect, width, height, gap = 0, caption = 0 }) {
  let best = { cols: 1, rows: Math.max(count, 1), size: -1 };
  for (let cols = 1; cols <= Math.max(count, 1); cols++) {
    const rows = Math.ceil(Math.max(count, 1) / cols);
    const cell = (width - gap * (cols - 1)) / cols;
    const tall = (height - gap * (rows - 1)) / rows - caption;
    const size = Math.min(cell, tall * aspect);
    if (size > best.size + 0.5) best = { cols, rows, size };
  }
  return best;
}
