/* What the `compare` display reads from a frame: the grid of pictures a Training Samples node reports, cleaned up for drawing. */

/**
 * `frame[key]` is `{columns: [step, ...], rows: [{label, cells: [{path, full} | null, ...]}]}`. Returns the columns and the rows that are well formed, and a
 * signature that changes only when a column or a path does, so a page can tell whether to draw again.
 */
export function readGrid(frame, key) {
  const grid = frame ? frame[key] : null;
  const columns = Array.isArray(grid?.columns) ? grid.columns : [];
  const rows = Array.isArray(grid?.rows) ? grid.rows.filter((row) => row && Array.isArray(row.cells)) : [];
  return { columns, rows, signature: JSON.stringify([columns, rows.map((row) => row.cells)]) };
}
