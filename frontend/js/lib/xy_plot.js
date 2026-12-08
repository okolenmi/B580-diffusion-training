/* ---------------------------------------------------------------------------
   lib/xy_plot.js -- a table of cells with a header on each axis, for results that arrive round by round.

   Columns (x) are what stays the same: a prompt and a seed. Rows (y) are what grows: a step. The headers can be active (sticky), so
   the prompt stays above the pictures and the step beside them however far the table is scrolled; a plot that follows keeps the newest
   row in view as rounds arrive, until the person scrolls away from the end, and again once they come back to it.

   The plot knows nothing about pictures: `cell(item)` makes the node of one cell, `header` shapes a header. A row is drawn once and left
   alone while its cells are the same, so a round arriving does not make the older pictures flash.
   --------------------------------------------------------------------------- */

const NEAR_END_PX = 24;

/** @typedef {{key: string, label: string, title?: string}} Header */

export class XYPlot {
  /**
   * @param {{cell: (item: any) => Node, headers?: {x?: boolean, y?: boolean}, follow?: boolean}} options
   *   `headers` says which headers stay in view (both by default); `follow` keeps the newest row in view (on by default).
   */
  constructor({ cell, headers = {}, follow = true }) {
    this.cell = cell;
    this.following = follow;
    this.table = document.createElement("div");
    this.table.className = "xy-table";
    this.el = document.createElement("div");
    this.el.className = "xy-plot";
    this.el.append(this.table);
    this.setHeaders(headers);
    this.columns = [];                // keys, as drawn
    this.rows = new Map();            // row key -> {nodes: [label, ...cells], sig}
    this.fresh = true;
    this.moving = false;              // a scroll the plot made itself is not the person leaving the end
    this.el.addEventListener("scroll", () => {
      if (!this.moving) this.following = this.atEnd();
    }, { passive: true });
  }

  /** Which headers stay in view while the table scrolls. A developer's choice per place the plot is used, not the person's. */
  setHeaders({ x = true, y = true } = {}) {
    this.el.classList.toggle("is-sticky-x", x);
    this.el.classList.toggle("is-sticky-y", y);
  }

  atEnd() {
    return this.el.scrollTop + this.el.clientHeight >= this.el.scrollHeight - NEAR_END_PX;
  }

  /**
   * @param {{columns: Header[], rows: (Header & {cells: any[]})[]}} model
   * Rows go in the order given; one that is new is added, one whose cells changed is redrawn, one that is gone is removed.
   */
  update({ columns, rows }) {
    if (!columns.length || !rows.length) { this.clear(); return; }
    const sameColumns = columns.length === this.columns.length && columns.every((c, i) => c.key === this.columns[i]);
    if (!sameColumns) this.rebuild(columns);
    const wanted = new Set(rows.map((r) => r.key));
    for (const [key, entry] of this.rows) {
      if (wanted.has(key)) continue;
      entry.nodes.forEach((node) => node.remove());
      this.rows.delete(key);
    }
    const newest = rows[rows.length - 1].key;
    const grew = rows.some((r) => !this.rows.has(r.key));
    for (const row of rows) this.place(row, row.key === newest);
    if (this.fresh || (grew && this.following)) this.toEnd();
    this.fresh = false;
  }

  clear() {
    this.table.replaceChildren();
    this.columns = [];
    this.rows.clear();
    this.fresh = true;
  }

  rebuild(columns) {
    this.table.replaceChildren();
    this.rows.clear();
    this.columns = columns.map((c) => c.key);
    this.table.style.setProperty("--xy-columns", String(columns.length));
    this.table.append(this.node("xy-corner"));
    for (const column of columns) {
      const head = this.node("xy-head-x", column.label);
      head.title = column.title || column.label;
      this.table.append(head);
    }
  }

  place(row, newest) {
    const sig = JSON.stringify(row.cells);
    const known = this.rows.get(row.key);
    let label;
    if (known && known.sig === sig) { known.nodes[0].classList.toggle("is-newest", newest); return; }
    if (known) { label = known.nodes[0]; known.nodes.slice(1).forEach((node) => node.remove()); }
    else {
      label = this.node("xy-head-y", row.label);
      label.title = row.title || row.label;
      this.table.append(label);
    }
    label.classList.toggle("is-newest", newest);
    const cells = row.cells.map((item) => this.cell(item));
    let after = label;
    for (const node of cells) { after.after(node); after = node; }
    this.rows.set(row.key, { nodes: [label, ...cells], sig });
  }

  toEnd() {
    this.moving = true;
    this.el.scrollTop = this.el.scrollHeight;
    requestAnimationFrame(() => { this.moving = false; });
  }

  node(className, text = "") {
    const node = document.createElement("div");
    node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  destroy() {
    this.clear();
  }
}
