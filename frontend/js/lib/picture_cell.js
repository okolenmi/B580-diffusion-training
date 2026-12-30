/* lib/picture_cell.js -- a picture as a cell of an XY plot: the whole picture in a square, a click opens it in full. Styles: style.css. */

import { h } from "./dom.js";

/** @param {string|null} src  what the cell shows; null where there is no picture.  @param {string} [href]  what a click opens. */
export function pictureCell(src, href = src) {
  if (!src) return h("div", "xy-picture is-missing");
  return h("a", { class: "xy-picture", href, target: "_blank", rel: "noopener" }, h("img", { loading: "lazy", src, alt: "" }));
}
