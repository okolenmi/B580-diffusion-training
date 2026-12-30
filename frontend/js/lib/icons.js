/* lib/icons.js -- the app's line icons, one set for every page, drawn as inline SVG so they follow the text colour (no font, no
   sprite to fetch). A shape is a path's `d`, or `[tag, attributes]` for anything else. */

import { svg } from "./dom.js";

const GEAR_TEETH = "M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z";
const circle = (cx, cy, r) => ["circle", { cx, cy, r }];
const rect = (x, y, width, height, rx) => ["rect", { x, y, width, height, rx }];

const SHAPES = {
  /* the rail */
  bolt: ["M13.2 2 5 13.6h5.1L9.4 22l8.6-11.8h-5.3L13.2 2Z"],
  graph: [circle(6, 6.5, 2.4), circle(17.8, 7.5, 2.4), circle(12, 17.8, 2.4), "M8.3 7 10.4 15.6M16.2 9.4 13.6 16.1M8.4 6.7h7"],
  layers: ["M12 3.2 3.4 7.4 12 11.6l8.6-4.2L12 3.2Z", "M3.4 12.1 12 16.3l8.6-4.2", "M3.4 16.7 12 20.9l8.6-4.2"],
  compare: [rect(3.5, 4.5, 7, 15, 1.5), rect(13.5, 4.5, 7, 15, 1.5)],
  template: [rect(3.5, 3.5, 17, 17, 2.5), "M3.5 9.2h17M9.6 9.2v11.3"],
  pulse: ["M3 12h3.8l2.3-5.6 3.9 11.2 2.3-5.6H21"],
  help: [circle(12, 12, 8.6), "M9.7 9.6a2.4 2.4 0 1 1 3.5 2.1c-.8.5-1.2 1-1.2 1.9", ["path", { d: "M12 16.8h.01", "stroke-width": 2.4 }]],
  sliders: ["M4 7.5h9M19.5 7.5h.5M4 16.5h3.5M13.5 16.5H20", circle(16, 7.5, 2.4), circle(10, 16.5, 2.4)],
  setup: ["M12 3.5v11.2M7.6 10.6l4.4 4.4 4.4-4.4", "M4.5 16.5v2.2c0 .9.7 1.6 1.6 1.6h11.8c.9 0 1.6-.7 1.6-1.6v-2.2"],
  terminal: [rect(3, 4.6, 18, 14.8, 2.5), "m7.6 10.2 2.4 2.1-2.4 2.1M13 14.4h3.6"],
  /* inside pages */
  search: [circle(11, 11, 7), "M21 21l-4.3-4.3"],
  x: ["M18 6L6 18", "M6 6l12 12"],
  check: ["M20 6L9 17l-5-5"],
  plus: ["M12 5v14", "M5 12h14"],
  more: [circle(5, 12, 1.2), circle(12, 12, 1.2), circle(19, 12, 1.2)],
  left: ["M15 18l-6-6 6-6"],
  right: ["M9 18l6-6-6-6"],
  import: ["M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4", "M17 8l-5-5-5 5", "M12 3v12"],
  trash: ["M3 6h18", "M8 6V4h8v2", "M19 6l-1 14H6L5 6"],
  image: [rect(3, 3, 18, 18, 2), circle(8.5, 8.5, 1.5), "M21 15l-5-5L5 21"],
  database: ["M12 3c4.4 0 8 1.3 8 3s-3.6 3-8 3-8-1.3-8-3 3.6-3 8-3z", "M4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6", "M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"],
  info: [circle(12, 12, 9), "M12 11v5", "M12 8h.01"],
  sparkle: ["M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z", "M19 16l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z"],
  gear: [circle(12, 12, 3), GEAR_TEETH],
};

/** Drawn solid rather than as a line. */
const SOLID = new Set(["bolt"]);

/** @returns {SVGElement} */
export function icon(name, size = 16, stroke = 2) {
  const paint = SOLID.has(name) ? { fill: "currentColor" }
    : { fill: "none", stroke: "currentColor", "stroke-width": stroke, "stroke-linecap": "round", "stroke-linejoin": "round" };
  return svg("svg", { viewBox: "0 0 24 24", width: size, height: size, ...paint, "aria-hidden": "true", class: "ico" },
    ...SHAPES[name].map((shape) => (typeof shape === "string" ? svg("path", { d: shape }) : svg(...shape))));
}
