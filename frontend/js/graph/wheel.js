/* ---------------------------------------------------------------------------
   graph/wheel.js -- who gets the mouse wheel over the canvas.

   The wheel zooms the canvas, except over something that scrolls by itself: a list, a text box that overflows. Over those it scrolls
   them, and the canvas leaves the event alone. A scrollable element keeps the wheel even at its end, so a scroll that runs past the last
   item does not zoom the whole graph by surprise. Any control that scrolls needs nothing from its author: the rule reads the page.
   --------------------------------------------------------------------------- */

const scrolls = (element) => {
  const { overflowY } = getComputedStyle(element);
  return (overflowY === "auto" || overflowY === "scroll") && element.scrollHeight > element.clientHeight;
};

/** The element under `target` (inside `root`) that scrolls vertically and so keeps the wheel, or null: the canvas zooms. */
export function wheelOwner(target, root) {
  for (let node = target instanceof Element ? target : null; node && node !== root; node = node.parentElement) {
    if (scrolls(node)) return node;
  }
  return null;
}
