/* datasets/caption_edit.js -- what a caption operation will do, said before it is done: a bulk edit of one caption (the server
   does the real edit, data/library.py edit_captions; this mirrors it so the preview matches, and the test pins both), and how
   many images a model run will write to. */

export const EDITS = [
  ["prepend", "Add at the start"],
  ["append", "Add at the end"],
  ["replace", "Find and replace"],
  ["set", "Set to"],
  ["clear", "Clear"],
];

const joined = (a, b) => `${a}${a && b ? ", " : ""}${b}`;

export function applyEdit(old, mode, text, find = "") {
  switch (mode) {
    case "set": return text;
    case "clear": return "";
    case "replace": return find ? old.split(find).join(text) : old;
    case "prepend": return old.startsWith(text) ? old : joined(text, old);
    case "append": return old.endsWith(text) ? old : joined(old, text);
    default: throw new Error(`unknown caption edit ${mode}`);
  }
}

const MODEL_STEPS = { tags: { name: "Tags", done: "tagged" }, desc: { name: "Description", done: "described" } };

/**
 * One line per step of a captioning run: a step writes only where its channel is empty unless it replaces, and at most `limit`
 * images (0 = all).
 * @param {{images: number, uncaptioned: Record<string, number>}} counts  of the chosen images
 * @param {{steps: {step: "tags"|"desc", channel: string}[], replace: boolean, limit: number}} run
 */
export function captionPlan({ images, uncaptioned }, { steps, replace, limit }) {
  return steps.map(({ step, channel }) => {
    const { name, done } = MODEL_STEPS[step];
    const empty = uncaptioned[channel] ?? images;  // a channel the dataset does not have yet
    const todo = replace ? images : empty;
    const had = images - empty;
    if (!todo) return `${name}: nothing to do, every chosen image already has a ${channel} caption.`;
    const now = limit && limit < todo ? `the first ${limit} of ${todo}` : todo === images ? `all ${images}` : `${todo} of ${images}`;
    const kept = !had ? "" : replace ? `, replacing what ${had} have there` : `; ${had} already have a caption there`;
    return `${name}: ${now} will be ${done} into ${channel}${kept}.`;
  });
}
