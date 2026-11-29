/* ---------------------------------------------------------------------------
   lib/search.js -- the pure part of picking from a long list of names: which names match what was typed, how many were left out of
   the page, and where in a name the typed words are (to mark them). Used by graph/search_picker.js.
   --------------------------------------------------------------------------- */

/** The words of a query, lower case. */
export const wordsOf = (query) => String(query || "").toLowerCase().split(/\s+/).filter(Boolean);

/**
 * The names that contain every word of `query` (any case) and are not in `skip`; at most `limit` of them, in the list's order,
 * with the number that matched in all so a caller can say "showing 200 of 1,432".
 * @returns {{shown: string[], total: number}}
 */
export function filterNames(names, query, { skip = [], limit = 200 } = {}) {
  const words = wordsOf(query);
  const skipped = new Set(skip);
  const shown = [];
  let total = 0;
  for (const name of names) {
    if (skipped.has(name)) continue;
    const lower = name.toLowerCase();
    if (!words.every((w) => lower.includes(w))) continue;
    total += 1;
    if (shown.length < limit) shown.push(name);
  }
  return { shown, total };
}

/** `text` cut into pieces, each `{text, hit}`; `hit` is true where one of `words` (lower case) occurs. */
export function markParts(text, words) {
  if (!words.length) return [{ text, hit: false }];
  const lower = text.toLowerCase();
  const hit = new Array(text.length).fill(false);
  for (const w of words) {
    for (let at = lower.indexOf(w); at >= 0; at = lower.indexOf(w, at + w.length)) hit.fill(true, at, at + w.length);
  }
  const parts = [];
  for (let i = 0; i < text.length; i++) {
    const last = parts[parts.length - 1];
    if (last && last.hit === hit[i]) last.text += text[i];
    else parts.push({ text: text[i], hit: hit[i] });
  }
  return parts;
}
