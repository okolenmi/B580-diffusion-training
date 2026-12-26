/* Matching typed words against text, and marking where they are. Every word must occur somewhere (any order, any case): "memory
   batch" finds what mentions both, which a phrase match would miss. Used by the pickers and by Help. Pure: no DOM. */

/** The words of a query, lower case. */
export const wordsOf = (query) => String(query || "").toLowerCase().split(/\s+/).filter(Boolean);

const containsAll = (text, words) => { const lower = text.toLowerCase(); return words.every((w) => lower.includes(w)); };

/** Whether `text` holds every word of `query`; an empty query matches everything. */
export const matches = (text, query) => containsAll(text, wordsOf(query));

/**
 * The names that match `query` and are not in `skip`; at most `limit` of them, in the list's order, with the number that matched in
 * all so a caller can say "showing 200 of 1,432".
 * @returns {{shown: string[], total: number}}
 */
export function filterNames(names, query, { skip = [], limit = 200 } = {}) {
  const words = wordsOf(query);
  const skipped = new Set(skip);
  const found = names.filter((name) => !skipped.has(name) && containsAll(name, words));
  return { shown: found.slice(0, limit), total: found.length };
}

/**
 * `text` cut into pieces, each `{text, hit}`; `hit` is true where one of `words` (lower case) occurs. Overlapping and touching hits
 * are one piece.
 */
export function markParts(text, words) {
  const lower = text.toLowerCase();
  const spans = [];
  for (const word of words) {
    for (let at = lower.indexOf(word); at >= 0; at = lower.indexOf(word, at + word.length)) spans.push([at, at + word.length]);
  }
  spans.sort((a, b) => a[0] - b[0]);
  const joined = [];
  for (const [start, end] of spans) {
    const last = joined[joined.length - 1];
    if (last && start <= last[1]) last[1] = Math.max(last[1], end);
    else joined.push([start, end]);
  }
  const parts = [];
  let from = 0;
  for (const [start, end] of joined) {
    if (start > from) parts.push({ text: text.slice(from, start), hit: false });
    parts.push({ text: text.slice(start, end), hit: true });
    from = end;
  }
  if (from < text.length) parts.push({ text: text.slice(from), hit: false });
  return parts;
}
