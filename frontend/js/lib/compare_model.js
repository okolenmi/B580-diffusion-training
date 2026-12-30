/* ---------------------------------------------------------------------------
   lib/compare_model.js -- what the Compare page shows, worked out from the server's answer: the grid, the blind rounds, the score.

   `view` is what GET /compare/pictures returns: `{columns: [{folder, steps, step}], rows: [{prompt, negative, seed, strength,
   pictures: [{id, folder, file} | null, ...], vote}], differing: [name, ...]}`. `vote` (two columns only) is the id of the preferred
   picture, "" for neither, or null.
   --------------------------------------------------------------------------- */

export const pictureUrl = (root, picture) =>
  `/api/v1/compare/picture?${new URLSearchParams({ root, folder: picture.folder, file: picture.file, id: picture.id })}`;

export const rowKey = (row) => JSON.stringify([row.prompt, row.negative, row.seed, row.strength]);

/** The row's header: the prompt, with the seed and, where it is not the plain 1, the adapter strength. */
export function rowLabel(row) {
  const strength = row.strength === 1 ? "" : ` · strength ${row.strength}`;
  return `${row.prompt || "(empty prompt)"} · seed ${row.seed}${strength}`;
}

/** The grid for an XYPlot: a column for every run, a row for every subject. */
export function plotModel(view) {
  return {
    columns: view.columns.map((c) => ({ key: c.folder, label: c.step === null ? c.folder : `${c.folder} · step ${c.step}`, title: c.folder })),
    rows: view.rows.map((row) => ({ key: rowKey(row), label: rowLabel(row), title: row.negative ? `negative: ${row.negative}` : "", cells: row.pictures })),
  };
}

/** Every step any run has pictures of, oldest first. */
export const allSteps = (view) => [...new Set(view.columns.flatMap((c) => c.steps))].sort((a, b) => a - b);

const comparable = (row) => row.pictures.length === 2 && row.pictures.every(Boolean);

/** The rows still to be voted on, in a random order, each with its two pictures on random sides. */
export function blindQueue(view, random = Math.random) {
  const open = view.rows.filter((row) => comparable(row) && row.vote === null);
  for (let i = open.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [open[i], open[j]] = [open[j], open[i]];
  }
  return open.map((row) => {
    const sides = random() < 0.5 ? [0, 1] : [1, 0];
    return { row, left: row.pictures[sides[0]], right: row.pictures[sides[1]] };
  });
}

/** Votes counted by run: `{first, second, neither, voted, total}` over the rows that can be voted on. */
export function tally(view) {
  const count = { first: 0, second: 0, neither: 0, voted: 0, total: 0 };
  for (const row of view.rows) {
    if (!comparable(row)) continue;
    count.total += 1;
    if (row.vote === null) continue;
    count.voted += 1;
    if (row.vote === row.pictures[0].id) count.first += 1;
    else if (row.vote === row.pictures[1].id) count.second += 1;
    else count.neither += 1;
  }
  return count;
}

/** The chance of a split at least this uneven if neither run were better (two-sided sign test over the votes that chose a side). */
export function chanceOfSplit(first, second) {
  const n = first + second;
  if (!n) return 1;
  let term = 0.5 ** n, tail = 0;
  for (let k = 0; k <= Math.min(first, second); k += 1) {
    tail += term;
    term *= (n - k) / (k + 1);
  }
  return Math.min(1, 2 * tail);
}

/** What the score allows one to say, in a sentence. */
export function verdict(first, second) {
  if (!(first + second)) return "No picture was preferred either way.";
  const p = chanceOfSplit(first, second);
  if (p >= 0.05) return `This could easily be chance: a split this uneven happens ${Math.round(p * 100)}% of the time between equal runs.`;
  return `Unlikely to be chance: equal runs would split this unevenly ${p < 0.01 ? "less than 1%" : `${Math.round(p * 100)}%`} of the time.`;
}
