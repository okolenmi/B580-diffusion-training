// @ts-check
/* How the pages word quantities: numbers, durations, times, memory and file sizes, counts. One definition each, so two pages cannot
   say the same thing differently. Pure: no DOM. A value that is not known reads as a dash, never as zero. */

const UNKNOWN = "—";

/** @param {unknown} v */
const measured = (v) => typeof v === "number" && Number.isFinite(v);

/**
 * A measured number (a loss, a scalar, a chart value): whole numbers with separators, fewer decimals the larger it is, four
 * significant digits below one, exponential below a thousandth.
 * @param {number|null|undefined} v
 */
export function fmtNum(v) {
  if (!measured(v)) return UNKNOWN;
  const n = /** @type {number} */ (v);
  const size = Math.abs(n);
  if (Number.isInteger(n)) return fmtCount(n);
  if (size >= 100) return n.toFixed(1);
  if (size >= 10) return n.toFixed(2);
  if (size >= 1) return n.toFixed(3);
  return size >= 0.001 ? n.toPrecision(4) : n.toExponential(2);
}

const two = (n) => String(n).padStart(2, "0");

/**
 * A length of time, at the largest unit that still says something: "350ms", "1.2s", "45s", "2m 05s", "1h 05m", "2d 3h".
 * @param {number|null|undefined} seconds
 */
export function fmtDuration(seconds) {
  if (seconds === undefined || seconds === null || !Number.isFinite(seconds) || seconds < 0) return UNKNOWN;
  if (seconds > 0 && seconds < 1) return `${Math.round(seconds * 1000)}ms`;
  if (seconds < 10 && !Number.isInteger(seconds)) return `${seconds.toFixed(1)}s`;
  const s = Math.floor(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${two(s % 60)}s`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ${two(m % 60)}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

/** An estimate of time left: not worth a second's precision once it is over a minute and a half. @param {number} seconds */
export function fmtEstimate(seconds) {
  if (seconds >= 90 && seconds < 3600) return `${Math.round(seconds / 60)} min`;
  return fmtDuration(Math.round(seconds));
}

/**
 * An epoch-ms timestamp as "how long ago".
 * @param {number|undefined} ts  epoch milliseconds
 */
export function fmtRel(ts) {
  if (ts === undefined || !Number.isFinite(ts)) return UNKNOWN;
  const s = Math.round((Date.now() - ts) / 1000);
  if (s < 5) return "just now";
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

/**
 * An ISO timestamp as a wall-clock string plus how long ago it was.
 * @param {string|null|undefined} iso
 */
export function fmtTime(iso) {
  if (!iso) return UNKNOWN;
  const d = new Date(iso);
  return `${d.toLocaleString()} (${fmtRel(d.getTime())})`;
}

/**
 * Device or process memory in MB, the unit admission counts in. Anything that is not a finite number is unknown.
 * @param {unknown} mb
 */
export function fmtMb(mb) {
  return measured(mb) ? `${Math.round(/** @type {number} */ (mb)).toLocaleString("en-US")} MB` : UNKNOWN;
}

/** A size on disk, in the decimal unit a person expects. @param {number} n */
export function fmtBytes(n) {
  if (n < 1e3) return `${n} B`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1e3))} kB`;
}

/** A count with thousands separators. @param {number} n */
export const fmtCount = (n) => n.toLocaleString("en-US");

/** `part` of `total` in whole percent; 0 of nothing. */
export const percent = (part, total) => (total ? Math.round((100 * part) / total) : 0);

/** "1 image", "1,200 images". @param {number} n @param {string} one @param {string} [many] */
export const plural = (n, one, many = `${one}s`) => `${fmtCount(n)} ${n === 1 ? one : many}`;

const NONFINITE = { nan: "NaN", inf: "∞", "-inf": "−∞" };

/** A measurement that came out as not a number. The server sends such a value as null with a `nonfinite` marker
 *  ("nan" | "inf" | "-inf"); it is not the dash of a value nobody measured. */
export const nonfiniteText = (kind) => `${NONFINITE[kind] || "NaN"} · diverged`;
