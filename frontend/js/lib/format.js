// @ts-check
/* How the pages word quantities: numbers, durations, times, memory and file sizes, counts. One definition each, so two pages cannot
   say the same thing differently. Pure: no DOM. A value that is not known reads as a dash, never as zero. */

const UNKNOWN = "—";

/** @param {unknown} v */
const measured = (v) => typeof v === "number" && Number.isFinite(v);

/**
 * A measured number (a loss, a chart value): fixed decimals while there is room, exponential when there is not.
 * @param {number|null|undefined} v
 */
export function fmtNum(v) {
  if (v === undefined || v === null) return UNKNOWN;
  if (v >= 1000) return v.toFixed(1);
  return v >= 1 ? v.toFixed(4) : v >= 0.001 ? v.toFixed(5) : v.toExponential(2);
}

/**
 * A length of time, at the largest unit that still says something: "350ms", "1.2s", "45s", "2m 5s", "1h 05m", "2d 3h".
 * @param {number|null|undefined} seconds
 */
export function fmtDuration(seconds) {
  if (seconds === undefined || seconds === null || !Number.isFinite(seconds) || seconds < 0) return UNKNOWN;
  if (seconds > 0 && seconds < 1) return `${Math.round(seconds * 1000)}ms`;
  if (seconds < 10 && !Number.isInteger(seconds)) return `${seconds.toFixed(1)}s`;
  const s = Math.floor(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return s % 60 ? `${m}m ${s % 60}s` : `${m}m`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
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

/** "1 image", "1,200 images". @param {number} n @param {string} one @param {string} [many] */
export const plural = (n, one, many = `${one}s`) => `${fmtCount(n)} ${n === 1 ? one : many}`;
