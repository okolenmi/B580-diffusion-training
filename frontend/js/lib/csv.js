/** A cell: a finite number, a boolean or a text, quoted when it must be; anything else is left empty. */
function cell(value) {
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "";
  if (typeof value === "boolean") return String(value);
  if (typeof value !== "string") return "";
  return /[",\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

/** Records as CSV: the columns are the union of their keys in first-seen order. A missing value stays empty, never 0. */
export function toCsv(records) {
  const keys = [...new Set(records.flatMap((record) => Object.keys(record)))];
  const lines = [keys.join(","), ...records.map((record) => keys.map((key) => cell(record[key])).join(","))];
  return `${lines.join("\n")}\n`;
}
