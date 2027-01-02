/* ---------------------------------------------------------------------------
   lib/controls.js -- the ONE place a port or a setting becomes a control.

   `buildControl(spec, {value, onDraft, onCommit, options, note})`
     spec     a PortInfo (catalog.md) or a SettingSpec (settings.md: `key`
              instead of `name`, `type: "choice"`); both are read the same way
     value    what is stored now, or undefined for "the default applies"
     onDraft  a valid value while it is still being typed (not yet final)
     onCommit the final value; `undefined` removes the stored value
     options  `() => Promise<string[]>`, the names a picker offers
     note     `(text, kind) => void`, short messages

   Order of decision: picker -> choices -> bool -> int/float (slider with the
   `ui.widget` hint) -> list/dict/tuple as JSON -> text (textarea with a hint).
   An unset bool shows its default: the node runs with that value, so an
   unchecked box would say the opposite. The box stands alone; its state is its value. A setting that allows "auto" gets an
   "auto" choice next to its number.
   --------------------------------------------------------------------------- */

import { adapterListControl } from "./adapter_list.js";
import { promptDialog } from "./dialog.js";
import { h } from "./dom.js";

const JSON_TYPES = new Set(["list", "dict", "tuple"]);

const specName = (spec) => spec.name ?? spec.key;
const has = (v) => v !== undefined && v !== null;

function defaultLabel(spec) {
  return has(spec.default) && spec.default !== "" ? `(default: ${spec.default})` : "(default)";
}

function selectControl(spec, { value, onCommit }, choices) {
  const select = h("select", { class: "cfg-input", title: spec.doc || specName(spec) });
  select.append(h("option", { value: "", text: defaultLabel(spec) }));
  for (const c of choices) select.append(h("option", { value: c, text: c }));
  if (has(value) && value !== "" && !choices.includes(value)) select.append(h("option", { value, text: `${value} (not available)` }));
  select.value = has(value) ? String(value) : "";
  select.addEventListener("change", () => onCommit(select.value || undefined));
  return select;
}

/** The names a picker offers, or `fallback` run when they cannot be asked for. */
function offered({ options }, draw, fallback) {
  Promise.resolve(options ? options() : []).then(draw).catch(fallback);
}

const NEW_CHANNEL = "+new";  // no channel can be called this
const CHANNEL_NAME = /^[a-z][a-z0-9_]{0,31}$/;  // data/channels.py

function pickerControl(spec, ctx) {
  let current = has(ctx.value) ? String(ctx.value) : "";
  const select = h("select", { class: "cfg-input", title: spec.doc || specName(spec) });
  const preset = has(spec.default) && spec.default !== "" ? String(spec.default) : "";
  const blank = (names) => {
    const absent = preset && spec.picker === "channel" && names.length && !names.includes(preset);
    return h("option", { value: "", text: preset ? `(default: ${preset}${absent ? ", not in this dataset" : ""})` : "(choose…)" });
  };
  const unknown = { new_channel: "new", channel: "not in this dataset" }[spec.picker] || "not on server";
  const fill = (names) => {
    select.replaceChildren(blank(names), ...names.map((n) => h("option", { value: n, text: n })));
    if (current && !names.includes(current)) select.append(h("option", { value: current, text: `${current} (${unknown})` }));
    if (spec.picker === "new_channel") select.append(h("option", { value: NEW_CHANNEL, text: "new channel…" }));
    select.value = current;
  };
  let known = current ? [current] : [];
  fill(known);
  select.addEventListener("change", async () => {
    if (select.value === NEW_CHANNEL) {
      select.value = current;
      const name = (await promptDialog({ title: "Name of the new caption channel", ok: "Use" }))?.trim();
      if (!name) return;
      if (!CHANNEL_NAME.test(name)) return ctx.note?.(`"${name}" cannot be a channel name: small letters, digits and _ , starting with a letter.`, "warn");
      current = name;
      fill(known);
    } else current = select.value;
    ctx.onCommit(current || undefined);
  });
  offered(ctx, (names) => { known = names; fill(names); }, () => { select.disabled = true; select.title = "the list is unavailable"; });
  return select;
}

/** Several names at once, as toggles; the stored text is the names with spaces between. The names are what the port's picker offers
    (caption channels), or the fixed `ui.options` of the port (`{value, title}`). */
function chipsControl(spec, ctx) {
  const chosen = new Set(String(ctx.value ?? "").split(/\s+/).filter(Boolean));
  const fixed = spec.ui?.options;
  const box = h("div", { class: "chips-pick", title: spec.doc || specName(spec) });
  const chip = ({ value, title = "" }, known) => h("button", {
    type: "button", class: known ? "" : "missing", "aria-pressed": String(chosen.has(value)), text: value.replaceAll("_", " "),
    title: known ? title : fixed ? "not one of the choices" : "not in this dataset",
    onclick: (e) => {
      if (!chosen.delete(value)) chosen.add(value);
      e.currentTarget.setAttribute("aria-pressed", String(chosen.has(value)));
      ctx.onCommit([...chosen].join(" ") || undefined);
    },
  });
  const draw = (options) => {
    const known = new Map(options.map((o) => [o.value, o]));
    const all = [...new Set([...known.keys(), ...chosen])];
    box.replaceChildren(...(all.length ? all.map((v) => chip(known.get(v) ?? { value: v }, known.has(v))) : [h("span", { class: "text-dim", text: "no channels yet" })]));
  };
  if (fixed) draw(fixed);
  else offered(ctx, (names) => draw(names.map((value) => ({ value }))), () => draw([]));
  return box;
}

function boolControl(spec, { value, onCommit }) {
  const box = h("input", { type: "checkbox", title: spec.doc || specName(spec) });
  box.checked = has(value) ? value === true : spec.default === true;
  box.addEventListener("change", () => onCommit(box.checked)); // an explicit false overrides an earlier true
  return box;
}

/** The spinner's step for a float with no declared step: one unit of its leading digit, so 0.0002 goes to 0.0003 and 3 to 4. */
function stepFor(value, fallback) {
  const base = Math.abs(Number.isFinite(value) && value !== 0 ? value : fallback || 0);
  return base ? 10 ** Math.floor(Math.log10(base) + 1e-9) : 0.1;
}

function numberControl(spec, { value, onDraft, onCommit, note }) {
  const whole = spec.type === "int";
  const parse = (raw) => (whole ? parseInt(raw, 10) : parseFloat(raw));
  const input = h("input", { class: "cfg-input", type: "number", title: spec.doc || specName(spec) });
  const adaptive = !whole && !has(spec.step);
  const fit = () => { if (adaptive) input.step = String(stepFor(parseFloat(input.value), Number(spec.default))); };
  if (!whole && !adaptive) input.step = "any";
  for (const [attr, key] of [["min", "minimum"], ["max", "maximum"], ["step", "step"]]) if (has(spec[key])) input[attr] = String(spec[key]);
  input.value = has(value) && value !== "auto" ? String(value) : "";
  if (has(spec.default) && input.value === "") input.placeholder = String(spec.default);
  fit();
  input.addEventListener("input", () => {
    fit();
    const n = parse(input.value);
    if (input.value === "") onDraft(undefined);
    else if (!Number.isNaN(n)) onDraft(n);
  });
  input.addEventListener("change", () => {
    if (input.value === "") return onCommit(undefined);
    const n = parse(input.value);
    if (Number.isNaN(n)) {
      input.value = "";
      note?.(`${specName(spec)}: not a ${spec.type}, value cleared.`, "warn");
      return onCommit(undefined);
    }
    input.value = String(n); // 2e-4 is kept as 0.0002
    onCommit(n);
  });
  const slider = spec.ui?.widget === "slider" && has(spec.minimum) && has(spec.maximum);
  if (!slider) return input;
  const range = h("input", { class: "g2-slider", type: "range", min: String(spec.minimum), max: String(spec.maximum), step: has(spec.step) ? String(spec.step) : "any" });
  range.value = input.value || String(spec.default ?? spec.minimum);
  range.addEventListener("input", () => { input.value = range.value; onDraft(parse(range.value)); });
  range.addEventListener("change", () => onCommit(parse(range.value)));
  input.addEventListener("input", () => { range.value = input.value; });
  const row = h("div", "prow");
  row.append(range, input);
  return row;
}

/** An int or float setting that also accepts "auto": a number box plus an `auto` toggle. */
function autoNumberControl(spec, ctx) {
  const row = h("div", "prow");
  const auto = h("label", "param-label");
  const box = h("input", { type: "checkbox" });
  box.checked = ctx.value === "auto" || (!has(ctx.value) && spec.default === "auto");
  auto.append(box, document.createTextNode(" auto"));
  const number = numberControl(spec, { ...ctx, value: box.checked ? undefined : ctx.value });
  const field = number.querySelector ? number.querySelector("input[type=number]") || number : number;
  field.disabled = box.checked;
  box.addEventListener("change", () => {
    field.disabled = box.checked;
    ctx.onCommit(box.checked ? "auto" : undefined);
  });
  row.append(number, auto);
  return row;
}

function jsonControl(spec, { value, onDraft, onCommit, note }) {
  const area = h("textarea", { class: "cfg-input", rows: spec.ui?.rows || 2, title: spec.doc || `${specName(spec)} (JSON)` });
  area.value = has(value) ? (typeof value === "object" ? JSON.stringify(value) : String(value)) : "";
  area.addEventListener("input", () => {
    const raw = area.value.trim();
    if (raw === "") return onDraft(undefined);
    try { onDraft(JSON.parse(raw)); } catch { /* still being typed */ }
  });
  area.addEventListener("change", () => {
    const raw = area.value.trim();
    if (raw === "") return onCommit(undefined);
    try {
      onCommit(JSON.parse(raw));
    } catch {
      note?.(`${specName(spec)}: invalid JSON -- keeping the previous value.`, "warn");
      area.value = has(value) ? JSON.stringify(value) : "";
    }
  });
  return area;
}

function textControl(spec, { value, onDraft, onCommit }) {
  const multi = spec.ui?.widget === "textarea";
  const input = multi ? h("textarea", { class: "cfg-input", rows: spec.ui.rows || 3 }) : h("input", { class: "cfg-input", type: "text" });
  input.value = has(value) ? String(value) : "";
  input.title = spec.doc || specName(spec);
  const hint = spec.ui?.placeholder || (has(spec.default) && spec.default !== "" ? String(spec.default) : "");
  if (hint) input.placeholder = hint;
  input.addEventListener("input", () => onDraft(input.value.trim() || undefined));
  input.addEventListener("change", () => onCommit(input.value.trim() || undefined));
  return input;
}

/** Controls too wide for the "label | control" line of a card: they get a row of their own, the label above the full width. */
export const isBlockControl = (spec) => spec.ui?.layout === "block" || spec.ui?.widget === "adapter_list";

export function buildControl(spec, ctx) {
  const choices = spec.choices && spec.choices.length ? spec.choices : null;
  if (spec.ui?.widget === "adapter_list") return adapterListControl(spec, ctx);
  if (spec.picker === "channels" || spec.ui?.widget === "chips") return chipsControl(spec, ctx);
  if (spec.picker) return pickerControl(spec, ctx);
  if (choices) return selectControl(spec, ctx, choices);
  if (spec.type === "bool") return boolControl(spec, ctx);
  if (spec.type === "int" || spec.type === "float") return spec.allow_auto ? autoNumberControl(spec, ctx) : numberControl(spec, ctx);
  if (JSON_TYPES.has(spec.type)) return jsonControl(spec, ctx);
  return textControl(spec, ctx);
}
