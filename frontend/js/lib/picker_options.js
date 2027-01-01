/* ---------------------------------------------------------------------------
   lib/picker_options.js -- the names a picker control offers, for the graph editor and for the Apps page alike.
   --------------------------------------------------------------------------- */

import { api } from "./api.js";

const PICKER_TTL_MS = 5000;
const pickerAnswers = new Map();

/** A caption channel to read (`channel`), to write, which may be a new one (`new_channel`), or several at once (`channels`). */
export const isChannelPicker = (spec) => ["channel", "new_channel", "channels"].includes(spec.picker);

function channelRoute(datasets) {
  const query = new URLSearchParams(datasets.map((name) => ["dataset", name])).toString();
  return `/catalog/channels${query && `?${query}`}`;
}

function routeOf(spec, values, datasets) {
  if (spec.picker === "dataset") return "/catalog/libraries";
  if (spec.picker === "model_file") return `/catalog/models/${encodeURIComponent(spec.ui?.picker_scope || spec.scope || values.scope || "checkpoints")}`;
  return isChannelPicker(spec) ? channelRoute(datasets) : null;
}

function ask(route) {
  const kept = pickerAnswers.get(route);
  if (kept && Date.now() - kept.at < PICKER_TTL_MS) return kept.answer;
  const answer = api(route).then((reply) => reply.names || reply.files || []);
  pickerAnswers.set(route, { at: Date.now(), answer });
  answer.catch(() => pickerAnswers.delete(route));
  return answer;
}

/**
 * What a picker offers: model files of the node's `scope`, the image libraries the nodes can open, or caption channels.
 * `fed` says what the graph's wires bring to the node (`{datasets, written}`); without it the node's own `dataset` value is used, and with
 * no dataset known at all the channels of every dataset are offered.
 */
export function pickerOptions(spec, values, fed = null) {
  const route = routeOf(spec, values, fed?.datasets ?? (values.dataset ? [values.dataset] : []));
  if (!route) return Promise.resolve([]);
  const written = isChannelPicker(spec) ? fed?.written ?? [] : [];
  return written.length ? ask(route).then((names) => [...new Set([...names, ...written])]) : ask(route);
}
