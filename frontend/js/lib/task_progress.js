/* ---------------------------------------------------------------------------
   lib/task_progress.js -- what a run's `task` frames say about how far a node is and how fast it goes.

   A node reports `{node, title, state, done, total, seconds}` while it works (`started`, `progress` every half second, `finished`). The frames of a run
   are replayed to anyone who connects late, so the speed is taken from the node's own clock (`seconds`) and never from when a frame arrived.
   --------------------------------------------------------------------------- */

import { fmtDuration } from "./format.js";

const WINDOW_S = 30;  // the speed is that of the last half minute: a slow first batch (kernels compiling) should not decide the estimate for the rest

export class TaskProgress {
  constructor() {
    this.nodes = new Map();  // uid -> {title, state, done, total, samples: [[seconds, done]]}
  }

  /** One frame of the `task` stream; anything else is ignored. */
  apply(frame) {
    if (!frame || typeof frame !== "object" || typeof frame.node !== "string" || typeof frame.title !== "string") return;
    let entry = this.nodes.get(frame.node);
    if (!entry || entry.title !== frame.title || frame.state === "started") {
      entry = { title: frame.title, state: frame.state, done: 0, total: null, samples: [], startedAt: Date.now() };
      this.nodes.set(frame.node, entry);
    }
    entry.state = frame.state;
    entry.done = Number(frame.done) || 0;
    entry.total = Number.isFinite(frame.total) && frame.total > 0 ? frame.total : entry.total;
    if (Number.isFinite(frame.seconds)) {
      entry.samples.push([frame.seconds, entry.done]);
      const keep = entry.samples.filter(([at]) => at >= frame.seconds - WINDOW_S);
      entry.samples = keep.length > 1 ? keep : entry.samples.slice(-2);
    }
  }

  /** `{title, state, done, total, rate, left}` of the node's latest task: `rate` in items a second and `left` in seconds, null while unknown. */
  of(uid) {
    const entry = this.nodes.get(uid);
    if (!entry) return null;
    const [first, last] = [entry.samples[0], entry.samples[entry.samples.length - 1]];
    const span = first && last ? last[0] - first[0] : 0;
    const rate = span > 0 && last[1] > first[1] ? (last[1] - first[1]) / span : null;
    const left = rate && entry.total ? Math.max(0, (entry.total - entry.done) / rate) : null;
    return { title: entry.title, state: entry.state, done: entry.done, total: entry.total, rate, left };
  }
}

/* An estimate is not worth a second's precision once it is over a minute and a half. */
const roughly = (seconds) => (seconds < 90 ? Math.round(seconds) : Math.round(seconds / 60) * 60);

/** One line for a task in progress: "Tagging: 120 of 450 · 3.2 images/s · about 1 min left". */
export function describe(progress, label) {
  if (!progress) return `${label}…`;
  if (!progress.total) return `${label}: ${progress.title.toLowerCase()}…`;
  const parts = [`${label}: ${progress.done} of ${progress.total}`];
  if (progress.rate) parts.push(progress.rate >= 1 ? `${progress.rate.toFixed(1)} images/s` : `${(1 / progress.rate).toFixed(1)} s per image`);
  if (progress.left !== null && progress.state !== "finished") parts.push(`about ${fmtDuration(roughly(progress.left))} left`);
  return parts.join(" · ");
}
