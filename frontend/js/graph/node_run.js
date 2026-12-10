/* ---------------------------------------------------------------------------
   graph/node_run.js -- what each node of the followed run is doing right now, from the run's own streams: `graph:run`
   (a node started, finished, failed or was skipped), `task` (a node's named stretch of work with done/total) and, for a
   running node, `node:<uid>` (a trainer's step out of total). Streams are replayed to a late joiner, so opening the
   page in the middle of a run shows the same as having watched it.
   --------------------------------------------------------------------------- */

import { TaskProgress } from "../lib/task_progress.js";

const defaultOpen = (busId, onMessage) => {
  const source = new EventSource(`/api/v1/monitor/${encodeURIComponent(busId)}/stream`);
  source.onmessage = (event) => onMessage(event.data);
  return source;
};

const parse = (text) => { try { const frame = JSON.parse(text); return frame && typeof frame === "object" ? frame : null; } catch { return null; } };

export class NodeRunState {
  /** @param {{onChange: (uid: string) => void, onReset: () => void, open?: Function}} deps  `open(busId, onMessage)` returns something with `close()`. */
  constructor({ onChange, onReset, open = defaultOpen }) {
    this._onChange = onChange;
    this._onReset = onReset;
    this._open = open;
    this._run = null;
    this._sources = new Map(); // bus id -> source
    this._reset();
  }

  _reset() {
    this.states = new Map();   // uid -> "running" | "done" | "failed" | "skipped"
    this.tasks = new TaskProgress();
    this.steps = new Map();    // uid -> {step, total}
  }

  /** Follow a run (an id), or none (null). */
  follow(run) {
    if (run === this._run) return;
    for (const source of this._sources.values()) source.close();
    this._sources.clear();
    this._reset();
    this._run = run;
    this._onReset();
    if (run === null) return;
    this._connect("graph:run", (frame) => this._applyState(frame));
    this._connect("task", (frame) => { this.tasks.apply(frame); if (typeof frame.node === "string") this._onChange(frame.node); });
  }

  close() { this.follow(null); }

  /** The followed run is over (finished, failed or stopped): a node still marked running never got its terminal
   *  frame (a hard stop kills the child before it can send one), so settle it as skipped instead of leaving
   *  the card spinning on a dead run. Terminal states already received are untouched. */
  finish() {
    for (const [uid, state] of this.states) {
      if (state !== "running") continue;
      this.states.set(uid, "skipped");
      this._unwatchSteps(uid);
      this._onChange(uid);
    }
  }

  _connect(stream, onFrame) {
    const run = this._run;
    const source = this._open(`run:${run}:${stream}`, (text) => {
      if (this._run !== run) return;
      const frame = parse(text);
      if (!frame) return;
      if (frame.type === "connected" || frame.type === "clear") return this._restart(stream);
      onFrame(frame);
    });
    this._sources.set(stream, source);
  }

  /** The server replays a stream from its start after every (re)connect, so what was learned from it is dropped first. */
  _restart(stream) {
    if (stream === "graph:run") this.states = new Map();
    else if (stream === "task") this.tasks = new TaskProgress();
    else { const uid = stream.slice("node:".length); this.steps.delete(uid); this._onChange(uid); }
  }

  _applyState(frame) {
    if (frame.kind !== "node_state" || typeof frame.uid !== "string") return;
    const state = frame.state === "failed" ? "failed" : frame.state;
    this.states.set(frame.uid, state);
    if (state === "running") this._watchSteps(frame.uid);
    else this._unwatchSteps(frame.uid);
    this._onChange(frame.uid);
  }

  _watchSteps(uid) {
    const stream = `node:${uid}`;
    if (this._sources.has(stream)) return;
    this._connect(stream, (frame) => {
      if (Number.isFinite(frame.step) && Number.isFinite(frame.total) && frame.total > 0) {
        this.steps.set(uid, { step: frame.step, total: frame.total });
        this._onChange(uid);
      }
    });
  }

  _unwatchSteps(uid) {
    const stream = `node:${uid}`;
    this._sources.get(stream)?.close();
    this._sources.delete(stream);
  }

  /** `{state, label, fraction}` of a node, or null when the run has said nothing about it. `fraction` is null while unknown. */
  of(uid) {
    const state = this.states.get(uid);
    if (!state) return null;
    if (state !== "running") return { state, label: "", fraction: state === "done" ? 1 : null };
    const step = this.steps.get(uid);
    if (step) return { state, label: `step ${step.step}/${step.total}`, fraction: Math.min(1, step.step / step.total) };
    const task = this.tasks.of(uid);
    if (!task || task.state === "finished") return { state, label: "", fraction: null };
    const fraction = task.total ? Math.min(1, task.done / task.total) : null;
    return { state, label: fraction === null ? task.title : `${task.title} ${Math.round(100 * fraction)}%`, fraction };
  }
}
