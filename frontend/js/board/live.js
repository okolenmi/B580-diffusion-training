/* ---------------------------------------------------------------------------
   board/live.js -- every monitor stream over ONE connection, shared by every block on it.

   `MonitorSources.subscribe(id, onFrame)` registers interest in a bus; the sources
   multiplexer opens a single `/api/v1/monitor/stream?ids=...` EventSource for the
   whole wanted set (reopening it when the set changes) and routes each enveloped
   `{bus, frame}` back to its subscribers. One connection matters: browsers cap
   simultaneous connections per host, and a page holding one SSE per stream
   (monitor sections, run following) starves ordinary requests behind them.

   `LiveStreams.acquire(id, onChange)` hands back the shared `StreamState` for a
   stream and closes its subscription when the last block lets go. The state object
   outlives the subscription (emptied on release, refilled by the replay on the next
   acquire): displays are built around it, so a new object each time would leave the
   ones already drawn reading a stream nobody feeds. Blocks never
   hold sockets, so collapsing, removing or re-adding one costs nothing and a page
   with five views of one trainer opens one stream, not five.

   `onChange(id)` is called after every frame that changed state; the board
   coalesces those into at most one redraw per animation frame.

   A scope (an execution id) points every stream at that run's own copy of it, `run:<id>:<stream>`: runs alive at once
   share node uids, so a page that looks at one run must not read the plain streams, which carry the latest start.
   Changing the scope reconnects the open streams in place; the shared states stay the same objects and refill from the
   server's replay.

   The connection is injectable so the lifecycle is testable without a
   browser (frontend/tests/board_live.test.mjs).
   --------------------------------------------------------------------------- */

import { sse } from "../lib/api.js";
import { monitorsPath, parseFrame } from "../lib/monitor_stream.js";
import { StreamState } from "./series.js";

/** One EventSource carrying every wanted monitor bus, reopened whenever the wanted set changes. */
export class MonitorSources {
  /** @param {{open?: Function}} [opts] open(path, {onMessage, onError}) -> {close()} */
  constructor({ open = sse } = {}) {
    this._open = open;
    this._subs = new Map(); // bus id -> Set<{onFrame, onError}>
    this._source = null;
    this._path = null;
    this._queued = false;
  }

  /** Listen to one bus's frames (the opener included). Returns the unsubscribe. */
  subscribe(id, onFrame, onError = () => {}) {
    let set = this._subs.get(id);
    if (!set) this._subs.set(id, (set = new Set()));
    const sub = { onFrame, onError };
    set.add(sub);
    this._schedule();
    let gone = false;
    return () => {
      if (gone) return;
      gone = true;
      set.delete(sub);
      if (!set.size) this._subs.delete(id);
      this._schedule();
    };
  }

  _schedule() {
    if (this._queued) return;
    this._queued = true;
    queueMicrotask(() => {
      this._queued = false;
      this._sync();
    });
  }

  _sync() {
    const ids = [...this._subs.keys()];
    const path = ids.length ? monitorsPath(ids) : null;
    if (path === this._path) return;
    this._path = path;
    try { this._source?.close(); } catch { /* already closed */ }
    this._source = path ? this._open(path, {
      onMessage: (ev) => this._route(ev),
      onError: () => { for (const set of this._subs.values()) for (const sub of set) sub.onError(); },
    }) : null;
  }

  _route(message) {
    const envelope = parseFrame(message.data);
    for (const sub of [...(this._subs.get(envelope?.bus) || [])]) sub.onFrame(envelope.frame);
  }

  close() {
    this._subs.clear();
    try { this._source?.close(); } catch { /* already closed */ }
    this._source = null;
    this._path = null;
  }
}

export class LiveStreams {
  /** @param {{open?: Function, now?: () => number, sources?: MonitorSources}} [opts] open is the multiplexed factory: open(path, handlers) */
  constructor({ open = sse, now = () => Date.now(), sources = null } = {}) {
    this._sources = sources || new MonitorSources({ open });
    this._now = now;
    this._streams = new Map(); // id -> {state, drop, listeners:Set}
    this._scope = null;
  }

  /** The shared connection multiplexer (run following subscribes through it too). */
  get sources() { return this._sources; }

  /** Which run the streams show (null: the plain streams, the latest start). */
  get scope() { return this._scope; }

  setScope(scope) {
    if (scope === this._scope) return;
    this._scope = scope;
    for (const [id, entry] of this._streams) {
      try { entry.drop?.(); } catch { /* already dropped */ }
      entry.state.reset();
      entry.drop = entry.drop ? this._connect(id, entry) : null; // a released stream stays closed until it is acquired again
      if (entry.drop) entry.state.setConn("connecting");
      entry.listeners.forEach((fn) => fn(id));
    }
  }

  _connect(id, entry) {
    const busId = this._scope == null ? id : `run:${this._scope}:${id}`;
    const notify = () => entry.listeners.forEach((fn) => fn(id));
    return this._sources.subscribe(busId, (frame) => {
      const r = entry.state.applyFrame(frame, this._now());
      if (r.kind !== "ignored") notify();
    }, () => { entry.state.setConn("disconnected"); notify(); });
  }

  /** Connect (or join) a stream. Returns `{state, release}`. */
  acquire(id, onChange) {
    let entry = this._streams.get(id);
    if (!entry) {
      entry = { state: new StreamState(), drop: null, listeners: new Set() };
      this._streams.set(id, entry);
    }
    if (!entry.drop) {
      entry.state.reset();
      entry.state.setConn("connecting");
      entry.drop = this._connect(id, entry);
    }
    entry.listeners.add(onChange);
    let released = false;
    return {
      state: entry.state,
      release: () => {
        if (released) return;
        released = true;
        entry.listeners.delete(onChange);
        if (entry.listeners.size === 0) {
          try { entry.drop?.(); } catch { /* already dropped */ }
          entry.drop = null;
          entry.state.reset();
          entry.state.setConn("disconnected");
        }
      },
    };
  }

  /** Streams currently open (for tests and the page's connection line). */
  get openIds() { return [...this._streams].filter(([, entry]) => entry.drop).map(([id]) => id); }

  closeAll() {
    for (const entry of this._streams.values()) {
      try { entry.drop?.(); } catch { /* already dropped */ }
    }
    this._streams.clear();
    this._sources.close();
  }
}
