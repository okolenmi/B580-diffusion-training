/* ---------------------------------------------------------------------------
   graph/shapes.js -- the shape of every node on the canvas: the catalog's
   static ports, or the ports the server resolved for the node's current
   params (docs/contracts/resolve.md).

   `ShapeStore.shapeOf(node)` is what `GraphDoc` and the views read. A class
   with `dynamic: {depends_on, debounce_ms}` is re-resolved (debounced,
   sequence-tagged, superseded answers ignored) when one of those params
   changes, or, for a class marked `check`, only when `resolveNow` is called
   (its Check button; `isStale` says its params moved on since). States per node: ready | needs_choice | error | resolving; on
   `error` the last good shape stays. A uid reused by a reloaded document
   starts from its new class's static ports, never the old node's answer.
   `shape` events tell views what to patch.
   --------------------------------------------------------------------------- */

const DEFAULT_DEBOUNCE_MS = 300;
/** A resolve the browser cannot even send (every per-host connection busy with streams) must fail visibly, not spin. */
const RESOLVE_TIMEOUT_MS = 15000;

export class ShapeStore {
  /**
   * @param {{resolve: (className:string, body:object)=>Promise<object>, settings?: ()=>object,
   *          timers?: {set:Function, clear:Function}}} io  `resolve` posts to /graphs/nodes/{class}/resolve.
   */
  constructor({ resolve, settings = () => ({}), wiredOf = () => ({}), timers = { set: (fn, ms) => setTimeout(fn, ms), clear: (id) => clearTimeout(id) } }) {
    this._resolve = resolve;
    this._settings = settings;
    this._wiredOf = wiredOf;
    this._timers = timers;
    this.classes = new Map(); // class_name -> NodeInfo
    this.addonKinds = new Map(); // kind -> AddonInfo
    this.catalog = null;
    this._state = new Map(); // uid -> {state, shape, info, message, focus, choices, detail, seq, timer}
    this._handlers = new Set();
  }

  /** Subscribes to `{uid, state}` notifications (every state or shape change of a node). */
  onShape(handler) {
    this._handlers.add(handler);
    return () => this._handlers.delete(handler);
  }

  setCatalog(catalog) {
    this.catalog = catalog;
    this.classes = new Map(catalog.nodes.map((n) => [n.class_name, n]));
    this.addonKinds = new Map((catalog.addon_kinds || []).map((k) => [k.kind, k]));
  }

  info(className) {
    return this.classes.get(className) || null;
  }

  static _static(info) {
    return { inputs: info.inputs, outputs: info.outputs, events_in: info.events_in || [], events_out: info.events_out || [] };
  }

  /** The node's ports: the last resolved shape, else the class's static ports; null for a class the catalog lacks. */
  shapeOf(node) {
    const entry = this._state.get(node.uid);
    if (entry && entry.class_name === node.class_name && entry.shape) return entry.shape;
    const info = this.info(node.class_name);
    return info ? ShapeStore._static(info) : null;
  }

  /** `{state, info, message, focus, choices, detail}` of a node; `idle` for a node never resolved.
   *  Pass `className` to treat a uid reused by another class as unresolved. */
  stateOf(uid, className = null) {
    const e = this._state.get(uid);
    if (!e || (className !== null && e.class_name !== className)) return { state: "idle" };
    return { state: e.state, info: e.info, message: e.message, focus: e.focus, choices: e.choices, detail: e.detail };
  }

  forget(uid) {
    const e = this._state.get(uid);
    if (!e) return;
    if (e.timer) this._timers.clear(e.timer);
    e.seq += 1; // an answer still on its way belongs to the forgotten node
    this._state.delete(uid);
  }

  _notify(uid) {
    for (const h of [...this._handlers]) h({ uid, ...this.stateOf(uid) });
  }

  /** Whether a change of `param` on a node of this class needs a new resolve now: not for a class resolved by its Check button. */
  dependsOn(className, param) {
    const info = this.info(className);
    return Boolean(info && info.dynamic && !info.dynamic.check && info.dynamic.depends_on.includes(param));
  }

  /** Whether the class is resolved only when the person presses Check. */
  isChecked(className) {
    return Boolean(this.info(className)?.dynamic?.check);
  }

  /** Whether a checked node's params have changed since its last resolve (its shape may no longer be the one they give). */
  isStale(node) {
    const entry = this._state.get(node.uid);
    const info = this.info(node.class_name);
    if (!info?.dynamic) return false;
    return !entry || entry.class_name !== node.class_name || entry.seen !== ShapeStore._key(info, node);
  }

  static _key(info, node) {
    return JSON.stringify(info.dynamic.depends_on.map((name) => node.params[name] ?? null));
  }

  /** Whether the class's ports depend on what feeds input `port` (the wires, not the params). */
  dependsOnWire(className, port) {
    const info = this.info(className);
    return Boolean(info && info.dynamic && (info.dynamic.wired || []).includes(port));
  }

  /** Resolves now (a node just added, or a document just loaded). Static classes stay static. */
  resolveNow(node) {
    const info = this.info(node.class_name);
    if (!info || !info.dynamic) return Promise.resolve();
    return this._run(node);
  }

  /** Resolves after the class's debounce; later calls for the same node restart the wait. */
  schedule(node) {
    const info = this.info(node.class_name);
    if (!info || !info.dynamic) return;
    const entry = this._entry(node.uid, node.class_name);
    if (entry.timer) this._timers.clear(entry.timer);
    entry.state = "resolving";
    this._notify(node.uid);
    entry.timer = this._timers.set(() => {
      entry.timer = null;
      this._run(node);
    }, info.dynamic.debounce_ms ?? DEFAULT_DEBOUNCE_MS);
  }

  /** The entry for `uid`, replaced when the uid now belongs to another class (a reloaded document). */
  _entry(uid, className) {
    let entry = this._state.get(uid);
    if (!entry || entry.class_name !== className) {
      if (entry) {
        if (entry.timer) this._timers.clear(entry.timer);
        entry.seq += 1; // an answer for the old class must not land on the new one
      }
      entry = { class_name: className, state: "idle", shape: null, seq: 0, timer: null };
      this._state.set(uid, entry);
    }
    return entry;
  }

  async _run(node) {
    const entry = this._entry(node.uid, node.class_name);
    if (entry.timer) {
      this._timers.clear(entry.timer);
      entry.timer = null;
    }
    const seq = ++entry.seq;
    const seen = ShapeStore._key(this.info(node.class_name), node);
    entry.state = "resolving";
    this._notify(node.uid);
    let answer;
    let timer = null;
    try {
      const timedOut = new Promise((_, reject) => { timer = this._timers.set(() => reject(new Error("the server did not answer in time")), RESOLVE_TIMEOUT_MS); });
      answer = await Promise.race([this._resolve(node.class_name, { params: node.params, settings: this._settings(), wired: this._wiredOf(node) }), timedOut]);
      if (timer !== null) this._timers.clear(timer);
    } catch (err) {
      if (timer !== null) this._timers.clear(timer);
      if (seq !== entry.seq) return;
      entry.seen = seen;
      entry.state = "error";
      entry.message = err.message || String(err);
      this._notify(node.uid);
      return;
    }
    if (seq !== entry.seq) return; // a newer request is on its way
    entry.seen = seen;
    entry.state = answer.state;
    entry.info = answer.info || "";
    entry.message = answer.message || null;
    entry.focus = answer.focus || null;
    entry.choices = answer.choices || {};
    entry.detail = answer.detail || {};
    if (answer.state !== "error") {
      entry.shape = { inputs: answer.inputs, outputs: answer.outputs, events_in: this.info(node.class_name).events_in || [], events_out: this.info(node.class_name).events_out || [] };
    }
    this._notify(node.uid);
  }
}
