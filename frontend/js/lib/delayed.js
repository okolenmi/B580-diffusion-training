// @ts-check
/* lib/delayed.js -- work that happens later: a call waiting its turn (a debounce, the next poll, a label going back), and an
   answer that may only take so long. `timers` is what a test replaces. */

/** @typedef {{set: (run: () => void, ms: number) => any, clear: (id: any) => void}} Timers */

/** @type {Timers} */
const BROWSER = { set: (run, ms) => setTimeout(run, ms), clear: (id) => clearTimeout(id) };

/** At most one waiting call of `run`: asking again puts it off, so a burst of edits becomes one call and a poll re-arms itself. */
export class Delayed {
  /** @param {() => void} run  @param {number} ms  @param {{timers?: Timers}} [options] */
  constructor(run, ms, { timers = BROWSER } = {}) {
    this.run = run;
    this.ms = ms;
    this.timers = timers;
    /** @type {any} */
    this.id = null;
  }

  /** Waiting for its turn. */
  get pending() { return this.id !== null; }

  /** Call `run` in `ms` from now, instead of whatever was waiting. */
  restart(ms = this.ms) {
    this.cancel();
    this.id = this.timers.set(() => { this.id = null; this.run(); }, ms);
  }

  cancel() {
    if (this.id !== null) this.timers.clear(this.id);
    this.id = null;
  }
}

/**
 * `promise`, rejected with `message` when it takes longer than `ms`.
 * @template T
 * @param {Promise<T>} promise  @param {number} ms  @param {string} message  @param {Timers} [timers]
 * @returns {Promise<T>}
 */
export function within(promise, ms, message, timers = BROWSER) {
  /** @type {Delayed} */
  let limit;
  const late = new Promise((_, reject) => {
    limit = new Delayed(() => reject(new Error(message)), ms, { timers });
    limit.restart();
  });
  return Promise.race([promise, late]).finally(() => limit.cancel());
}
