// @ts-check
/* lib/executions.js -- the server's runs of graphs, as calls. Every page that lists, reads or ends a run goes through here. */

import { api } from "./api.js";

const ROOT = "/graphs/executions";

export class Executions {
  /** @param {(path: string, options?: object) => Promise<any>} [request]  what a test puts in place of the server. */
  constructor(request = api) {
    this.request = request;
  }

  /**
   * A page of runs, newest first. @param {{limit: number, app?: string}} filter  `app`: only the runs that app started.
   * @returns {Promise<{executions: any[], count: number}>}
   */
  list({ limit, app }) { return this.request(`${ROOT}?limit=${limit}${app === undefined ? "" : `&app=${encodeURIComponent(app)}`}`); }

  /** One run with its graph and the results so far. @param {number} id */
  get(id) { return this.request(`${ROOT}/${id}`); }

  /** @param {object} graph  @param {{name?: string|null, mode?: "auto"|"parallel"|"queue"}} [options] */
  start(graph, { name = null, mode = "auto" } = {}) { return this.request("/graphs/run", { method: "POST", body: { graph, mode, name } }); }

  /** A waiting run is cancelled the same way a running one is stopped. @param {number} id */
  stop(id) { return this.request(`${ROOT}/${id}/stop`, { method: "POST" }); }

  /** @param {number} id  @param {string} name  empty clears it */
  rename(id, name) { return this.request(`${ROOT}/${id}`, { method: "PATCH", body: { name } }); }

  /** Delete the history of finished runs. */
  wipe() { return this.request(ROOT, { method: "DELETE" }); }

  /** Ask a node of a running graph to do one of its actions. @param {number} id  @param {string} node  @param {string} action */
  act(id, node, action) { return this.request(`${ROOT}/${id}/actions`, { method: "POST", body: { node, action } }); }

  /** The recorded monitor frames of one stream. @param {number} id  @param {string} stream */
  monitorFrames(id, stream) { return this.request(`${ROOT}/${id}/monitor/${encodeURIComponent(stream)}`); }
}

export const executions = new Executions();

/** Where a run's full log opens in the browser. @param {number} id */
export const logUrl = (id) => `/api/v1${ROOT}/${id}/log`;
