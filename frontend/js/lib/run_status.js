// @ts-check
/* A run's status, as every page reads it: whether it is still going, and the badge that says it. */

import { h } from "./dom.js";

const ACTIVE = new Set(["planned", "queued", "running"]);
const BADGE = { planned: "idle", queued: "idle", running: "running", finished: "completed", error: "failed", stopped: "cancelled" };

/** Whether a run with this status can still change: waiting to start, or running. @param {string} status */
export const isActive = (status) => ACTIVE.has(status);

/** @param {string} [status] */
export const badgeClass = (status) => `status-badge status-${(status && BADGE[status]) || "idle"}`;

/** @param {string} status */
export const statusBadge = (status) => h("span", badgeClass(status), status);
