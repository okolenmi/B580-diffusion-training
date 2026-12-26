/* The server's monitor streams (live telemetry and run state, one bus per id), in one place: their paths, and reading a frame.

   A stream opens with `{"type": "connected"}` and replays what the bus holds, on every (re)connect: whoever keeps state from the
   frames drops it on that frame. */

import { sse } from "../api.js";

const BASE = "/monitor";

export const monitorPath = (id) => `${BASE}/${encodeURIComponent(id)}/stream`;

/** Several buses over one connection; each frame arrives as `{bus, frame}`. */
export const monitorsPath = (ids) => `${BASE}/stream?${ids.map((id) => `ids=${encodeURIComponent(id)}`).join("&")}`;

/** The frame a message's text holds, or null when it is not a JSON object. */
export function parseFrame(text) {
  try {
    const frame = JSON.parse(text);
    return frame && typeof frame === "object" && !Array.isArray(frame) ? frame : null;
  } catch {
    return null;
  }
}

/**
 * Follow one bus. `onFrame(frame)` hears every readable frame and `onUnreadable()` each message that is not one.
 * @returns {{close: () => void}}
 */
export function openMonitor(id, { onFrame, onUnreadable, onOpen, onError }) {
  return sse(monitorPath(id), {
    onOpen,
    onError,
    onMessage: (message) => {
      const frame = parseFrame(message.data);
      if (frame) onFrame(frame);
      else onUnreadable?.();
    },
  });
}
