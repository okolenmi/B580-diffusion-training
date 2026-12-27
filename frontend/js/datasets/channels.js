/* datasets/channels.js -- the switch between the caption channels; every one of them shows the channel the page is on. */

import { Choice } from "../lib/choice.js";
import { CHANNELS } from "./client.js";

/** @param {import("./library_state.js").LibraryState} state
 *  @param {{label: string, tabs?: boolean, hint?: (channel: string) => string}} how  `tabs`: they head the caption they switch. */
export function channelChoice(state, { label, tabs = false, hint }) {
  const choice = new Choice(CHANNELS.map((c) => ({ id: c, label: c, title: hint?.(c) })),
    { className: tabs ? "seg seg-fill" : "seg", itemClass: "seg-btn", label, tabs, chosen: state.channel, onPick: (c) => state.setChannel(c) });
  state.addEventListener("channel", () => choice.select(state.channel));
  return choice;
}
