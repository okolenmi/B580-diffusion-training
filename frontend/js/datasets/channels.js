/* datasets/channels.js -- the open dataset's caption channels: the switch between them, which every panel shows on the channel the
   page is on, and the menus that add, rename and delete them. */

import { Choice } from "../lib/choice.js";
import { confirmDialog, promptDialog } from "../lib/dialog.js";
import { h } from "../lib/dom.js";
import { plural } from "../lib/format.js";
import { icon } from "../lib/icons.js";
import { Menu } from "../lib/menu.js";

export async function addChannel(state) {
  const name = (await promptDialog({ title: "Name of the new caption channel", ok: "Add" }))?.trim();
  if (name) await state.editChannel("add", name);
}

async function renameChannel(state, channel) {
  const name = (await promptDialog({ title: `Rename the ${channel} channel`, value: channel, ok: "Rename" }))?.trim();
  if (name && name !== channel) await state.editChannel("rename", channel, name);
}

async function deleteChannel(state, channel) {
  const captions = state.summary?.captioned[channel] || 0;
  const sure = await confirmDialog({
    title: `Delete the ${channel} channel?`,
    text: captions ? `${plural(captions, "caption")} will be removed. This cannot be undone.` : "It holds no captions.",
  });
  if (sure) await state.editChannel("delete", channel);
}

const channelItems = (state, channel) => [
  { label: `Rename ${channel}…`, onPick: () => renameChannel(state, channel) },
  { label: `Delete ${channel}…`, glyph: "trash", danger: true, onPick: () => deleteChannel(state, channel) },
];

const moreMenu = (title, items) => new Menu(h("button", { type: "button", class: "btn btn-secondary btn-small", title, "aria-label": title }, icon("more", 13)), items);

/** The button on one channel's own row that renames or deletes it. */
export const channelMenu = (state, channel) => moreMenu(`Rename or delete ${channel}`, () => channelItems(state, channel)).el;

/** @param {import("./library_state.js").LibraryState} state
 *  @param {{label: string, tabs?: boolean, hint?: (channel: string) => string}} how  `tabs`: they head the caption they switch.
 *  @returns {{el: HTMLElement, button: (channel: string) => HTMLElement|undefined}} */
export function channelChoice(state, { label, tabs = false, hint }) {
  const menu = moreMenu("Caption channels", () => [
    { label: "Add channel…", glyph: "plus", onPick: () => addChannel(state) },
    ...(state.channel ? channelItems(state, state.channel) : []),
  ]);
  const el = h("div", { class: tabs ? "channels channels-fill" : "channels" });
  let choice = null;
  let drawn = null;
  const draw = () => {
    const names = state.channels();
    if (String(names) !== drawn) {
      drawn = String(names);
      choice = names.length ? new Choice(names.map((c) => ({ id: c, label: c, title: hint?.(c) })),
        { className: tabs ? "seg seg-fill" : "seg", itemClass: "seg-btn", label, tabs, onPick: (c) => state.setChannel(c) }) : null;
      el.replaceChildren(choice ? choice.el : h("span", { class: "text-dim", text: "No caption channels" }), menu.el);
    }
    choice?.select(state.channel);
  };
  state.addEventListener("summary", draw);
  state.addEventListener("channel", draw);
  draw();
  return { el, button: (channel) => choice?.button(channel) };
}
