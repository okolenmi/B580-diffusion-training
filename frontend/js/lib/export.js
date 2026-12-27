/* What leaves the page: the clipboard and file downloads. */

import { h } from "./dom.js";

/** Copies `text`. The clipboard API needs a secure page (a server opened from another machine is not one), so a hidden textarea
 *  is the fallback. Resolves to whether it worked. */
export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = h("textarea", { style: "position:fixed;opacity:0;pointer-events:none" });
    area.value = text;
    document.body.append(area);
    area.select();
    let done = false;
    try { done = document.execCommand("copy"); } catch { /* refused */ }
    area.remove();
    return done;
  }
}

/** Offer `text` to the person as a file called `filename`. */
export function download(filename, text, type) {
  const link = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000); // the download reads the blob after the click returns
}
