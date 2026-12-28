/* datasets/delete_dataset.js -- deleting a whole dataset, asked for the same way from its card and from its own page. */

import { confirmDialog } from "../lib/dialog.js";
import { errText } from "../lib/errors.js";
import { plural } from "../lib/format.js";
import { datasets } from "./client.js";

/** True when the person confirmed and it is gone.  @param {{name: string, images: number}} dataset  @param {Function} note */
export async function deleteDataset(dataset, note) {
  const ok = await confirmDialog({
    title: `Delete “${dataset.name}”?`,
    text: `Its ${plural(dataset.images, "image")}, captions, sets and latent caches are removed from the dataset folder. The picture files themselves are not touched.`,
  });
  if (!ok) return false;
  try {
    await datasets.remove(dataset.name);
  } catch (err) {
    note(errText(err), "error");
    return false;
  }
  note(`Deleted ${dataset.name}.`);
  return true;
}
