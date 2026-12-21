# Contract: datasets (image libraries) API

A dataset is a folder `datasets/<name>/` holding `library.sqlite` (images by content hash with their size, path and captions,
and named sets) and `caches/<vae>/` (latent caches, built by runs). Images stay where they are on disk. The old trajectory
datasets (`metadata.db`, shards) are gone from the page and the API.

All routes are under `/api/v1/datasets`; errors use the one envelope.

| Route | Purpose |
|---|---|
| `GET /` | `{datasets: [{name, images, bytes, sets: {name: count}, captioned: {channel: count}, orientation: {portrait, square, landscape}, noise: {images, ranged, bins: [20 counts]}, covers: [image id x4], caches: [{vae, label, files, bytes}]}]}` |
| `POST /` `{name}` | create an empty dataset (201; 409 exists; 422 unusable name) |
| `DELETE /{name}` | remove the library and its caches, never the image files |
| `GET /{name}/images?set=&q=&missing=&offset=&limit=` | `{total, items: [{id, path, width, height, bytes, captions: {text, tags, desc}, range: [low, high] or null, sets: [names besides all]}]}`, newest first; `q` matches captions and paths; `missing=<channel>` keeps only images without a caption there (422 for an unknown channel) |
| `GET /{name}/image-shapes?set=&q=&missing=` | `{ids, ratios}` every image the same filters select, newest first, with width / height of each: the whole set can be laid out, and "select all" can reach every id, before any picture is loaded |
| `POST /{name}/images/lookup` | `{ids}` (at most 300) → `{items}` described as in `/images`, in the order asked; ids that are gone are left out (422 over the cap) |
| `GET /{name}/report?channel=` | what to check before a run: `{images, sizes, distinct_sizes, smallest_side, empty_captions, repeated_captions, distinct_captions, tags, distinct_tags}` |
| `GET /{name}/images/{id}/file?thumb=N` | the picture or a WebP thumbnail; by id only, never by path |
| `POST /{name}/captions` | `{ids|null, set, query, channel, mode: set|prepend|append|replace|clear, text, find}`; `ids: null` = everything the set and query select; prepend/append skip an image that already has the text there |
| `POST /{name}/ranges` | `{ids, low, high}` the part of the noise scale these images may teach, as the clean fraction (0 pure noise, 1 clean; 0 <= low < high <= 1); `low` null, or the whole scale, takes the range away; 422 for an invalid range. Returns `{changed}`. A run uses the ranges only with the Noise Windows addon on the Noiser (`internals/noise-ranges.md`) |
| `POST /{name}/images/remove` | `{ids, set|null}` out of a set, or out of the dataset when `set` is null |
| `POST /{name}/sets` | `{name, ids}` add images to a set (created when new) |
| `DELETE /{name}/sets/{set}` | delete a set (not `all`) |
| `DELETE /{name}/caches/{vae}` | delete one latent cache |
| `GET /{name}/health?deep=` | what is broken: `{problems: [{key, area: images|thumbnails|latents|hex, kind, detail, count, fixes}]}`; `deep` also reads every picture file and compares its content (without it only a missing file or a changed size is seen) |
| `POST /{name}/health/repair` | `{action: relink|adopt|remove|clean, keys|null, folder, deep}` → `{fixed, failed: [{key, why}]}`; `keys: null` = every problem that offers the action; `relink` searches `folder` for the same content; `adopt` registers a changed file under its new content, keeping captions, noise range, scores and sets; `clean` deletes derived files only; refused (422) while an import runs. Picture files are never touched |
| `POST /{name}/imports` | `{folder, recursive, set}` read a folder in the background (202; one at a time per dataset); sidecar `name.txt`, `name.tags.txt`, `name.desc.txt` become captions |
| `GET /{name}/imports` | jobs of this server run, newest first: `{id, state: running|done|failed, done, total, added, known, skipped, error}` |

The node pickers list datasets through `GET /api/v1/catalog/libraries` (names that have a `library.sqlite`).
Not built yet: generating images with a teacher checkpoint into a dataset; uploading images from the browser.

## The page (`frontend/js/datasets/`)

`/datasets` shows cards (a mosaic of the newest pictures, caption completeness, sets and caches); the dashed first card creates one.
`/datasets/{name}` is a workbench:

- **Mosaic** (`mosaic.js`), two layouts chosen in the toolbar and remembered in the browser. The page first asks for the shape of every picture of the view (`image-shapes`), plans the layout of the **whole set** from them, and then loads pictures by id (`images/lookup`) in the reading order of that plan, 80 at a time, so what is loaded is always the top of a finished layout: no part of the width waits empty for pictures that come later, however the import order runs (a folder of portraits followed by a folder of landscapes ends level too). *Balanced* (`packing.js`, default) cuts the width into columns of different widths, each serving one shape (narrow for tall pictures, wide for wide ones); a picture is as wide as its column, so its area is about the wanted one, and column widths follow the share of each shape. Column shapes come from an even sample of the whole set, and pictures are placed in a fixed shuffle of the import order, so the columns end at about the same height (within 1-5%). On mixed sets the 5th-95th percentile area ratio is about 1.4-1.5x (rows: 2-3x) and about 6-10% of the space is empty (mostly the gaps and the ragged bottom). *Rows* (`layout.js`) is a justified-row grid where wide pictures come out bigger, in import order. Both keep every picture's exact proportions. The plan is made again after a resize settles (120 ms) or a change of tile size, mode, search or set, and tiles are absolutely positioned; the displayed order is reading order (top to bottom), which Balanced does not keep equal to the dataset order. Tile size slider; infinite scroll over the loaded part.
- **Selection** (`selection.js`): click, Ctrl/Cmd-click toggles, Shift-click ranges, `Select all` takes every id of the view (loaded or not, from the shapes already fetched). Keys: arrows move to the geometrically nearest tile in that direction (the layout is uneven; the viewer and ranges follow the displayed order, which Balanced reorders by shape), Space/Enter opens the full-size viewer, Esc clears, Ctrl+A selects all, Delete removes after a confirmation.
- **Inspector** beside the mosaic: *Selection* tab (one image: preview, caption editor that saves by itself on idle, blur, image change and channel change, sets; several: a noise range slider (applies on release), bulk caption edit with a preview of the result on the first image, a noise range for all of them (applies on its button), add to a set, take out of the current set, remove) and *Library* tab (facts and shapes, caption completeness with "show missing", the report: repeated and empty captions, sizes and most used tags folded away until opened, sets, latent caches, and *Files and caches*: the check above, run on demand, with a button for each repair). The noise coverage section draws how many images teach each twentieth of the scale and warns about parts that fewer than 30% of the images reach. A picture with a range shows a thin bar on its tile.
- **Set tabs** above the mosaic; dragging the selection onto a set tab adds it to that set.
- **Import** dialog with progress; a pill in the page header keeps the progress visible after the dialog is closed.

`LibraryState` is the one object the panels share (view, loaded images, selection, operations); panels listen to its events and never call the API for the dataset themselves.
