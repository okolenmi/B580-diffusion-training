# Contract: datasets (image libraries) API

A dataset is a folder `datasets/<name>/` holding `library.sqlite` (images by content hash with their size, path and captions,
and named sets) and `caches/<vae>/` (latent caches, built by runs). Images stay where they are on disk. The old trajectory
datasets (`metadata.db`, shards) are gone from the page and the API.

All routes are under `/api/v1/datasets`; errors use the one envelope.

Some routes act on a **scope**: `{ids, set, query, missing}`, all optional. `ids` names the images (unknown ones are left out);
without them it is everything `set` (default `all`), `query` and `missing` select.

| Route | Purpose |
|---|---|
| `GET /` | `{datasets: [{name, images, bytes, sets: {name: count}, captioned: {channel: count}, orientation: {portrait, square, landscape}, noise: {images, ranged, bins: [20 counts]}, covers: [image id x4], caches: [{vae, label, files, bytes}]}]}` |
| `POST /` `{name}` | create an empty dataset (201; 409 exists; 422 unusable name) |
| `DELETE /{name}` | remove the library and its caches, never the image files |
| `GET /{name}/images?set=&q=&missing=&offset=&limit=` | `{total, items: [{id, path, width, height, bytes, captions: {text, tags, desc}, scores: {channel: value}, range: [low, high] or null, sets: [names besides all]}]}`, newest first; `q` matches captions and paths; `missing=<channel>` keeps only images without a caption there (422 for an unknown channel) |
| `GET /{name}/image-shapes?set=&q=&missing=` | `{ids, ratios}` every image the same filters select, newest first, with width / height of each: the whole set can be laid out, and "select all" can reach every id, before any picture is loaded |
| `POST /{name}/images/lookup` | `{ids}` (at most 300) → `{items}` described as in `/images`, in the order asked; ids that are gone are left out (422 over the cap) |
| `GET /{name}/report?channel=` | what to check before a run: `{images, sizes, distinct_sizes, smallest_side, empty_captions, repeated_captions, distinct_captions, tags, distinct_tags}` |
| `GET /{name}/images/{id}/file?thumb=N` | the picture or a WebP thumbnail; by id only, never by path |
| `POST /{name}/scope` | a scope → `{images, uncaptioned: {channel: count}}`: how much an operation on it would touch |
| `POST /{name}/captions` | a scope plus `{channel, mode: set|prepend|append|replace|clear, text, find}`; prepend/append skip an image that already has the text there |
| `POST /{name}/export/kohya` | a scope plus `{folder, channel, name, repeats, resolution, link}` → `{images, empty, folder, config}`: the pictures, `.txt` captions of one channel and a `dataset.toml` |
| `POST /{name}/ranges` | `{ids, low, high}` the part of the noise scale these images may teach, as the clean fraction (0 pure noise, 1 clean; 0 <= low < high <= 1); `low` null, or the whole scale, takes the range away; 422 for an invalid range. Returns `{changed}`. A run uses the ranges only with the Noise Windows addon on the Noiser (`internals/noise-ranges.md`) |
| `POST /{name}/images/remove` | `{ids, set|null}` out of a set, or out of the dataset when `set` is null |
| `POST /{name}/sets` | `{name, ids}` add images to a set (created when new) |
| `DELETE /{name}/sets/{set}` | delete a set (not `all`) |
| `DELETE /{name}/caches/{vae}` | delete one latent cache |
| `GET /{name}/health?deep=` | what is broken: `{problems: [{key, area: images|thumbnails|latents|hex, kind, detail, count, fixes}]}`; `deep` also reads every picture file and compares its content (without it only a missing file or a changed size is seen) |
| `POST /{name}/health/repair` | `{action: relink|adopt|remove|clean, keys|null, folder, deep}` → `{fixed, failed: [{key, why}]}`; `keys: null` = every problem that offers the action; `relink` searches `folder` for the same content; `adopt` registers a changed file under its new content, keeping captions, noise range, scores and sets; `clean` deletes derived files only; refused (422) while an import runs. Picture files are never touched |
| `POST /{name}/imports` | `{folder, recursive, set}` read a folder in the background (202; one at a time per dataset); sidecar `name.txt` (channel `text`) and `name.<channel>.txt` become captions |
| `POST /{name}/channels` | `{action: add|rename|delete, channel, to}` → `{channels, captions_removed}`; 422 for a malformed name, a taken one or an unknown channel |
| `GET /{name}/imports` | jobs of this server run, newest first: `{id, state: running|done|failed, done, total, added, known, skipped, error}` |

A graph narrows a set to named images with the Dataset Library node's `only` (ids separated by spaces or commas).

The node pickers list datasets through `GET /api/v1/catalog/libraries` (names that have a `library.sqlite`) and caption channels through
`GET /api/v1/catalog/channels?dataset=a&dataset=b` (the union, in order; every dataset when none is named) → `{names}`.

## Caption channels

Every dataset keeps its own list of channels (`[a-z][a-z0-9_]{0,31}`). A new dataset has none; one appears when it is added on the page,
read from a sidecar file, or first written by a captioning node, and any of them can be renamed or deleted. The dataset list gives it as
`channels`, in the order they were made. Reading an unknown channel (a filter, a required channel, a training snapshot) is an error.
Not built yet: generating images with a teacher checkpoint into a dataset; uploading images from the browser.

## The page (`frontend/js/datasets/`)

`/datasets` shows cards (a mosaic of the newest pictures, caption completeness, sets and caches); the dashed first card creates one.
`/datasets/{name}` is a workbench. What stands on the page is what is used all the time; the rest is one menu away, and every
action on images says which images it means.

- **Header**: *Caption images…*, *Import images*, and a "⋯" menu with what is rarely wanted: *Export for kohya…*, *Files and
  caches…* (latent caches, and the check above with a button for each repair) and *Delete dataset…*.
- **Toolbar**: search, caption filter (with *Show all* to leave it), which caption channel is shown (with a "+" menu that adds, renames and deletes channels; the same switch heads the caption editors), the number of images, and
  a view button holding the layout and tile size.
- **Mosaic** (`mosaic.js`), two layouts chosen behind the toolbar's view button and remembered in the browser. The page first asks for the shape of every picture of the view (`image-shapes`), plans the layout of the **whole set** from them, and then loads pictures by id (`images/lookup`) in the reading order of that plan, 80 at a time, so what is loaded is always the top of a finished layout: no part of the width waits empty for pictures that come later, however the import order runs (a folder of portraits followed by a folder of landscapes ends level too). *Balanced* (`packing.js`, default) cuts the width into columns of different widths, each serving one shape (narrow for tall pictures, wide for wide ones); a picture is as wide as its column, so its area is about the wanted one, and column widths follow the share of each shape. Column shapes come from an even sample of the whole set, and pictures are placed in a fixed shuffle of the import order, so the columns end at about the same height (within 1-5%). On mixed sets the 5th-95th percentile area ratio is about 1.4-1.5x (rows: 2-3x) and about 6-10% of the space is empty (mostly the gaps and the ragged bottom). *Rows* (`layout.js`) is a justified-row grid where wide pictures come out bigger, in import order. Both keep every picture's exact proportions. The plan is made again after a resize settles (120 ms) or a change of tile size, mode, search or set, and tiles are absolutely positioned; the displayed order is reading order (top to bottom), which Balanced does not keep equal to the dataset order. Tile size slider; infinite scroll over the loaded part.
- **Selection** (`selection.js`): click, Ctrl/Cmd-click toggles, Shift-click ranges, `Select all` takes every id of the view (loaded or not, from the shapes already fetched). Keys: arrows move to the geometrically nearest tile in that direction (the layout is uneven; the viewer and ranges follow the displayed order, which Balanced reorders by shape), Space/Enter opens the full-size viewer, Esc clears, Ctrl+A selects all, Delete removes after a confirmation.
- **Selection bar** under the mosaic while anything is selected: *Caption…*, *Add to set* (the sets, or a new one), *Take out*
  of the set being looked at, *Export…* and *Remove*.
- **Which images** (`scope.js`): the caption and export dialogs offer the selection, the set or what the search and filter show,
  and the whole dataset, starting from the most specific. The caption dialog says, before the run is started, how many images
  each step will write to and how many already have that caption.
- **Inspector** beside the mosaic follows the selection. Nothing selected: the dataset (facts and shapes, caption completeness
  with "show missing" and buttons that open the caption dialog on the whole dataset, the noise coverage when any image has a
  range, and the report: repeated and empty captions, sizes and most used tags folded away until opened). One image: preview,
  scores, caption editor that saves by itself on idle, blur, image change and channel change, its sets, and its noise range
  (folded unless it has one; applies on release). Several: bulk caption edit with a preview of the result on the first image,
  and a noise range for all of them (applies on its button). The noise coverage draws how many images teach each twentieth of
  the scale and warns about parts that fewer than 30% of the images reach. A picture with a range shows a thin bar on its tile.
- **Set tabs** above the mosaic, shown once there is a set; dragging the selection onto one adds it; the open set's "⋯" deletes it.
- **Import** dialog with progress, adding to the set being looked at; a pill in the page header keeps the progress visible after
  the dialog is closed.

`LibraryState` is the one object the panels share (view, loaded images, selection, operations); panels listen to its events and never call the API for the dataset themselves.

## Captioners

A captioner is a captioner node class (catalog category `Captioners`, one per supported model) with a name, kept in `captioners.json` in the server's data folder.
The node's port groups say when a value is chosen: a saved captioner holds `model` and `run` (which files, how they load); each step of a run gives
`channel` and `options` (the groups `output`, `more`, `text`: what gets written); `overwrite` and `limit` are chosen once per run.

| Route | Does |
|---|---|
| `GET /api/v1/captioners` | `{captioners: [{name, node, params}]}` |
| `PUT /api/v1/captioners/{name}` | `{node, params, replaces}`; 422 for a class that is no captioner, a stray or missing setting, or a taken name |
| `DELETE /api/v1/captioners/{name}` | forgets it |
| `POST /api/v1/captioners/graph` | `{dataset, set, only, overwrite, limit, steps: [{captioner, channel, options}]}` → the graph that runs them in turn; two steps cannot share a channel |
