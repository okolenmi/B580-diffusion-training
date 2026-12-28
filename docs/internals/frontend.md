# Frontend

Plain JS modules and CSS served by the backend, no build step (`frontend/`); checked with `node --test` and `python -m tests.browser`
(`check_pages`, `check_editor`, `check_apps` and the other `tests/browser/check_*.py`) against the real backend.

## Pages

| Page | Holds |
|---|---|
| `/graph` | the editor, with views and a monitor, the run mode switch and the instance view |
| `/apps` | the Apps page (`apps-page.md`) |
| `/datasets` | image libraries |
| `/` (start) | server, card, PyTorch and node-library status; a getting-started list; latest runs; card memory |
| settings | sections: folders, Python environment (with a live check and prompt-file downloads), interface, housekeeping, server |
| setup | locks the rest of the app until finished; reopens when the chosen environment is gone |
| help | a searchable guide with troubleshooting entries |

Start, settings, help, the Apps list and the Datasets list share one reading column (1240 px, centred, title and body alike; `style.css`).
The graph editor, an app's own page and an open dataset use the whole width. The graph editor starts with its two side panels closed on a
window narrower than 900 px, unless a choice is kept in the browser.

## Code layout

`frontend/js/` imports one way only: `lib/` imports nothing outside `lib/`; `board/` (monitor displays and boards) imports `lib/`; the
editor, apps and datasets build on those; the page entry files sit on top (`frontend/tests/layers.test.mjs`). What more than one page does
has one module in `lib/`: the server API (`api.js`), elements, HTML and SVG (`dom.js`), modal dialogs and the two questions asked in one
(`dialog.js`), a panel beside its button (`popover.js`) and the menu of actions built on it (`menu.js`), switches and tab strips (`choice.js`), icons (`icons.js`), progress bars (`meter.js`), titled blocks and "name: value" lines (`panel.js`), a graph's problem lines (`issue_list.js`), the server's runs as calls (`executions.js`), a call waiting its turn and an answer with a time limit (`delayed.js`), what the browser remembers (`storage.js`), quantity wording (`format.js`), run status
(`run_status.js`), monitor streams (`monitor_stream.js`), input controls (`controls.js`, `ports.js`), clipboard and downloads (`export.js`),
word search (`search.js`), CSV (`csv.js`), the journal (`journal_client.js`, `log.js`).

On the dataset page a window that asks for a few answers and does one thing is a `datasets/form_dialog.js`; one whose work goes on in the
background (import, captioning) is a `datasets/job_dialog.js`, which draws the progress, the header pill and the outcome. A dialog that acts on images
asks which ones with `datasets/scope.js`, never with a field of its own.

The panel that adds things to a board in edit mode (apps and graph views) is `board/block_tray.js`; what it offers is `board/tray.js`.

## Graph editor

- **Two sessions:** a free canvas kept in the browser, and `/graph?app=<name>`, which edits an app's own graph with a Save bar
  (`graph/app_session.js`).
- **Node size:** nodes are resizable by their corner (the width always, the height where a picture can stretch).
- **Text fields:** multi-line fields (Prompt, Negative) are boxes with a small coloured name tab (`ui.tone` on the port) that stay inside the
  card at any width.
- **Pictures on Preview Image cards:** live and final share one `<img>` that loads off-screen and swaps only decoded pictures, newest request
  first (`graph/node_preview.js`, `board/picture_swap.js`).
- **Palette:** nodes added from it get their class's default addons.
- **Graph settings:** behind a gear in the corner of the canvas: an overlay with each setting explained under its control, a count of the ones
  that differ from their defaults, per-row Reset and Reset all (`graph/settings_gear.js`, `settings_form.js`).

## Watch mode: groups and room

- Every display module declares a `group` (`overview, loss, speed, memory, pictures, files`; `graph/modules.py GROUPS`) and may be off by
  default (`on_by_default=False`: it needs a setting, or is rarely read). Their sizes are written for the coarse grid.
- `board/looks.js` is the one place that says what a display is made of and how much room it takes. Each kind has a **container**
  (`LOOKS`): `meter` (progress, scalar: compact), `readout` (result: a list of values, its name above), `console` (line, status, text:
  a dark monospace box: the name, the text and a Copy button in one row, the text wrapping inside its own column. Text a node keeps rewriting is `board/live_text.js`: an update waits while the reader has a selection in it),
  `plot` (chart, bars: at least 340 / 200 px) and `picture` (image, compare: the full row, each picture at its own size). A module's
  own `size` is optional and only an override: without it the kind decides, so a progress bar is never given a chart's room.
- **Node monitor** (Watch mode, top section): one section per node, with a tab per group and a "Displays" list at the right of the
  section (under it on a narrow one) that switches any display of the node on or off whichever tab is open. A node none of whose
  displays has anything to show yet takes no room: its name goes into one dim line below the others ("Nothing to show yet: ..." for nodes with displays on, "Switched off: ..." for nodes with none on); each name opens the node with its Displays list, so a display can be switched on. There is never a sentence in place of a list. A plot or a
  console that keeps a height of its own has a width button and a drag handle; a picture box has Fit / 100% / 200% (fit scales a
  picture down to the box, the others keep its own size and scroll sideways). All of it is remembered per node class and display in
  this browser (`graph2.monitor.layout`).
- **New monitor view**: `board/monitor_plan.js` lays out the on-by-default displays of the graph's nodes under one heading per group, a
  group always on fresh rows; "Standard layout" in the tray of a monitor view in Edit mode rebuilds a view that way after asking. A view
  is a flat page, so the groups are headings and not tabs.
- **Watch tabs:** Watch shows one of three pages under a tab strip (`#watch-tabs`, remembered as `g2.watch`): Monitor (the node
  monitors), Views (the saved boards with their toolbar) and Runs (the history with its hint and "Wipe history"). `body[data-watch]` says
  which; the CSS hides the other two. The canvas stage and its corner gear are hidden in Watch, since the gear only holds graph
  settings that Watch cannot change. `.gs-gear` is `flex: none; aspect-ratio: 1`, so the round button cannot be squeezed into an ellipse
  in any mode.
- **Loss chart:** symlog keeps a linear middle band (sized by the main line's average) between logarithmic ends; on a plot shorter than
  220 px the ends take 18% each instead of 25%, and from 200 px the band has rules of its own besides its two edges. The chart's controls
  stay on one row.
