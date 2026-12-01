# Frontend

Plain JS modules and CSS served by the backend, no build step (`frontend/`); checked with `node --test` and `python -m tests.browser`
(`check_pages`, `check_editor`, `check_apps`, `check_monitor`) against the real backend.

## Pages

| Page | Holds |
|---|---|
| `/graph` | the editor, with views and a monitor, the run mode switch and the instance view |
| `/apps` | the Apps page (`apps-page.md`) |
| `/datasets` | image libraries |
| `/monitor/<id>` | the standalone training monitor (`monitor.html`, `js/monitor.js`): charts of one run's step reports; its last-N / freeze / slider window is the same `board/view.js` model the board charts use |
| `/` (start) | server, card, PyTorch and node-library status; a getting-started list; latest runs; card memory |
| settings | sections: folders, Python environment (with a live check and prompt-file downloads), interface, housekeeping, server |
| setup | locks the rest of the app until finished; reopens when the chosen environment is gone |
| help | a searchable guide with troubleshooting entries |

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
