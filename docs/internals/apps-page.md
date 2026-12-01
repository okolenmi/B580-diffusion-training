# Apps page

`/apps`: a versioned page of cards over a graph the app owns. Formats: `../contracts/apps.md`. The old `/templates` page and its saved templates
are gone.

## How it works

- The graph is started empty or as a private copy of a library graph, and edited in the graph editor's app mode.
- Cards bind to fields and live views. There is one page, with edit and use modes, and a run takes typed values; runs record their origin.
- What is typed in use mode is kept by itself beside the document, without a version. Save, Edit graph and Delete exist in edit mode only.

## The editor

- Page tabs, and nested sections with tabs (several selected cards are boxed together in one step), headings and notes.
- Node forms, an inspector (title, look, move between sections), undo/redo, and a phone preview (lit while on).
- Cards are dragged onto a section or back out of it, and removed with Delete.
- The grid is fine (`grid: 2`, `frontend/js/board/grid.js`): half-size steps; pages saved on the coarse grid are converted when opened.

## Card kinds

- **Field cards** use the graph editor's own controls (model file pickers, text areas); one-line values are rows inside a box.
- **Action cards:** a button for a node's declared action. The trainer's **Save now** writes a checkpoint through the command inbox
  (`contracts/events.md`).
- **Status-line and result cards:** the trainer, Save Adapter and Load Model report them.
- **History card** with **Run again**; **queue card** with Cancel, an **Add to queue** button and a tabbed first page (Run, Charts, Runs).
- Cards are boxes with a coloured title tab.

## Checks

| What | Covered by |
|---|---|
| Backend and documents | CPU-tested (`test_apps.py`; section J for actions, section K for history and queue) |
| Action cards | `check_graph_core`, `check_pipeline`; end to end in the browser checks (`check_runs`: two Save nows, a file within a step, disabled when no run is going) |
| History, queue, status line | `check_pipeline`, `node --test`; browser-checked end to end on tiny stand-ins (status line, history and Run again, queue, Stop, a queued run that starts after the first is stopped) |
| Pages and editor | browser-checked against a real server on tiny CPU stand-ins (`tests/browser/check_apps`, `check_board`, `check_runs`, `check_generation`) |
| A real SDXL training through the page | not run: `TESTING.md` Critical C.2 |
