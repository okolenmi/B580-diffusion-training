# ACTIVE TASK: one general class per job (code unification)

Started 2026-12-21. Owner's standing rules are in `AGENTS.md`, section "Code unification". This file is the working state of the task: read it first in every
session, keep it true, and delete the notes of a region when the region is finished.

## Goal

Quality of code usage and structure, not smaller files. Wherever two or more objects do the same job in different ways, replace them with one general class that
fits all of them, put that class where it belongs (move files and packages when it makes the structure cleaner), migrate every object to it and delete the old
implementations. Work from the deepest level of the dependency hierarchy upwards. The result should read like a teacher's example of good code.

## Method (every region, in this order)

1. **Collect** (no edits): map the region with the tools below, read the files the map points to, list the objects that do the same job, write their common traits
   and the differences that are real. Differences that are only spelling are not real.
2. **Design**: think of three different ways to unify, pick the best, say why (in the progress notes).
3. **Place**: decide where the general class lives; if a new package is needed, add its layer to `scripts/check_imports.py`.
4. **Migrate**: change every user to the general class, delete the old code, no parallel implementations left, honest names.
5. **Verify**: say what was compared with what (old behaviour against new, a result against the previous one) and what was not checked. Run only the checks that cover
   the region (`scripts/check_imports.py` always; the region's own check files; not the whole suite). Hardware items go to `TESTING.md`.
6. **Docs**: update `docs/status.md` and the `internals/` page of the region in the same commit.
7. **Close**: delete this region's progress notes here, set the status to COMPLETED.

Status values: PENDING, COLLECTING, IN PROGRESS, COMPLETED. A region may only start when everything it depends on (rows above it) is COMPLETED, except where its row says otherwise.

## Tools and facts collected (2026-12-21; do not collect again)

Installed in the sandbox with `pip install --break-system-packages pylint radon grimp vulture networkx`: `pyreverse` (class diagrams of one package: `pyreverse -o dot -p NAME PATH`),
`symilar` (exact clones), `radon` (size, complexity), `grimp` (import graph), `vulture` (dead code). `node`/`npx` exist for `jscpd` and `madge` on the frontend.
The project's own tool is `scripts/code_map.py` (`size`, `layers`, `similar`, `clones`, `idioms`; every command takes path prefixes, so one region can be examined alone; see its docstring).
The region table below was made with the same file lists. What the tool showed on the whole tree:

- 47k non-test Python lines in 550 files (`backend` 16.8k, `engine` 5.6k, `families` 4.6k, `nodes` 3.7k, `research` 3.0k, `data` 2.8k, `accept` 2.7k, `graph` 2.6k, `perf` 2.5k,
  `lab` 1.6k, `starters` 0.5k); frontend 15k JS lines; 1130 classes. No file over 700 lines, 5 functions over 90 lines: size is not the problem.
- Exact text clones (`symilar -d 8`): 0.08% of lines. The duplication is structural: the same job spelled differently. Rename-insensitive clone groups: 12 (listed in the region leads).
- Repeated idioms (count of files): atomic replace 11, sha256 digest 10, JSON file IO 21, safetensors IO 15, thread + stop-event loop 11, markdown table writer 14.
- Class pairs with the same method vocabulary and no common base: 24 (mostly an interface and its implementations; the family mirrors SDXL/Anima are the real ones).
- Dependency depth (grimp, sub-package level): 17 levels; `graph.*`, `families.api`, `backend.domain` and the leaf modules of `data`/`engine` are the deepest. Import cycles inside a
  sub-package: `backend.infrastructure.graph_run` <-> `graph_worker`, `families.general.adapters`, `families.general.quantize`, `research.hex.spec` <-> `vae`.
- Layer rules live in `scripts/check_imports.py` (`LAYERS`, `BACKEND_LAYERS`); the backend reaches the trainer tree only through pure packages (`graph`, `families.api`, `families.registry`).
  A primitive used by both has to be a new pure package at the bottom.

## Current work

**Region in work: none (R01, R01b, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12, R13, R14, R15, R16, R17, R18, R19, R20, R21, R22, R23, R24, R25, R26, R27, R28, R29, R30, R31, R32, R33 completed; R34 in progress).** Notes carried to later regions:

- `accept/comfy_forward.py` writes with `safetensors` directly on purpose (it runs in ComfyUI's Python, nothing of this repository is importable there).
- `accept/lora_map.weight_norms`, `data/latent_cache.read` and `data/ids.weights_identity` read single tensors or headers without loading the file: a different job from `TensorFile.read`; left.
- Report writers (`perf/`, `lab/`, `accept/`: `json.dumps` into `write_text`) are outputs, not state; the lab regions R18-R20 decide whether one shared report writer replaces them.
- Install ruff before running `scripts/check_quality.py` (without it the gate skips ruff silently enough to miss).
- `lab/engines.psnr` repeats `data/pixels.psnr` (with infinity for equal pictures); R20 moves it over.
- `npx jscpd` found little beyond import blocks, so the JS regions are read, not only scanned.
- The frontend handles `run_end` monitor frames that nothing sends (`board/series.js`, `monitor.js`). Saved streams from before may hold one, so R34 decides for both together.
- Apps still build elements with `document.createElement` and local helpers (`apps/{page,tray,list_view}.js`, R34).
- `monitor.js` still marks its chosen step count by hand; `lib/choice.js` is the control for that (R34).
- Browser checks of the editor can be flaky on a slow machine where the page redraws between two server frames; a failure that also shows on the untouched tree now and then is a page race to fix, not to rerun away.
- After a change to a shared primitive (`storage`, `hardware`, `background`) run every `tests/check_*.py`, not only the ones near the change: `check_optim` was broken by R01 and nothing selected it.

## Regions (work order = deepest first; tests follow the code of their region)

| ID | Region | Paths | Lines | Files | Status | Leads (verified by tools; confirm when the region starts) / progress |
|---|---|---|---|---|---|---|
| R01 | storage primitives (new, pure): `AtomicFile`, `Digest`, `TensorFile` | `storage/` | 186 | 4 | COMPLETED | notes under Current work |
| R01b | background threads (new, pure): `PeriodicWorker` | `background/` | 54 | 2 | COMPLETED | `data/prefetch.py` is a producer thread, not a timer: left. |
| R02 | graph core (pure) | `graph/` | 2557 | 18 | COMPLETED | `GraphElement`, `Record`, `Plain` (`docs/status.md`). |
| R03 | families api + registry (pure) | `families/api/, families/registry.py, families/__init__.py` | 669 | 10 | COMPLETED | Shared base: `families/general/conditioning.py`; `families/api` stays pure declarations. |
| R04 | families general: quantize | `families/general/quantize/` | 669 | 10 | COMPLETED | `FrozenWeight` seam (`docs/status.md`); card check is `TESTING.md` 137. |
| R05 | families general: adapters | `families/general/adapters/, families/general/fingerprint.py` | 528 | 8 | COMPLETED | `KeyScheme`, `ModelFamily`, `AdapterLayout` (`docs/status.md`). |
| R06 | families general: nets, and `diffusion/` | `families/general/` | 1395 | 20 | COMPLETED | `attention.py`, `norms.py`, `loading.py`, package `diffusion/` (`docs/status.md`). Left apart on purpose: the Upsample/Downsample/ResBlock of UNet and KL VAE (different padding, shortcuts and key names). |
| R07 | families models: sdxl + anima | `families/sdxl/, families/anima/` | 1374 | 20 | COMPLETED | notes under Current work |
| R08 | data | `data/` | 2829 | 26 | COMPLETED | notes under Current work |
| R09 | engine: runtime + devices | `engine/runtime/`, `hardware/` | 1219 | 19 | COMPLETED | notes under Current work |
| R10 | engine: optim | `engine/optim/` | 576 | 5 | COMPLETED | notes under Current work |
| R11 | engine: step | `engine/step/` | 2520 | 24 | COMPLETED | notes under Current work |
| R12 | engine: generate | `engine/generate/` | 845 | 15 | COMPLETED | |
| R13 | engine: root (session, conditioner, adapters, handles, savable) | `engine/` | 456 | 8 | COMPLETED | |
| R14 | research (hex, distill, cycle) | `research/` | 2997 | 31 | COMPLETED | `docs/status.md`. Left apart on purpose: `HexStore` (a catalogue of pictures) and `ShardStore` (numbered shards with a fingerprint). |
| R15 | nodes: train, model, optimizer, primitive | `nodes/train/, nodes/model/, nodes/optimizer/, nodes/primitive/, nodes/base.py, nodes/family_lookup.py, nodes/__init__.py` | 1410 | 22 | COMPLETED | `docs/developing.md` ("Writing a node"). Left apart on purpose: the `_write` of Save Adapter (adapter files) and of the resume saver (restart points). |
| R16 | nodes: dataset, conditioning, generate, research | `nodes/` | 2248 | 33 | COMPLETED | `docs/developing.md` ("Writing a node"). |
| R17 | starters + root modules | `starters/, run.py, console.py, run_tests.py` | 1103 | 8 | COMPLETED | `docs/developing.md` ("Writing a starter"). |
| R18 | labs: perf | `perf/` | 2477 | 25 | COMPLETED | `docs/developing.md` ("Writing lab code"). |
| R19 | labs: accept | `accept/` | 2715 | 27 | COMPLETED | See R18. |
| R20 | labs: lab | `lab/` | 1580 | 12 | COMPLETED | See R18. |
| R21 | backend: domain | `backend/domain/` | 1386 | 12 | COMPLETED | `docs/developing.md` ("In the server too"). |
| R22 | backend: application ports | `backend/application/ports/` | 1540 | 30 | COMPLETED | `NamedLibrary` for the two libraries; `AssetUploadWriter` is the upload session. |
| R23 | backend: application use cases | `backend/application/use_cases/` | 2176 | 38 | COMPLETED | `library_entries.py` (look up / list / delete), `jobs.py` (installs and imports), `GraphExecutionRepository.require`. |
| R24 | backend: application core (services, admission, execution, memory) | `backend/application/` | 2891 | 23 | COMPLETED | `ExecutionScratch`; one `ExecutionLifecycleWriter`; `node_result`. Admission, claim and release are different jobs and stayed. The memory DTO / schema clone is R28. |
| R25 | backend: infrastructure stores + persistence | `backend/infrastructure/stores/, backend/infrastructure/persistence/` | 1630 | 15 | COMPLETED | notes in `docs/status.md`. |
| R26 | backend: infrastructure graph run + worker | `backend/infrastructure/graph_protocol/, graph_run/, graph_worker/, graph/` | 2078 | 26 | COMPLETED | notes in `docs/status.md`. |
| R27 | backend: infrastructure rest (environment, events, monitor, clock) | `backend/infrastructure/` | 1352 | 20 | COMPLETED | notes in `docs/status.md`. |
| R28 | backend: presentation | `backend/presentation/` | 2538 | 33 | COMPLETED | notes in `docs/status.md`. |
| R29 | backend: wiring, bootstrap, cli, root | `backend/` | 1172 | 12 | COMPLETED | |
| R30 | frontend: lib + console | `frontend/js/lib/, frontend/js/console/` | 1997 | 23 | COMPLETED | |
| R31 | frontend: board | `frontend/js/board/` | 3644 | 27 | COMPLETED | |
| R32 | frontend: graph editor | `frontend/js/graph/` | 4682 | 32 | COMPLETED | |
| R33 | frontend: datasets | `frontend/js/datasets/` | 2004 | 22 | COMPLETED | |
| R34 | frontend: views, apps, root pages | `frontend/js/` | 2711 | 17 | IN PROGRESS | `monitor.js` vs `graph/monitor.js` possible overlap (review 2026-11-30, not verified). |

Tests: trainer-side `tests/` (about 9.7k lines), `backend/tests` and `frontend/tests` are not regions of their own; each region's tests are changed with it. After the last region,
sweep the tests for duplicated helpers and old names, put `tests/` under ruff (pyflakes rules), take the history comments out of `backend/` (AGENTS.md forbids them), look at `test_api_libraries` (failed once in a parallel run and passes alone), and rebuild the map to prove no parallel implementation is left.

## Progress notes

R34. Done: the stale standalone `/monitor/<id>` page removed (its one missing feature, a diverged value saying so, moved to the board). Left: comments that
still speak of that page; `apps/` and `views/` helpers; checks, docs, commit.
