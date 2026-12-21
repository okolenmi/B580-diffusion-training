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

**Region in work: none (R01 and R01b completed; next is R02).** Notes carried to later regions:

- `engine/generate/artifacts.py` still names pictures with `hashlib.md5` (changing it would rename stored previews), so it is not a `Digest` site; R12 decides.
- `accept/comfy_forward.py` writes with `safetensors` directly on purpose (it runs in ComfyUI's Python, nothing of this repository is importable there).
- `accept/lora_map.weight_norms`, `data/latent_cache.read`, `data/ids.weights_identity` and `backend/.../resource_inspection` read single tensors or headers without loading the file: a different job from `TensorFile.read`; left.
- Report writers (`perf/`, `lab/`, `accept/`: `json.dumps` into `write_text`) are outputs, not state; the lab regions R18-R20 decide whether one shared report writer replaces them.
- The package lists in `scripts/check_imports.py`, `scripts/check_quality.py` and `backend/tests/test_declared_dependencies.py` are three copies of one list; R17 makes one source.

## Regions (work order = deepest first; tests follow the code of their region)

| ID | Region | Paths | Lines | Files | Status | Leads (verified by tools; confirm when the region starts) / progress |
|---|---|---|---|---|---|---|
| R01 | storage primitives (new, pure): `AtomicFile`, `Digest`, `TensorFile` | `storage/` | 186 | 4 | COMPLETED | notes under Current work |
| R01b | background threads (new, pure): `PeriodicWorker` | `background/` | 54 | 2 | COMPLETED | `data/prefetch.py` is a producer thread, not a timer: left. |
| R02 | graph core (pure) | `graph/` | 2557 | 18 | PENDING | `as_dict` in document/modules/settings (and `backend.domain.memory_settings`): one serialisation trait? Check ports/inputs/commands/node declarations for parallel shapes. |
| R03 | families api + registry (pure) | `families/api/, families/registry.py, families/__init__.py` | 669 | 10 | PENDING | `Conditioning`, `ConditioningKit`, `Objective` are interfaces with two implementations each (R07); SDXL/Anima Conditioning share blend/index/map/nbytes/segments/stack/tensors/to (Jaccard 0.89). Decide the shared base here. |
| R04 | families general: quantize | `families/general/quantize/` | 669 | 10 | PENDING | int8 / nf4 / sixbit each own a Linear + Backend + Quantizer + ops; `Nf4Backend`, `SixbitBackend`, `XpuKernelsSixbitBackend` share dequant/quantize/linear/problem. Import cycle inside the package (sub-package level). |
| R05 | families general: adapters | `families/general/adapters/, families/general/fingerprint.py` | 528 | 8 | PENDING | `KeyScheme` / `NativeScheme` / `KohyaScheme` (load/export/can_write); import cycle inside `families.general.adapters`; layers vs `engine.adapter_*` (R13). |
| R06 | families general: nets, clip, vae, schedules | `families/general/` | 1395 | 20 | PENDING | No leads yet. Check clip/vae/ldm_unet/autoencoder/codec for repeated block/attention code. |
| R07 | families models: sdxl + anima | `families/sdxl/, families/anima/` | 1374 | 20 | PENDING | Mirror files: denoiser (`to`, `__init__`, `parameters`, `module`, `state_dict` identical after renaming), adapters (`inject_denoiser`, `plan_from_header` identical), conditioning (0.89), objective (`noisy`, `sample_t`, `t_range`, `to_x0`), adapter layout (`classify`, `groups`, `regions`), kits. One shared base per concept, family classes keep only what differs. |
| R08 | data | `data/` | 2829 | 26 | PENDING | Caching layers (latent_cache, conditioning_cache/store, cache_index) each with own file+digest handling; `summary` in captioning/concepts/scores; `data/prefetch` thread; `library.snapshot/remove`; tag/score sources. |
| R09 | engine: runtime + devices | `engine/runtime/, engine/xpu_env.py, engine/driver_memory.py, engine/devices.py` | 1219 | 19 | PENDING | `claim/release/restore/describe` shapes in memory/placement/encoders; `engine/runtime/sampler` thread; `choose` in density/placement. |
| R10 | engine: optim | `engine/optim/` | 576 | 5 | PENDING | AdamW/Adafactor/CAME/Muon: shared state and update structure? `handle.py` describe/step/hook. |
| R11 | engine: step | `engine/step/` | 2520 | 24 | PENDING | `anchor.report` == `perceptual.report`; cleaner/ema/resume/regional/warmup share a part lifecycle (restore, describe/summary, finish, release); `_digest` (R01); `save_probe` vs `accept/save_probe`. |
| R12 | engine: generate | `engine/generate/` | 845 | 15 | PENDING | sampling schemes (eps/flow), round_files, artifacts, preview, shelf/warm, decoding: look for parallel progress/IO code. |
| R13 | engine: root (session, conditioner, adapters, handles, savable) | `engine/` | 456 | 8 | PENDING | handles, savable (digest, write, read -> R01), adapter_build/plan/merge vs R05, conditioner, session. |
| R14 | research (hex, distill, cycle) | `research/` | 2997 | 31 | PENDING | `lattice.up` x2 identical; `gconv` vs `vae` `sample`/`forward`; `heximage`/`shards` file IO (R01); import cycle `research.hex.spec` <-> `vae`; gconv/frame are verified research records, not adopted. |
| R15 | nodes: train, model, optimizer, primitive | `nodes/train/, nodes/model/, nodes/optimizer/, nodes/primitive/, nodes/base.py, nodes/family_lookup.py, nodes/__init__.py` | 1410 | 22 | PENDING | Node base classes (`EngineNode`, `OptimizerNode`, `_StageNode`, `_Constant`); `_write` in adapter_io and resume; optimizer node variants. |
| R16 | nodes: dataset, conditioning, generate, research | `nodes/` | 2248 | 33 | PENDING | `_status` identical in `hex_vae` and `hex_trainer`; dataset/generate nodes share handle patterns; check `base` use. |
| R17 | starters + root modules | `starters/, run.py, console.py, run_tests.py` | 1103 | 8 | PENDING | `starters/lora.py`: `sdxl_lora`, `sdxl_best`, `sdxl_fixed`, `anima_lora` have identical 7-line bodies; `run.py` parser; `console.NodeTrace` vs backend `_NodeDoneObserver` vs `graph.runtime.RunObserver` (same 3 methods). |
| R18 | labs: perf | `perf/` | 2477 | 25 | PENDING | Three labs (perf, accept, lab) have parallel report / verdict / runner / `__main__` code: `markdown()` in 13 files, median/percentile helpers in 6 files, JSON writes (5 in lab/runner). Treat R18-R20 together as one design: a shared lab kernel. |
| R19 | labs: accept | `accept/` | 2715 | 27 | PENDING | See R18. |
| R20 | labs: lab | `lab/` | 1580 | 12 | PENDING | See R18. |
| R21 | backend: domain | `backend/domain/` | 1386 | 12 | PENDING | `as_dict`/`from_dict` in memory_settings; entities; value objects; `board`, `app` documents. |
| R22 | backend: application ports | `backend/application/ports/` | 1540 | 30 | PENDING | `normalize_app_name` == `normalize_graph_name`; `AssetUploadWriter` (port) vs `UploadSession`; `MonitorBus` port. |
| R23 | backend: application use cases | `backend/application/use_cases/` | 2176 | 38 | PENDING | `UploadSession`; `install_packages` thread + snapshot; use-case boilerplate. |
| R24 | backend: application core (services, admission, execution, memory) | `backend/application/` | 2891 | 23 | PENDING | `execution_admission` / `host_ram_admission` / `execution_watcher` `claim/check/release`; observers; `dto` vs presentation schemas (13-line clone with `presentation/schemas/memory.py`). |
| R25 | backend: infrastructure stores + persistence | `backend/infrastructure/stores/, backend/infrastructure/persistence/` | 1630 | 15 | PENDING | CRUD parallels: `app_library`, `graph_library`, `graph_execution_repository` (get/save/add/update/remove), `settings_store`, `file_journal`, `image_libraries`, `file_asset_store._PartialUpload`, `file_artifact_store`; atomic writes (R01). |
| R26 | backend: infrastructure graph run + worker | `backend/infrastructure/graph_run/, backend/infrastructure/graph_worker/, backend/infrastructure/graph/` | 2078 | 26 | PENDING | `CommandInbox` and `MemoryTelemetry` both start/stop a loop thread; `standby_channel` / `execution_metrics` atomic writes (R01); import cycle `graph_run` <-> `graph_worker`; `_NodeDoneObserver` (see R17). |
| R27 | backend: infrastructure rest (environment, events, monitor, clock) | `backend/infrastructure/` | 1352 | 20 | PENDING | `console_reveal.WindowApi` / `Win32Window`; `cached_probe` / `torch_probe` `report`; `monitor_bus`; `hub_tokenizer_files` atomic write (R01). |
| R28 | backend: presentation | `backend/presentation/` | 2538 | 33 | PENDING | Schemas that repeat application DTO fields (see R24); route modules. |
| R29 | backend: wiring, bootstrap, cli, root | `backend/` | 1172 | 12 | PENDING | Composition root (`graph_kit`, `infrastructure`, `services`); `bootstrap`, `cli`, `config`. |
| R30 | frontend: lib + console | `frontend/js/lib/, frontend/js/console/` | 1997 | 23 | PENDING | JS: no analysis yet. Plan: `npx jscpd` for clones, `npx madge` for the import graph. |
| R31 | frontend: board | `frontend/js/board/` | 3644 | 27 | PENDING | JS: see R30; board card kinds are the likely 'many similar objects'. |
| R32 | frontend: graph editor | `frontend/js/graph/` | 4682 | 32 | PENDING | JS: see R30. |
| R33 | frontend: datasets | `frontend/js/datasets/` | 2004 | 22 | PENDING | JS: see R30. |
| R34 | frontend: views, apps, root pages | `frontend/js/` | 2711 | 17 | PENDING | JS: see R30; `monitor.js` vs `graph/monitor.js` possible overlap (review 2026-11-30, not verified). |

Tests: trainer-side `tests/` (about 9.7k lines), `backend/tests` and `frontend/tests` are not regions of their own; each region's tests are changed with it. After the last region,
sweep the tests for duplicated helpers and old names, and rebuild the map to prove no parallel implementation is left.

## Progress notes

(none yet)
