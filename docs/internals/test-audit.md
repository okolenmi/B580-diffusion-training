# Test audit (a ledger for several sessions)

Goal: every test earns its place. A test stays when its failure can be about something other than its own feature, or when it protects a contract that is easy to break unknowingly; it is removed when it checks one fix once, repeats another test, or can only fail for the reason its author already knew. Tests of single features that stay are kept in the `scoped` tier (`tests/tiers.py`).

How a file is audited (one file per step, guard tier first, then acceptance, then scoped): read the file and the source it touches; for each check decide keep, merge or remove, with a reason; fix what the source reading shows is wrong or suspicious in the test; put suspicious findings in the **source** in [`../issues-found.md`](../issues-found.md) (do not fix big ones on the spot); run only that file, and the guard tier if the change reaches shared helpers; mark the row and commit.

Status: `todo`, `done` (reviewed, with what changed). A step costs about one file of reading; do one to three per session.

Scoped tier, 2026-12-15: the trainer and backend scoped files were run once each, with timings (backend 0.3-8 s a file; trainer 100 s in all, `check_hex` apart). Everything passed except
`test_environment_port` (2 checks; needs an XPU, so not a finding). The two real source bugs of this audit (cubic `Schedule.steps`, the `execve` cmdline race) came from running acceptance tests
and chasing a slow or flaky result, not from reading files, so the remaining `todo` scoped rows are not read line by line now: the tier is an archive (see `tests/tiers.py`) and a file is read when its feature is next touched.
Stress results (2026-12-15): the backend acceptance files run six at a time, four rounds, and the apps/api guard files nine at a time, three rounds, pass; the guard tier of trainer and backend run three times in a row without a difference. The warm-worker pool starts no process (it hands runs to waiting workers), so the spawn-identity fix does not concern it. What is still worth doing here is running the acceptance tier for slowness and flakiness (repeat runs), and `check_card` on a machine with the card.

| tier | suite | file | lines | status | result |
|---|---|---|---|---|---|
| guard | trainer | `check_memory` | 946 | done | kept (scripted fake device, exact numbers; protects the memory levers, 10 s). Removed: MemorySampler timing test, vacuous kit pass-through check, default-margin constant check |
| guard | trainer | `check_data` | 726 | done | kept (data pipeline contract, 4 s). Removed: constant-node check, 'transformers registered' check, a duplicated line. Single-node checks (seed derivation, Noiser advice) stay: they guard node wiring. Shared fixtures (`make_images`, `FakeFamily`, `build`) are imported by browser fixtures and check_hex |
| guard | trainer | `check_graph_core` | 463 | done | Read whole. Contract checks of declarations, document, validation, runner, events, settings, resolve, actions: all kept. Removed one trivial check (a duration >= 0) and a pointless alias. No source issues. |
| guard | trainer | `check_addons` | 158 | done | Read whole. Kept all: declarations, file round trip, validation rules, building, event scopes and the outside API are the addon contract, run in 0.3 s on toy nodes. No source issues. |
| guard | trainer | `check_savable` | 93 | done | Read whole. Kept: round trip and refusals are what makes the saver safe to point at any folder; Load typing by kind is the editor's contract. No source issues. |
| guard | trainer | `check_node_surface` | 51 | done | Read whole. Kept as is: one rule over every real node, so it notices a new node that breaks the field layout. The best kind of guard. |
| guard | backend | `test_apps` | 594 | done | kept (apps API + board/app document validators + real runs, 4 s). Removed: vacuous no-bus check, retired-templates 404, six single-rule validator caps (the aggregate 'bad doc' check covers them) |
| guard | backend | `test_api_graphs` | 349 | done | kept (endpoint matrix, run/stop/library/history wipe incl. scratch files). Removed: duration-is-number, two of three SQLite-range ids; history comments rewritten |
| guard | backend | `test_event_contract` | 343 | done | kept (schema vs serializer vs frontend field reads; the best cross-boundary guard). Only history wording removed |
| guard | backend | `test_settings` | 343 | done | moved guard -> scoped (settings subsystem only). Its one suite-wide check, the hermetic ComfyUI fixture, now lives in new guard file `test_hermetic` |
| guard | backend | `test_declared_dependencies` | 321 | done | kept (AST import pass vs manifest, trainer never imports backend). Removed two single-fact tier checks (regex, tqdm: any missing import is already caught by the general check); incident-story docstring condensed |
| guard | backend | `test_pages` | 289 | done | kept and improved: the hand-written asset list was stale (missed /apps, /setup, pages.css, …); assets are now read from the HTML pages and relative JS imports are followed to files that exist |
| guard | frontend | `board_model` | 254 | done | kept; removed a tautological assert in newBlockId |
| guard | backend | `test_error_contract` | 218 | done | kept (code/status table parsed from docs/contracts/errors.md vs classes vs real handler). Removed two trivial class-default checks |
| guard | backend | `test_api` | 208 | done | kept (health, Host/Origin guard, SSE end-to-end). Removed a `check(True)` |
| guard | frontend | `graph_doc` | 180 | done | kept; hex-specific class names in generic wire-type checks renamed |
| guard | frontend | `graph_shapes` | 175 | done | kept (pure unit tests of a module other guard tests build on; 6 s for the whole frontend tier) |
| guard | frontend | `events` | 162 | done | kept; stale event names updated |
| guard | frontend | `board_runs` | 111 | done | kept; header rewritten (no phase history) |
| guard | backend | `test_graph_runtime` | 99 | done | kept (what the runtime adapter adds: port types, server settings win, stop, release) |
| guard | backend | `test_api_libraries` | 95 | done | kept (Datasets API over real files; compact, 0.5 s) |
| guard | frontend | `graph_runs` | 94 | done | kept (pure unit tests of a module other guard tests build on; 6 s for the whole frontend tier) |
| guard | backend | `test_node_catalog` | 90 | done | kept; removed the starter-form constant checks (defaults 3/50/4/4.0, schedule list), which only the starters' own tests need |
| guard | frontend | `graph_instance` | 86 | done | kept (pure unit tests of a module other guard tests build on; 6 s for the whole frontend tier) |
| guard | frontend | `graph_node_run` | 78 | done | kept (pure unit tests of a module other guard tests build on; 6 s for the whole frontend tier) |
| guard | frontend | `graph_app_session` | 77 | done | kept (pure unit tests of a module other guard tests build on; 6 s for the whole frontend tier) |
| scoped | frontend | `pages` | 55 | done | moved guard -> scoped: three unrelated utility modules (home model, settings form, help search), nothing else builds on them |
| guard | frontend | `graph_issues` | 54 | done | kept (pure unit tests of a module other guard tests build on; 6 s for the whole frontend tier) |
| guard | frontend | `board_actions` | 51 | done | kept (pure unit tests of a module other guard tests build on; 6 s for the whole frontend tier) |
| guard | backend | `test_server_imports` | 45 | done | kept (server starts without torch/numpy/PIL/safetensors; only this probe can see it in a GPU sandbox) |
| acceptance | trainer | `check_engine` | 784 | done | split: the trainer-run contract (steps, accumulation, stop, fused/OOM retry, warmup restart in a run, checkpointing, balance, probe, graphs) stays acceptance; model-free units (schedules, optimizer state, Muon, EMA, alignment, state files; 57 checks) moved to new scoped `check_optim`. Both pass (57 + 57 = the original 114) |
| acceptance | trainer | `check_generate` | 348 | done | split: text-to-image graph runs, adapter list, refusals, Anima starter, flow scheme stay acceptance; the Live preview addon checks (30) moved to new scoped `check_preview` |
| acceptance | trainer | `check_samples` | 294 | done | split: the training-graph runs (files and frames, training unchanged, failed round, stop) stay acceptance; the model-free parts (grid, sheet, decoder, visit order; 25) moved to new scoped `check_sheets`. 25 + 11 = the original 36 |
| acceptance | trainer | `check_pipeline` | 282 | done | kept (whole graph run: files, stop, Save now, epochs, EMA, staged resume, Muon, stage handoff, sessions). Removed the plain-resume and aligned-init runs, which `check_resume` covers; 117 s -> 40 s |
| acceptance | trainer | `check_card` | 212 | todo | |
| acceptance | trainer | `check_resume` | 94 | done | kept (cut and continued run equals the uninterrupted one, five recipes). Recipes now run in parallel on separate dataset copies: 194 s -> 138 s on 2 cores |
| acceptance | trainer | `check_anima_pipeline` | 53 | done | kept (Anima starter end to end with the real objective, conditioning kit and file scheme) |
| acceptance | backend | `test_memory_wiring` | 1500 | in progress | shared fixtures moved to `backend/tests/memory_support.py`; the `vram_min` floor cluster (6 tests, 31 checks) split out to scoped `test_memory_floor`; ticket ids removed; the rest (admission/release, peaks, argv, physical check, allocator backstop, telemetry, auto budget) still to be read |
| acceptance | backend | `test_graph_execution` | 1428 | verified | read the entity, repository, supervisor, library, history, retry and sweep sections: all check behaviour; ticket ids and history removed from comments, one weak `find_active` check made exact (newest row). Long single script; a split by layer is possible, not needed |
| acceptance | backend | `test_graph_adoption` | 800 | verified | read: replay, argv discovery, not-adoptable cases, late-finishing child, reused ids, failed poll, unstoppable watcher, lost batch. Two Settings tests moved to scoped `test_config_defaults`, a trivial `ReconcileResult` default check dropped (54 checks became 43 + 8; the dropped ones were three trivial defaults), incident stories condensed |
| acceptance | backend | `test_graph_task_gateway` | 692 | verified | 405 s → 11 s: its stop/kill tests ran a 4000-node graph and `Schedule.steps` was cubic (fixed in source, scale check in `check_graph_core`). Two stop-test checks failed in about one run in six: during `execve` a live process reads an empty cmdline, which `cmdline_mentions` took for a zombie, so `is_alive` said False (reproduced: 37 of 300 spawns; fixed in `process_identity`, 0 failures in 14 runs after). History comments in the stop tests removed |
| acceptance | backend | `test_graph_event_stream` | 270 | verified | read in full: round trips, torn tail, bad records, NaN, shrinking file, reset, shared directory; mutation-story comment condensed, one vacuous `check(True)` dropped (40 checks) |
| acceptance | backend | `test_api_monitor` | 175 | verified | the two SSE tests each carried a copy of the ASGI scaffolding: one `support.sse_request` now, which `test_api` and `test_event_replay` use too; history comments and a vacuous check removed; `main()` guarded (19 checks) |
| acceptance | backend | `test_parallel_runs` | 100 | verified | read in full: modes, planned order, names, cancel, pump; no comments, no history; 22 checks, 2.9 s; its 10 s waits were too tight when six suites share two cores (failed 1 in 3 under load), now 45 s: they only matter when slow |
| scoped | trainer | `check_adapters` | 646 | todo | |
| scoped | trainer | `check_accept` | 566 | todo | |
| scoped | trainer | `check_regions` | 531 | todo | |
| scoped | trainer | `check_perf` | 525 | todo | |
| scoped | trainer | `check_hex` | 486 | todo | |
| scoped | trainer | `check_preview` | 235 | done | new: the Live preview checks of the old `check_generate` |
| scoped | trainer | `check_sheets` | 221 | done | new: the model-free parts of the old `check_samples` |
| scoped | trainer | `check_optim` | 328 | done | new: the model-free parts of the old `check_engine` (see its row); 57 checks, 2 s |
| scoped | trainer | `check_lab` | 481 | todo | |
| scoped | trainer | `check_taggers` | 325 | todo | |
| scoped | trainer | `check_sdxl` | 314 | todo | |
| scoped | trainer | `check_detection` | 285 | todo | |
| scoped | trainer | `check_scores` | 256 | todo | |
| scoped | trainer | `check_anima` | 254 | todo | |
| scoped | trainer | `check_families_torch` | 169 | todo | |
| scoped | trainer | `check_vlm` | 160 | todo | |
| scoped | trainer | `check_ranges` | 153 | todo | |
| scoped | trainer | `check_sixbit` | 153 | todo | |
| scoped | backend | `test_memory_settings` | 609 | todo | |
| scoped | backend | `test_event_replay` | 539 | todo | |
| scoped | backend | `test_config_defaults` | 60 | verified | moved out of `test_graph_adoption`: default execution mode is the child, memory constants from the environment |
| scoped | backend | `test_memory_floor` | 259 | verified | split out of `test_memory_wiring`; checks refusal, breakdown, admit, stated demand, remembered demand, unknown-total precedence |
| scoped | backend | `test_memory_ledger` | 528 | todo | |
| scoped | backend | `test_memory_peak_store` | 291 | done | kept the contract (peaks only rise, keys separate, concurrent processes, damaged and empty files, connections closed). Removed with their subjects the `known` / `reservation_mb` checks, and the samples-counter check of a column nothing reads |
| scoped | backend | `test_installer` | 469 | todo | |
| scoped | backend | `test_assets` | 444 | todo | |
| scoped | backend | `test_value_objects` | 434 | todo | |
| scoped | backend | `test_property_boundaries` | 366 | todo | |
| scoped | backend | `test_json_safe` | 172 | todo | the client-buffer checks moved to `test_subscriber_buffer` |
| scoped | backend | `test_subscriber_buffer` | 81 | verified | the backlog both live streams use: order, what a full one loses, waiting and time limits, the event ranks |
| scoped | backend | `test_bootstrap` | 295 | todo | |
| scoped | backend | `test_standby` | 289 | todo | |
| scoped | backend | `test_process_identity` | 270 | verified | the pre-exec / zombie / foreign-process answers, plus `await_identity`. Stress runs (six acceptance files at once, repeated) found a second window of the same family: for a moment after `Popen` returns, discovery by argv misses a live child (25-33 % of immediate lookups under load, 0 idle). `spawn` now waits until the child is recognisable (0 of 1800 misses after) |
| scoped | backend | `test_environment_port` | 92 | done | the child's answer and failures, the real probe (two checks need an XPU), a backend with no device, the cache in front of it |
| scoped | backend | `test_host_ram` | 211 | todo | |
| scoped | frontend | `board_sections` | 200 | todo | |
| scoped | frontend | `board_series` | 197 | todo | |
| scoped | frontend | `board_layout` | 186 | todo | |
| scoped | frontend | `memory_panel` | 179 | todo | |
| scoped | backend | `test_graph_memory_preview` | 175 | todo | |
| scoped | backend | `test_graph_peak_source` | 161 | todo | |
| scoped | backend | `test_workspace_paths` | 151 | todo | |
| scoped | backend | `test_memory_fingerprint` | 138 | todo | |
| scoped | frontend | `journal` | 137 | todo | |
| scoped | frontend | `board_live` | 129 | todo | |
| scoped | backend | `test_event_bus` | 128 | todo | |
| scoped | frontend | `board_view` | 111 | todo | |
| scoped | frontend | `dom` | 100 | todo | |
| scoped | backend | `test_journal` | 94 | todo | |
| scoped | frontend | `datasets_packing` | 92 | todo | |
| scoped | frontend | `datasets_selection` | 87 | todo | |
| scoped | backend | `test_run_device` | 77 | done | readings, cap and unknown cases, over the engine's real `Accelerator` |
| scoped | frontend | `board_looks` | 80 | todo | |
| scoped | backend | `test_system_cards` | 78 | todo | |
| scoped | backend | `test_execution_metrics` | 69 | todo | |
| scoped | frontend | `board_grid` | 68 | todo | |
| scoped | frontend | `datasets_paging` | 63 | todo | |
| scoped | backend | `test_child_stopper` | 62 | todo | |
| scoped | frontend | `format` | 60 | todo | |
| scoped | frontend | `loss_chart` | 60 | todo | |
| scoped | frontend | `graph_node_tabs` | 49 | todo | |
| scoped | frontend | `task_progress` | 48 | todo | |
| scoped | frontend | `picture_swap` | 47 | todo | |
| scoped | frontend | `datasets_layout` | 45 | todo | |
| scoped | frontend | `graph_palette` | 44 | todo | |
| scoped | frontend | `chart_format` | 41 | todo | |
| scoped | frontend | `thumb_queue` | 41 | todo | |
| scoped | frontend | `board_compare` | 37 | todo | |
| scoped | frontend | `help_nav` | 35 | todo | |
| scoped | frontend | `adapter_rows` | 31 | todo | |
| scoped | frontend | `datasets_caption_edit` | 29 | todo | |
| scoped | frontend | `fit_grid` | 27 | todo | |
| scoped | frontend | `monitor_format` | 27 | todo | |
| scoped | frontend | `search` | 27 | todo | |
| scoped | frontend | `graph_layout` | 26 | todo | |
| scoped | frontend | `datasets_format` | 18 | todo | |
