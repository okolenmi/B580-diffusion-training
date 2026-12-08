# Status

The single place that says what exists. Last checked against the code on 2026-12-08.
Hardware results are not guessed here: `TESTING.md` (root) lists what still has to run on the B580, and every lever in `manual/` carries
`verified` or `untested`.

## Built

| Area | State |
|---|---|
| Graph core: nodes, ports, groups, events, settings, addons, validation, runner, catalog; shared bases and `EngineNode` (`developing.md`, Writing a node) | built, CPU-tested (`tests/check_graph_core.py`, `check_addons.py`); every node and addon is converted |
| Families: SDXL and Anima (detection from headers, parts, conditioning, latents, objective, adapters) | built, CPU-tested; Anima is written from ComfyUI's layout and checked against real file headers, its hardware items are in `TESTING.md` |
| Data: image libraries, per-VAE latent cache, prompts (tag shuffle and swap, caption pool, dropout, auto-caption), buckets, batcher with epoch barrier, conditioning cache and store | built, CPU-tested |
| Training engine: step phases, optimizers (AdamW, Adafactor, CAME; int8 state), loss weighting, time balance, regional passes, EMA, resume, graph capture, activation checkpointing, profiler, memory budget and residency | built, CPU-tested; speed and memory behaviour checked on the card for the levers `manual/` marks `verified` |
| Frozen base weights in int8 and NF4 | built; int8 measured on the card, NF4 CPU-tested (`internals/kernels.md`) |
| Auto Tag node: Kagami-24k / WD-style ONNX taggers into the `tags` channel; the caption engine runs models in batches | built; on the card the graph is converted with onnx2torch and checked against onnxruntime on a probe batch, any failure falls back to the CPU with the reason in the summary (`runtime` option). Tested on a stand-in model on the CPU (`tests/check_taggers.py`); the real Kagami graph on the card and its speed are `TESTING.md` 116 |
| Auto Describe node: JoyCaption (Llava) into the `desc` channel; `LlavaLoader` moves the model to the card and stores the language layers as 6-bit weights on the way (`xpu_kernels` backend when the kernels package has `triton.sixbit`, else the torch chain) | built, CPU-tested on a tiny random Llava (6-bit against dense logits, batched left-padded generation equal to one by one; `tests/check_vlm.py`); the real model, host RAM at load, speed and caption quality are `TESTING.md` 117 |
| Datasets page: the **Caption images…** dialog and the starter `caption-dataset` (Dataset Library, Auto Tag, Auto Describe; a step is left out when its model folder is empty). The page asks the server for the graph, runs it like any run (memory admission, Stop, the console) and follows it with a pill in the header; form and the last run are remembered in the browser | built; the dialog's start, follow and failure path is browser-checked on the fake card (`tests/browser/check_captions.py`), the starter's graph runs end to end on the stand-in tagger (`tests/check_taggers.py`); a run with the real models is `TESTING.md` 118 |
| Frozen weights in 6-bit for inference (`SixbitLinear`, `quantize_frozen`; the format, the torch reference and a golden vector) | built and CPU-tested (`tests/check_sixbit.py`); the Triton dequantizer is verified on the card (`python -m tests.check_card sixbit`, 8/8 checks; 14336x4096 bf16 0.431 ms against 9.133 ms for the torch chain) and the fused linear is 1.29-4.55x faster than the dequantize path at 1-4 activation rows (`internals/kernels.md`, "6-bit as built"); nothing uses it yet |
| Generation (SDXL and Anima text to image): Encode Prompt, Sampler, Decode Image, Save Image, Preview Image, Live preview, Adapter Stack, the `sdxl-image` and `anima-image` starters (`internals/generation.md`) | built, CPU-tested on tiny stand-ins (`check_generate`); not run on the card (`TESTING.md` 97, Anima 105, live preview 107.2); the flow sampler's agreement with ComfyUI's Anima output is not checked |
| Standby worker: keeps the denoiser on the card for `runtime.keep_warm_min` minutes (5 by default, 0 = off) after a good run (`internals/standby-worker.md`) | built, CPU-tested (`test_standby.py`, `check_memory` shelf); not run on the card (`TESTING.md` 108) |
| Nodes: Load Model (a dtype for the file and one per part it holds), Inject/Load/Save/Merge Adapter, Adapter EMA, Conditioner, Blend Conditioning, optimizers, schedules, Resume Point and Resume Saver, triggers, constants | built |
| Addons on the trainer and noiser: anchor, cleaner, warmup restart, self-perceptual loss, aligned start, trend weighting, gradient policy, region ladder, batch ramp, noise windows | built, CPU-tested |
| Auto VRAM budget: a remembered peak is filed only by a finished run that was not squeezed by the card's free memory, and a run that fails on a remembered peak drops it (`internals/memory.md`, "The auto budget and remembered peaks") | built; backend-tested (`test_memory_wiring`: filing at the end, squeezed, failed, stopped, forgotten); not run on the card with ComfyUI (`TESTING.md` 115) |
| Stopping a run | the child polls the stop between steps, between denoising predictions and around a training-samples round (the VAE load and each decode); the supervisor kills it only after 15 s of silence from the child (it keeps talking while it puts the card back), or after 2 minutes at most | built; CPU-tested with a fake child (`backend/tests/test_child_stopper.py`) and a mocked sampler (`tests/check_samples.py`); whether the real preview round now stops within the grace on the card is not checked |
| Watch mode groups: displays declare a group and may be off by default; the node monitor has a tab per group; `looks.js` gives each kind its minimum room (charts 340 px); new monitor views are laid out by a planner under group headings, with a "Standard layout" reset; chart controls fit one row; Watch has Monitor / Views / Runs tabs and no canvas gear (`internals/frontend.md`, "Watch mode") | built; unit-tested (`board_looks`, `check_graph_core`) and browser-checked on a tiny trainer graph (`check_editor` `watch_monitor`); how it looks with a real run is not checked (`TESTING.md` 114) |
| Noise range per image (`internals/noise-ranges.md`): a range slider on images in the dataset page, the Noise Windows addon on the Noiser (hard or soft edge), noise coverage with thin-part warnings in the Library tab (now more compact), starter option `range_soft` | built, CPU-tested (`check_ranges`, `test_api_libraries`) and browser-checked on a tiny dataset; the effect on training is not measured (`TESTING.md` 113) |
| Backend: graphs in a child process, memory admission, parallel runs, run history, the server journal, image libraries, settings, installer (`internals/backend.md`) | built; the backend suite needs Python 3.14 |
| Frontend: `/graph` editor, `/apps`, `/datasets`, start page, settings, setup, help, `/monitor` (`internals/frontend.md`) | built; browser-checked against the real backend (`python -m tests.browser`: `check_pages`, `check_editor`, `check_apps`, `check_monitor`, which feeds the page a fake stream) |
| Labs: `perf` (profile, matrix, micro-benchmarks, hardware bundle), `accept` (automatic verdicts for hardware runs), `lab` (train variants, render, measure) | built, CPU-tested |
| Apps (`/apps`, `contracts/apps.md`): a versioned page of cards over a graph the app owns, with a card editor, action, status, history and queue cards (`internals/apps-page.md`) | built, CPU-tested (`test_apps.py`), browser-checked on tiny CPU stand-ins (`check_apps`, `check_board`, `check_runs`, `check_generation`); a real SDXL training through the page is `TESTING.md` Critical C.2 |
| Training Samples (`internals/generation.md`, "Pictures while training"): the same prompts and seeds drawn with the live adapter at the start and every N steps, as PNGs, a `sheet.png` and a `compare` grid on the node and in the monitor; starter options `samples_*` | built, CPU-tested (`check_samples`, `check_memory`, frontend `board_compare`); not run on the card (`TESTING.md` 109) |
| Model stages (`internals/model-stages.md`): the Trainer hands out `denoiser` (the stage after training as a part with the trained adapter as a change), `adapter` and `adapters`; `Sampling Settings` gives the drawing settings to Training Samples | built, CPU-tested (`check_pipeline`, `check_samples`); the stage is not yet tried in a Sampler on the card (`TESTING.md` 110) |
| Descriptions and a live session (`internals/model-stages.md`): Inject Adapter, the optimizers and Adapter EMA give values (`AdapterPlan`, `OptimizerSpec`, `EmaSpec`); the Trainer builds its own model from them and gives `session`, which Save Adapter, Training Samples and Resume Saver watch; Load Adapter changes where a plan starts; one plan feeds any number of Trainers | built, CPU-tested (`check_pipeline`: same adapters as before for a straight run and for a resumed one, two sessions from one plan are independent); not run on the card (`TESTING.md` 111) |
| Stage history (`ModelPart.history()`: the file and every change on it, written into saved adapters, trainer info and image metadata); Sampler takes Sampling Settings only; editor sockets: square = live resource, dashed = available after the run | built; history and settings CPU-tested, sockets not looked at in a browser (owner) |
| Parent links between stages and a run record as a commit graph; Sampler loading any stage by id | not built |
| Command line: `python -m run sdxl-lora` and `anima-lora` | built |
| Starter `sdxl-lora-best` (SDXL, "best so far"): the plain starter with the tested regions, ladder, warmup, aligned start and LoRA+ 4 as the defaults of its own form (`BestSoFarOptions`) | built, CPU-tested (`check_accept`, `test_node_catalog`); a training through the page with it is not run |

## Declared but not working

- Graph setting `memory.ram_max_mb` (a stated host-RAM ceiling) is checked at admission and enforced by the child; built and CPU-tested, enforced and
  refused on a real child process in `tests/browser/check_runs` (a tiny model; the count is `RssAnon + RssShmem`); a real SDXL run is `TESTING.md` Critical C.4. `auto` is not checked. See `internals/memory.md`, "Host memory".

## Not built

- Event-trigger buttons in views (they need a control channel).
- Block swap (denoiser blocks held on the host; Anima may need it, SDXL does not): no setting, no family block layout, no engine code (`internals/memory.md`, "Open").
- Keeping the text encoders and the VAE between runs: only the denoiser stays (`internals/standby-worker.md`, "Not kept").
- mypy covers only `backend`; ruff covers the rest of the code (`scripts/check_quality.py`).
- Weights shared between processes: measured not possible with plain torch (`internals/parallel-runs.md`); every run holds its own copy.
- Custom kernels for the frozen-weight path beyond what `xpu-kernels` provides (`internals/kernels.md`, `internals/capturable-attention.md`).

## Waiting on hardware

First acceptance run on the card: `internals/acceptance-lab.md`, "First run on the card" (memory, nf4, features pass; determinism diagnostics, the quantization probe and the padding comparison are waiting for a retest).

`tests/check_card.py` (the engine, a profiled window, graph replay and the numeric checks on an XPU, tiny models): all four parts passed once on the card (2026-12-02); ComfyUI then rendered only black images until a reboot, a link to the parts that is neither shown nor ruled out (`TESTING.md`, top), so `graph` and `numerics` run only when named. `TESTING.md`: the Critical list (the unattended lab, the quantization probe, real weights through the apps page), then the optional items; research runs are in `experiments-to-run.md`. The suites that cannot pass without Python 3.14 or an XPU are `test_environment_port`, `test_event_contract` and two checks of `test_memory_wiring`; everything else should be green (`python run_tests.py`).

## Keeping this page true

Change it in the same commit that builds, removes or verifies something. Do not copy this table into other pages; link here.
