# Architecture

How the code is laid out and how a run flows. Formats are in `contracts/`, rules for writing code in `developing.md`, the harder
mechanisms in `internals/`.

## Packages (repository root)

| Package | Holds | Imports |
|---|---|---|
| `background/` | `PeriodicWorker`: the one timer thread (daemon, a failing tick is logged and the next still runs, a bounded join on stop, an optional stop-request hook); the memory sampler, the child's memory telemetry, the command inbox and the planned-runs pump use it | stdlib only (every layer, the backend too, may use it) |
| `diffusion/` | noise schedules, the two training objectives (`DDPMObjective`: eps or v; `FlowObjective`: velocity) and the timestep draws; training and sampling use the same formulas | torch |
| `storage/` | how files are written and fingerprinted: `AtomicFile` (whole or absent, optional fsync), `Digest` (sha256 of bytes, text, JSON, files), `storage.tensors.TensorFile` (safetensors: atomic write, prefix-sliced read, metadata), `storage.record` (`Record`: a dataclass's plain form is its fields; `Plain`: bounded JSON-safe view), `storage.sqlite.SqliteFile` (one SQLite file with its own schema and transactions), `storage.paths` (a relative path from outside kept inside its folder), `storage.env_file` (the project's `.env`) | `storage` stdlib only (every layer, the backend too, may use it); `storage.tensors` needs torch |
| `graph/` | the node contract (`GraphElement`, the base of `Node` and `Addon`; `Port`, `Group`), the graph document, validator, runner, events, settings, addons, catalog | stdlib only; the server imports it, so no torch |
| `families/api`, `families/registry` | model-file headers, detection, adapter key names, scopes (`ModelLibrary`), the `Family` interfaces; the registry is the only module that names families | stdlib only |
| `families/general` | shared parts: conditioning bases (`conditioning.py`: tensor groups, blending, the encoder and its cached-text kit), CLIP, VAE, UNet, the family base (`family.py`: what needs no knowledge of a network), adapter layers and file naming, attention, strict weight loading, quantization (int8, NF4) | torch |
| `families/sdxl`, `families/anima` | everything true of one model: fingerprint, parts, conditioning, latents, objective, adapters | api + general |
| `data/` | image library, latent cache (per VAE), prompt table, buckets, batcher with the epoch barrier, noise, conditioning cache | graph, families api/registry |
| `engine/` | the training step (`engine/step`: phases, loss, regions, EMA, graph capture) and runtime services (`engine/runtime`: residency, budget, planner, allocator cap, profiler); optimizers (`engine/optim`) | below |
| `nodes/` | thin node classes by domain: `model`, `conditioning`, `dataset`, `optimizer`, `train`, `primitive` | graph, engine, data, families api/registry |
| `perf/`, `accept/`, `lab/` | the performance lab, the acceptance lab, the experiment lab (each has `python -m <name>`) | see `scripts/check_imports.py --list` |
| `backend/` | the web server: `domain`, `application` (use cases, ports), `infrastructure` (adapters, the graph child process), `presentation` (FastAPI routes) | its own layers; starts without torch (the catalog loads it, see below) |
| `frontend/` | plain JS pages: `/graph` (editor and monitor), `/datasets`, `/apps`, settings, setup | talks to `/api/v1` only |
| root modules | `run.py` (command line), `console.py`, `starters/` (the graphs the line and the editor start from: `lora`, `image`) | |

`scripts/check_imports.py` enforces the layering (`--list` prints the table).

## A run

1. A **graph document** (`contracts/graph-json.md`) lists nodes, data wires, event wires, addons, settings and views. Starters build one
   (`starters.sdxl_lora`, `starters.anima_lora`); the editor, `python -m run` and the server all use the same document.
2. `graph.validate` checks it; `graph.runtime` / `graph.run` build the nodes in dependency order. The server does this in a **child process**
   (`backend/infrastructure/graph_worker/`) so a crash or an out-of-memory cannot take the server down; progress comes back as
   an event file and per-node frames (`contracts/runs.md`).
3. Memory **admission** (`backend/infrastructure/admission/graph_memory.py`, `internals/memory.md`) decides whether the run fits next to the other runs;
   inside the run, `engine/runtime` keeps residents and levers within the budget.
4. The trainer node (`nodes/train/trainer.py`) hands the built model, batches, optimizer and addons to `engine/step`, which runs the phases.
   A run saves adapters through the Save Adapter node, triggered by events.

## Processes

```
Browser (frontend ES modules)
   |  HTTP /api/v1 + server-sent events
Server process (FastAPI, SQLite, starts without torch)
   |-- use cases -> ports -> infrastructure adapters (files, SQLite, pip, probes)
   |-- GraphExecutionSupervisor: launch, cancel, adopt after a restart; one ExecutionWatcher thread per run tails its event file
   |-- memory admission and the ledger (RAM and VRAM; peaks remembered in SQLite)
   |-- StandbyPool: claims or dismisses a waiting worker before a spawn
   v  files: job, events (per-node frames), commands, log, holder state
Graph worker (child process, one per run)
   |-- graph.runtime builds the nodes in dependency order and calls make(inp)
   |-- nodes -> engine, data, families (torch, XPU); telemetry thread, allocator cap, host-RAM guard
   '-- after a good run that left a denoiser on the card it waits `runtime.keep_warm_min` for the next job
```

The server *starts* with torch, numpy, PIL and safetensors absent, so the setup page can install them (`backend/tests/test_server_imports.py`). After the
install, building the node catalog and resolving a node import the node modules, which import `engine` and torch: the server process then holds the ML stack
(about 0.5 GB resident, 1.4 s to load on a warm disk, measured on a CPU build). Execution stays in the child (`decisions/0008`).

`backend/infrastructure/` is grouped by concern:

| Package | Holds |
|---|---|
| `graph_protocol/` | what the server and a worker process agree on: the job, the event file, the command folder, a standby worker's folder |
| `graph_worker/` | the child process: `cli`, `worker` (`GraphWorker`), `execution`, `memory_guard`, `ram_guard`, `telemetry` |
| `graph_run/` | the server's side of a run: spawning (`graph_task_gateway`), the standby pool, process identity, metrics, the planned-runs pump |
| `graph/` | the node tree as the server sees it: catalog, runtime, starters |
| `admission/`, `persistence/`, `events/` | memory admission, SQLite repositories and migrations, the event bus |
| `stores/` | the workspace paths (`WorkspacePaths`), settings, assets, artifacts, journal, image libraries, remembered peaks |
| `environment/` | what this machine has and how to change it: probes, pip, virtualenv inspection, tokenizer files, host memory, server restart |

Backend layers: `domain` imports no other layer; `application` (use cases and one-file ports) imports `domain` only; `infrastructure` and `presentation` import
`application` and `domain`; `wiring` composes them. `scripts/check_imports.py` enforces this.

## The ideas and where they live

- **Families.** Nodes never name a family: they call the interfaces in `families/api` on the family named by the model part's `family_id` (`families/api/parts.py`; the registry returns the family).
  Adding a model = a new `families/<name>/` with a `fingerprint.py` and an entry in `families/registry.py` (see `developing.md`).
- **Load Model** (`nodes/model/load_model.py`). One loader: it reads only file headers, detects what a file holds and gives one output
  per part (an SDXL checkpoint: UNet, both CLIPs, VAE; an Anima setup: DiT, Qwen3, VAE). Scopes are folder lists, `families/api/library.py`.
- **Resolve.** A node's shape can depend on its parameters or files: `Node.resolve(params) -> Resolution` (`contracts/resolve.md`),
  asked by the editor while it shows "processing".
- **Events.** A second plane beside the data wires for going backward (end of epoch, prompts changed, checkpoint due, stop). `graph/events.py`, `contracts/events.md`.
- **Settings.** Environment facts (device, precision, VRAM limits, seeds) are graph settings, not ports: `graph/settings.py`, `contracts/settings.md`.
- **Addons.** Optional parts of a node instead of separate nodes: `internals/addons.md`.
- **Data chain.** library → latent cache → prompts (captions, tag shuffle/swap, pool, dropout) → buckets → noiser → batcher → conditioner → trainer
  (`nodes/dataset`, `nodes/conditioning`, `data/`). The cache refuses latents made by another VAE.
- **Display modules.** A node declares what is worth watching (`MODULES`); the trainer reports a flat per-step frame; `/graph` draws them
  with the shared board renderers. No per-node code in the frontend.
- **Libraries and runs.** Image libraries (`/api/v1/datasets`), run history, planned and parallel runs (`internals/parallel-runs.md`).
