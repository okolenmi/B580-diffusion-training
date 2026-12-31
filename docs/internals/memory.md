# 71. Device memory: sources, levers, and what is still open

The monitor's data is `ResidencyManager.breakdown()` (reported as the `memory` stream, and printed by `python -m run`):
each resident (model, optimizer state, encoders), other live tensors, the step's activation peak, free blocks the
allocator keeps, and what the driver holds outside the allocator. `device_used` (from the driver) is the number that
predicts out-of-memory; the allocator's own peak understates it.

## Levers in place

| Lever | Cost to speed | Where |
|---|---|---|
| Text encoders on the host except while encoding (`OnDemandKit`); the device cache is emptied when they leave | one round trip per epoch | `engine/runtime/encoders.py`, Conditioner node |
| VAE released and the device cache emptied after the latent cache is built | none | Latent Cache node |
| Generation: the denoiser stays on the card after sampling; it goes to the host only when a load does not fit the budget or a decode runs out of memory, and the decode then retries before tiling | none while it fits | `engine/generate/shelf.py`, Sampler, Decode Image |
| Generation with `runtime.keep_warm_min` above 0: after a good run the worker waits for the next with the denoiser still on the card. The ledger does not count the waiting worker; it leaves before any run that does not match, and by itself when its time is up. The next run's residency manager claims what was kept; a denoiser the run does not ask for is dropped when a new one loads. A matching run's allocator budget may not exceed the cap the worker was set up with; its physical check counts the worker's own reserved memory as free | the wait costs card memory only while nobody else asks for it | `engine/generate/warm.py`, `backend/infrastructure/graph_run/standby_pool.py`, `GraphWorker` |
| Frozen weights in bf16, loaded straight to the device (meta construction, no fp32 copy) | none | `families/sdxl/denoiser.py` |
| Activation checkpointing: residual blocks always, transformer blocks by `attention_fraction` | recompute of the chosen blocks | `engine/runtime/checkpointing.py` |
| Fused optimizer (no gradient pile-up), grouped updates, int8 optimizer state | small | `engine/optim` |
| Allocator cache emptied after any offload, and whenever cached blocks push the card past the ceiling (the driver's own allocations for a new shape cannot make the allocator release them) | one synchronise, only when needed | `ResidencyManager` |
| Memory is claimed by name and purpose (`claim`); the ledger lists every claim, what no claim covers, the allocator's free memory (returnable segments vs pieces stuck between live blocks), this process's memory outside the allocator and other programs; each row is one slice of `device_used` | none | `ResidencyManager.claim/ledger` |
| Long-lived tensors are placed first (weights, adapter factors, optimizer state, gradients held and zeroed in place) and the cache is handed back once (`settle`), so no step allocates between them and the allocator can return whole segments | none | `Optimizer.hold_grads`, `ResidencyManager.settle` |
| A probe (one and a few samples of the largest shape, nothing applied) gives two points of (latent pixels, megabytes); the planner fits a fixed part plus a part that grows with the pixels (a single point counted the fixed part per pixel and overstated big batches by up to 40%), lifts the line over every point seen, and each step's peak keeps it current; a batch predicted not to fit runs as the fewest equal chunks whose gradients add up to the batch's | a split batch runs in more, smaller passes | `StepPlanner`, `Trainer._probe`, `Trainer._window` |
| The starter's Bucketer pads every latent to a multiple of 32 px and the loss is masked there (old implementation's method): the model sees a few dozen shapes instead of hundreds, nothing is cut away, peak memory is that of the padded shape | some extra compute in the padding | Bucketer node, `Batcher` |
| Latent Cache encodes one image at a time with exact sizes (a `step` setting, default 8, can cut sides further), the controller is started by the first node that uses the device, and images are decoded on a background thread: every distinct shape and batch size compiles kernels on one CPU thread (seconds each, GPU idle), and encoder activations of a big batch fill the card | none | Latent Cache node, `LatentCache.build` |
| One margin (`memory.margin_mb`, 512): allocator cap = limit - what the driver holds outside the allocator (measured, re-measured after steps) - margin; the ceiling for evictions = limit - margin; the planner's reserve is only what the update holds at the peak. Before this there were four stacked margins (10% of the limit, 1 GB then 0.5 GB headroom, a 768 MB reserve, 15% on growth) that left a 10240 limit with about 7.6 GB. At the cap the allocator gives back its free blocks before failing; `make_room` also checks the cap, so a load that needs more than the cap leaves is refused with the ledger instead of failing in the allocator | none | `ResidencyManager._cap`, `make_room`, `Accelerator.cap_allocator` |
| A step that runs out of memory is run again once on the same batches after cache and garbage are released, while no update has been applied; the cap then leaves more room for the driver | one repeated step | `Trainer._step`, `ResidencyManager.recover` |
| Trainer option `tune_checkpointing` (off by default): before step 1 the probe is run at the starting share of checkpointed transformer blocks and at half of it, the cost per pixel is extended linearly, and the share goes down in quarters as far as the largest batch of the run still fits the allocator cap minus a reserve; each share picked is measured before it is kept. Fewer recomputed blocks means fewer launches (the step is launch-bound), at the price of activations | up to a third of the recompute, as far as memory allows | `CheckpointDensity`, `Trainer._probe` |
| Trainer option `checkpoint_by=measured` (with `tune_checkpointing`): the probe's backward runs the checkpointer's observer, which times each block's recompute and takes the allocated-memory delta as its activation size; the blocks are ranked by milliseconds per megabyte and kept un-checkpointed while the largest batch still fits (probe sizes scaled by the pixel ratio, margin included); the result is measured again and, if it does not fit, the lowest-ranked quarter goes back to checkpointing | the best recompute per megabyte instead of an even share; residual blocks can be kept | `BlockProfiler`, `BlockPlacement` |
| LoRA's small factor takes the scale, not the full-size branch output | one full-size multiply per layer | `adapters/layers.py` |
| Frozen base weights of int8/NF4 runs stay on the host while the network is built and each layer goes to the card just before it converts (adapter factors are drawn on the card, so the numbers are those of an unstaged load); the card never holds the dense network, only the converted part and one dense layer. Before this the whole dense model sat on the card first and preparation peaked above the steady need (about 5.1 GB reserved against 3.3 GB for NF4), so a budget that fits the training failed in preparation. Not used with merges or DoRA | none (host reads were already the source) | `InjectAdapter.build`, `FrozenQuantizer.run(move_to=)` |
| Conversion of a plain `nn.Linear` (`FrozenQuantizer.run`) copies its dense weight to the card inside a layer of its own and empties it as soon as the replacement exists; the network's layer never holds it there, so nothing that keeps the network alive can keep 2 B per weight on the card next to the 0.8 B of the converted one | one dense layer at a time | `FrozenQuantizer._staged`, `_free_dense` |
| 6-bit conversion (`FrozenQuantizer.run`, Auto Describe) quantizes a weight in row slices (64 MB of float temporaries, same bytes as the whole) and the caller's `release` hands the allocator's cache back every 8 layers and at the end; over hundreds of layers freed dense weights and temporaries otherwise pile up as cached blocks the driver cannot take | one cache release per 8 layers | `SixbitCodec.quantize`, `LlavaLoader` |
| Loading the text encoders between steps may send the model (`lendable` claim) to the host when nothing else makes room, and brings it back when the encoders leave (about a second per 5 GB each way). Gradients and the allocator's own cap are untouched; refused once a step graph has been captured (its kernels hold the weights' addresses), and when the encoders are kept on the card (`hold`) | one model round trip per encoder visit, only on a tight budget | `ResidencyManager.make_room(borrow=True)`, `OnDemandKit.session(between_steps=True)` |
| A side job that loads its own weights between steps (Training Samples: the VAE) clears the card first: `ResidencyManager.aside(why, lend=)` moves what is not pinned (the optimizer's state) to the host, with `lend=True` the lendable model too (not once a step graph has been captured), and brings it all back, last moved first, when the block ends, also on an error | the optimizer's state, and for the decode the model, go to the host and back once per round | `ResidencyManager.aside`, `ProgressSampler` |
| `memory.allocator_mb`: a cap on the allocator itself. The server passes a run's admitted demand (allocator MB: observed peak + pillow, or the stated budget) here; `memory.vram_max_mb` remains the card-wide limit that counts the memory outside the allocator and other programs. Before this the demand was passed as the card limit and the cap came out 1.1 GB lower than what the run had been measured to need | none | `AllocatorCap._set`, `graph_task_worker.build_runtime` |
| Pressure levers between steps: cache every step, then park residents (offload after the step, reload before the next) | one transfer per parked resident per step | `ResidencyManager` |

An encoder visit is sized as the encoders' weights plus 512 MB of working room (loading stages tensors and the first forward allocates activations), and `make_room` first gives the allocator's free cached blocks back, so a visit is judged on what is really held. A refused or failed load or encode leaves a `failed` memory event with the allocator's numbers and the ledger (`ResidencyManager.note_failure`), and each visit's cache release a `cache_returned` event; a run that still fails at a refresh shows from these what held the memory. Whether the allowance is enough on the B580 is for the owner's re-run of the native prompt refresh (TESTING, Mission 7 repeat).

A stated budget below what the first training step needs cannot be rescued by lending the model: the step runs out of memory, the run ends with a `MemoryBudgetExceeded` naming the MB per claim, and a `failed` event carries the allocator's numbers. Measured on the B580 with a native SDXL model at batch 2, 512 px: 6302 MB trains (model lent for the prompt refresh, step time unchanged), 5900 MB does not.

## Why the SDXL text encoders weigh 1.5 GB
Two encoders: CLIP-L (about 0.25 GB) and OpenCLIP-bigG (about 1.3 GB). They could be loaded one at a time when the budget is small, but the larger one alone is most of the load, so that saves only about 0.17 GB and costs a second round trip; the model parking above is the lever that actually frees room.

## The "auto" budget and remembered peaks
`vram_max_mb = auto` means "what the card has free", checked at every start. A run with nothing remembered about its configuration claims the whole ledger and the child lowers its allocator cap to the card's real free memory minus 256 MB (a foreign program such as ComfyUI is not in the ledger). A remembered peak (`memory_peaks.db`, per configuration fingerprint) makes the next run claim and cap at `peak + 150 MB` instead, which lets runs share the card, and is checked exactly, with no lowering.

A remembered peak is therefore only as good as the run that left it. `ExecutionRecorder` keeps the highest peak a child reports and decides at the end (`settle_peak`):
* a **finished** run files it, unless the child lowered its cap below the admitted demand (frame `budget_mb` under the row's `demand_mb`): that run peaked at what the card could give, not at what it needs;
* a **failed** run files nothing, and when it was admitted on a remembered peak (`demand_source = observed`) that peak is dropped (`PeakStore.forget`), so the next run measures again with the free-memory recheck;
* a **stopped** run does neither.
Before this a run squeezed by ComfyUI filed its low peak even when it died, and every later auto run was capped there and failed on a free card.

## Host memory (`memory.ram_max_mb`)
A run's ceiling on the host RAM it holds. `auto` (the default) has no limit and no check, as before. A stated value is used twice:
* **Admission** (`application/host_ram_admission.py`, called from `ExecutionAdmission.claim` before the card's ledger): the run needs `ceiling <= min(available, total - reserve - promised)`, where *available* is the kernel's `MemAvailable` (it sees every other program), *reserve* is 1024 MB kept for the system and *promised* is the sum of the stated ceilings of the runs alive (read from their rows). Host RAM is not a ledger: no claim is held, so a refusal has nothing to hand back. A refusal is a 409 `memory_unavailable` with `details.reason = host_memory`; when running graphs hold promises it is worth waiting for and the planned-run pump retries it, otherwise it is final. A machine that cannot report RAM (no `/proc`) is not checked.
* **The child** (`infrastructure/graph_worker/ram_guard.py`, driven by the telemetry thread once a second): when the process holds more than the ceiling it sets the run's stop event, and the outcome is written as an error naming the numbers (not as a quiet stop). It is cooperative like every stop: a node in the middle of a big allocation or load is not interrupted, the run ends at its next safe point, and the Stop button's SIGKILL escalation still applies. An unreadable process is not over (unknown is not a number).
What counts is `RssAnon + RssShmem` of `/proc/<pid>/status` (private and shared anonymous memory, which includes pinned host copies); file-backed pages, such as a memory-mapped checkpoint, are reclaimable and left out. The in-process gateway (tests) has no telemetry thread and enforces nothing.

## Open (port or build when measurement says it pays)

NF4 frozen weights (old `nf4_weight_store`, `nf4_lora_layer`; measured on the B580 as 16-20% slower for 180-1361 MB, so only where memory is the binding constraint); block swap; activation offload to the host; oneDNN
primitive-cache sizing and thrash detection (old `xpu_env`, `cache_thrash`).

## Carried over from the old implementation (measured on the B580, `nodes/xpu_env.py`, `archive/old-documentation/known-issues/open.md`)

* A new latent shape costs about 3.85 s the first time it reaches the GPU (kernel and primitive creation). With
  oneDNN's default primitive cache (1024 entries) a shape that comes back also costs that much again; with 2048 it
  costs the normal step time. The requirement is about 29-35 primitives per distinct latent shape and batch size. The
  capacity is a ceiling that costs no memory, so `hardware/env.py` starts every process with 65536 instead of sizing it
  from the dataset; an exported `ONEDNN_PRIMITIVE_CACHE_CAPACITY` replaces it, and a training run's log prints the value
  it has. Sizing by dataset never ran under the web server: the server's own default reached the training process looking
  like an exported value, so runs started there stayed at 4096. Confirmed on the card: at 65536 the recurring waits end
  once every shape has been seen. First sightings cannot be cached
  across runs; fewer distinct shapes (bucketing with a multiple above 1) is the only lever. A short test run on a
  mixed-aspect dataset is therefore dominated by first sightings and looks much slower than a long run.
* The SYCL variables in `hardware/env.py` keep the kernel cache in memory and avoid stalls; the entry points
  (`run.py`, `scripts/xpu_smoke.py`) set them before anything touches the device.
* "1024" means the **short side** is 1024 px. The long side keeps the aspect ratio, up to `max_aspect` times the base
  (2048 by default) and longer images are split into several crops. A 2:3 photo is therefore 1024x1536, about 1.5 times
  the pixels of a square 1024, and its activations are larger by the same factor. Lower the base to lower memory.

## What is kept between runs, and what is not

| Kept | Where | Condition |
|---|---|---|
| Latents of the images | dataset folder, keyed by VAE and size policy | always |
| Text encodings of *stable* prompts (`Lifetime.STABLE`: captions of the set, dropout results) | dataset folder, `conditioning/`, one file per encoder identity | optional (`persist`), bounded by `max_disk_mb`; stops writing when full |

Prompts carry their lifetime (`data.prompts.Prompt` is a `str` with a `lifetime`): a stage that draws from a large space
(`TagShuffle`, `TagSwap`, `CaptionPool`) makes the prompts it changes FLEETING, and those never reach the disk, though
they live in memory for the epoch. A route that generates prompts of its own (a classifier, a blend) hands out
`Prompt(text, Lifetime.FLEETING)`. Not kept: noise and timesteps (they are the randomness), activations (every update
changes them), kernel compilations (oneDNN does not persist them; the SYCL disk cache measured 2%), converted model files
(disk to disk).

## Reading the ledger

Every row of the ledger is a separate slice of what the driver reports, so the rows add up to `device_used`.
"Ours" and "other programs" are separated with the kernel's per-client statistics (`/proc/self/fdinfo`, the DRM
`drm-resident-vram*` keys); where the kernel does not report them the single row "outside allocator" says so. The
events that explain a change in the card's memory: `allocator_cap` (names each term of the cap), `cache_returned` (what
an `empty_cache` returned, and whether the card's free memory rose by as much or other users took it), `cost` and
`breakdown` (outside memory split, segment count, allocator cache flushes). `--memory-log` adds `process_mb`,
`active_mb`, `split_free_mb`, `segments` and `alloc_retries` columns.
