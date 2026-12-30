# Persistence on disk

Part of the trainer manual (`../MANUAL.md` has the short version). Status: `verified` = run on the B580, `untested` = unit-tested in the sandbox only.

| What | Where | Control |
|---|---|---|
| Latent cache | next to the dataset | `latents.*` keys; rebuilt when they change |
| Conditioning store | next to the dataset | `persist`, `max_disk_mb` |
| Adapters | `--output`, every `--save-every` steps | `saver.name`, `format` (kohya, native) |

## Declared but not implemented

Step graph capture is the trainer's `graph` port, not a graph setting. Block swap (denoiser blocks held on the host)
is not built and has no setting; see `internals/memory.md`, "Open".
Read by code: `memory.vram_max_mb`, `memory.vram_min_mb`, `memory.margin_mb`, `memory.strict`, `device.default`, `precision.*`,
``runtime.residency.calibration_steps`, `runtime.empty_cache_every_n_steps`,
`runtime.profile` (turns the trainer's `timing` on), `conditioning.cache_mb` (size of the encoded-prompt cache,
auto = 4096 MB, less under a smaller Trainer Budget), `conditioning.prewarm` (off = encode captions when first
needed; on, the trainer encodes them ahead of the steps that read them; a Cache Manager wired into the trainer
replaces both settings with its caches' own), `seed.base` (the one seed of a run; a node's own seed, where set, replaces it for
that node; see [quality.md](quality.md), Seeds).

Frozen base weights in int8 and NF4 are built (`adapter.base_precision`, see vram.md).
