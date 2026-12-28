# Active task: captions per CLIP, and the trainer's incorporated parts

Branch `clip-captions`. When a step is built, `docs/status.md` says so and the step here shrinks to one line. When all are done, this file goes to
`archive/`.

## What the owner asked for

1. Each text encoder has its own captions, as an input of the Conditioner that appears with the encoder (no extra node). A list may be left empty.
2. Caching is work of the trainer stage, never of loading CLIP.
3. A connection type **incorporation**: the connected node is an active part of its host's mechanism. Exclusive (one host) for now; a host must
   cope with the part's settings changing from outside.
4. **Ordering**: a part of the trainer that controls which batch comes next, with methods enough to look ahead, go back and change the order.
5. **Cache manager**: an exclusive part of the trainer that takes cache nodes and starts them within a budget. Exclusive because two trainers
   sharing a limited cache would evict each other's items every step.
6. **Trainer budget**: a part with RAM and VRAM limits for the trainer's own work. Caches have an *adaptive* mode that sizes itself from it.
7. Graph-wide RAM and VRAM caps, mostly for debugging memory.

## Already there (reuse, do not build beside it)

- Addons and slot sockets (`docs/internals/addons.md`): a wire into `slot:<name>` already fills a place inside a host. Incorporation is this wire made
  explicit and exclusive.
- `RunPart` (`engine/step/part.py`): the trainer already calls optional parts at fixed points of a run.
- Graph-wide caps: the settings `memory.vram_max_mb` (allocator cap) and `memory.ram_max_mb` (admission and `HostRamGuard`; the server's workers
  only, not the command line). Item 7 needs no new node.
- VRAM accounting: `ResidencyManager` (claims, `make_room`, `lendable`). RAM reading of this process: `backend/infrastructure/environment/`.
- Cache today: `ConditioningCache` (host RAM, `conditioning.cache_mb`), `ConditioningStore` (disk).

## Steps (in order; commit each)

1. **Captions per encoder.** Built (`docs/status.md`).
2. **Incorporation wire.** A part's output type derives from a part base; the validator refuses a part wired to two hosts; the editor draws the wire
   differently; contracts (`graph-json.md`, `catalog.md`) say so.
3. **Ordering** part on the trainer (slot `order`): the run's cursor over planned batches (`upcoming`, `seek`, a version that invalidates prefetched
   work). `shuffle`, `start_epoch`, `skip` move here from the Batcher if the design holds. Without it: today's order.
4. **Budget** part on the trainer (slot `budget`): `ram_mb`, `vram_mb`, never above the graph's caps.
5. **Cache manager** (slot `caches`) and **Conditioning Cache** node: fixed or adaptive size; encodes ahead in the Order's sequence within its
   limit; `cache_mb`, `persist`, `max_disk_mb` move off the Conditioner; setting `conditioning.prewarm` goes.

## Progress

- Step 1 committed. Next: step 2.

## Open points to tell the owner

- Old saved graphs wire `prompts` into the Batcher and Conditioner; they will need re-wiring.
