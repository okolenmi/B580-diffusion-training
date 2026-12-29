# Done: captions per CLIP, and the trainer's incorporated parts

Finished on branch `clip-captions`; `docs/status.md` and `docs/internals/addons.md` describe what was built.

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

## How it was answered

Items 1-6 are built (`docs/status.md`). Item 7 needed no new node: the settings `memory.vram_max_mb` and `memory.ram_max_mb` already cap a
whole run (the RAM cap on the server's workers only). The settings `conditioning.cache_mb` and `conditioning.prewarm` stayed, as what the
trainer does when no Cache Manager is wired.

## Open when this was closed

- Old saved graphs wire `prompts` into the Batcher and Conditioner, or set `cache_mb`/`persist` on the Conditioner; they need re-wiring.
- No cache lives on the card yet, so a trainer's VRAM limit bounds the training only; adaptive caches size themselves from host memory.
- A changed `Batch Order` applies from the next epoch laid out, and nothing in the app changes a running graph's settings.
- Not checked on a card or with real weights (`TESTING.md` 139).
