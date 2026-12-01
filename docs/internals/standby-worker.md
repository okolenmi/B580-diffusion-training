# Standby worker

`runtime.keep_warm_min` (minutes, 0 = off; 5 by default). After a run that ended well and left a denoiser on the card, the worker process waits
that long for the next run with the denoiser loaded, so the next image skips the load and the process's kernel caches stay.

## Rules

- **A helper that must not get in the way:** the ledger never counts it.
- **A run that does not match** (another device, a bigger allocator budget than the worker was set up with, a graph that did not ask to wait)
  makes the worker leave the card before that run starts.
- **The worker exits by itself** when the time is up, on a stop, after an error, or when the run left nothing worth keeping. At server start,
  leftovers are asked to leave.
- **A matching run** gets the worker through a folder protocol (`graph_run/standby_channel.py`, `graph_run/standby_pool.py`, `GraphWorker` in `graph_worker/worker.py`)
  and a fresh runtime with its own settings. What the run did not use is dropped, not moved to the host (`engine/generate/warm.py`, `shelf.py`).
- **The watcher** ends a run at the `released` record, not at the process's exit.

## Not kept

Only the denoiser (and the kernel caches of the process) stays; the text encoders and the VAE are loaded again by each run (the page cache keeps
their files warm). A cache for them would follow the shelf's pattern (`engine/generate/shelf.py`).

## Checks

CPU-tested (`test_standby.py`: protocol, pool decisions, a worker running two jobs in one process; `check_memory` shelf). Not run on the card:
`TESTING.md` 108.
