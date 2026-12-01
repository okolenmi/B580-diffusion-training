# 0008 — Every graph run is a child process; one may stay on afterwards

**Status:** accepted; supersedes [0002](0002-graph-training-in-process.md). Built; the standby part waits for its hardware check (`TESTING.md` item 108).

## Context

0002 ran node code in the API process and accepted that a device fault, an out-of-memory kill or a segfault would take the server with it. Training on a 12 GB card
makes that cost real: an allocation failure on the XPU is not recoverable inside the process, and a run that dies must not take the editor, the other runs'
records and the memory ledger with it. The price of a process boundary (events must cross it) turned out to be small: an append-only event file with per-node
frames, tailed by the server, and a command file in the other direction (`contracts/runs.md`).

A fresh process per run has one cost the in-process design did not: a model left on the card by a finished generation is gone, so the next run loads it again.

## Decision

Each execution runs in its own child process (`graph_task_worker.py`) started by `SubprocessGraphTaskGateway`. The server never executes node code.

After a clean run that left a denoiser on the card, the worker may **stay** for `runtime.keep_warm_min` minutes (default 5) as a holder: it publishes its state in
a holder folder, takes the next job from a file, and keeps the denoiser in a `WarmStore`. A job that does not match (another device, a budget above the
worker's cap, a graph that does not ask to wait) makes the holder leave before a new child is spawned. An idle holder is never counted by the memory ledger, and it
releases the card by itself when the time runs out.

## Consequences

* A fault in a node costs one run. The server, the ledger and the other runs go on; a run that vanished without a record is reported as such (`test_a_killed_child_reports_no_outcome`).
* The server needs the stop and adoption machinery of 0003 for every run, and a way to know which pids are its own.
* The server process still imports the ML stack once the catalog is built (listing and resolving nodes imports the node modules); the child isolates *execution*, not imports.
* A holder is the one process the supervisor did not start for a given job, so its folder, claim lock and sweep are part of the contract, not an optimisation.
* Text encoders and the VAE are not kept between runs.

## What pins it

* `backend/tests/test_graph_task_gateway.py`: a real child runs a graph end to end, receives the memory arguments, reports a refused graph, is stopped by SIGINT and SIGTERM alike, and refuses a stranger pid.
* `backend/tests/test_standby.py`: the holder channel, the pool's claim and sweep, the worker's rules, two jobs in one worker, a worker without models leaving with its run.
* `backend/tests/test_graph_adoption.py`: a run that outlived a server restart is adopted.
