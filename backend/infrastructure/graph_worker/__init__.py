"""The child process that runs one graph execution and reports through a file.

Launched as ``python -m backend.infrastructure.graph_worker --execution N --graph FILE --events FILE``. Nothing here is imported by
the server's request path, and the server imports nothing from here but the two helpers the in-process gateway shares
(``execution``) -- the two agree on the event file's format, which ``graph_event_stream`` owns.

Why it exists: a graph run in a thread inside the API server would mean a device fault, an OOM kill or a driver-level reset takes
the server and the run down together, and a long node build competes with everything else in the process. Out here, the worst
outcome is that *this* process dies, and the row says so.

* ``cli`` -- the argument parser and ``main`` (signals first, then the worker)
* ``worker`` -- ``GraphWorker``: one run, then optionally a wait for the next with the models kept
* ``execution`` -- the runtime and the one function that runs a graph and reports it, shared with the in-process gateway
* ``memory_guard`` -- the physical check and the allocator backstop, before anything loads
* ``telemetry`` -- the fixed-interval memory frames

Three things it deliberately does not do
----------------------------------------
* **No database access.** It writes no rows. The server owns the execution row and every status change on it, which keeps the
  compare-and-swap that the whole lifecycle rests on in exactly one place.
* **No validation.** ``validate`` is cheap, pure, and needed by the editor on every keystroke, so it stays in the server. This child
  runs a graph the server already validated.
* **No second source of truth for live data.** The monitor bus is a per-process in-memory deque with per-subscriber asyncio queues,
  neither of which a child can reach -- so reports are appended to the event file and the server republishes them onto its own bus.
  The file is the history, which is what makes "open the dashboard mid-run and see everything so far" still true.

A worker started with ``--holder`` and ``--keep-warm-s`` stays after a run that ended well and left models on the card, and takes the
next run from its holder folder (``standby_channel``); see ``standby_pool`` for how the server treats it.
"""
