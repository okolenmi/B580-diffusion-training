"""Running one graph and reporting it: the part the child process and the in-process gateway share."""

from __future__ import annotations

import contextlib
import functools
import threading
from pathlib import Path

from .ram_guard import HostRamGuard


class EventReporter:
    """The runner's ``Reporter``: every stream frame (run and node states, monitor frames, memory) is appended to the
    event file, and the server republishes it onto its own bus. Sanitizing happens in the writer."""

    def __init__(self, writer) -> None:
        self._writer = writer

    def report(self, stream: str, frame: dict) -> None:
        self._writer.monitor(stream, frame)


def build_runtime(writer, registry=None, memory=None, env=None, commands=None, warm=None):
    """The one runtime both gateways run: the real one, wired to the file.

    ``registry`` lets the in-process gateway reuse the server's already-discovered one; the child passes nothing and
    discovers its own, with the model and dataset folders its parent handed down. ``memory`` is the run's GraphMemory,
    built by the caller before anything loads: its budget is what admission granted, so it wins over the graph's own
    ``memory.vram_max_mb``. None means the spawn carried no numbers.
    """
    from ..graph import tree
    from ..graph.contract_catalog import process_environment
    from ..graph.runtime import ContractGraphRuntime

    budget = None if memory is None else memory.budget_mb
    return ContractGraphRuntime(
        registry,
        reporter=EventReporter(writer),
        commands=commands,
        env=env if env is not None else process_environment(),
        runtime_factory=tree.make_runtime if warm is None else functools.partial(tree.make_runtime, warm=warm),
        # The budget is allocator MB (what admission counted); the card-wide limit is left to the card.
        overrides={} if budget is None else {"memory.allocator_mb": budget, "memory.vram_max_mb": "auto"},
    )


def run_execution(graph, writer, cancel: threading.Event, runtime, guard: HostRamGuard | None = None):
    """Run one graph, reporting every record through ``writer``.

    The single producer, shared by both gateways. A child process builds a
    runtime with ``build_runtime`` and calls this from ``main``; the
    in-process gateway builds one on a thread with a ``threading.Event``
    where the child has a SIGINT handler. Identical behaviour either way
    is the point: the alternative is two implementations of "run a graph
    and report it", and they would not stay identical -- and the whole
    reason the event file exists is so the parent's side never has to care
    which one ran.

    Returns the runtime's outcome. A failing *graph* is a normal outcome,
    recorded and returned; a failing *harness* raises, so the caller
    decides whether that deserves an error exit. A ``guard`` that stopped the run turns the stop into an error naming why.
    """
    outcome = runtime.execute(
        graph,
        cancel_event=cancel,
        on_node_done=lambda result: writer.node({
            "node_id": result.node_id,
            "ok": result.ok,
            "outputs": result.outputs,
            "error": result.error,
            "duration_ms": result.duration_ms,
        }),
    )
    error = outcome.error or (guard.breach if guard is not None else None)
    writer.outcome(error=error, results_count=len(outcome.results))
    return outcome


def commands_for(directory, dispatcher):
    """The run's command inbox as a context manager; a run launched without a folder accepts no actions."""
    from .command_inbox import CommandInbox

    if not directory:
        return contextlib.nullcontext()
    return CommandInbox(Path(directory), dispatcher.dispatch)
