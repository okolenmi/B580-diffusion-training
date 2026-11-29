"""The child process: runs a graph execution and reports through a file; when the graph asked to keep its models it waits for the next run.

Launched as ``python -m backend.infrastructure.graph_task_worker
--execution N --graph FILE --events FILE``. Nothing here is imported by
the server, and the server imports nothing from here -- the two agree only
on the event file's format, which is what ``graph_event_stream`` owns.

Why it exists: a graph run in a thread inside the
API server would mean a device fault, an OOM kill or a driver-level reset takes the
server and the run down together, and a long node build competes with
everything else in the process. Out here, the worst outcome is that *this*
process dies, and the row says so.

A worker started with ``--holder`` and ``--keep-warm-s`` (``GraphWorker``) stays after a run that ended well and left models on the card,
and takes the next run from its holder folder (``standby_channel``); see ``standby_pool`` for how the server treats it.

Three things it deliberately does not do
----------------------------------------
* **No database access.** It writes no rows. The server owns the execution
  row and every status change on it, which keeps the compare-and-swap that
  the whole lifecycle rests on in exactly one place.
* **No validation.** ``validate`` is cheap, pure, and needed by the editor
  on every keystroke, so it stays in the server. This child runs a graph
  the server already validated.
* **No second source of truth for live data.** The monitor bus is a
  per-process in-memory deque with per-subscriber asyncio queues, neither
  of which a child can reach -- so reports are appended to the event file
  and the server republishes them onto its own bus. The file is the
  history, which is what makes "open the dashboard mid-run and see
  everything so far" still true.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import logging
import math
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from types import TracebackType
from typing import Literal

from ..python_floor import require_python
from .admission.graph_memory import CHECK_UNKNOWN
from .device_probe import DeviceProbe
from .host_ram_guard import HostRamGuard

logger = logging.getLogger(__name__)

#: Allocator-backstop outcomes (MEM-05 #3). ``enforced`` is the only one
#: that capped anything; the rest are the honest names for "could not",
#: each logged once per run and recorded in the telemetry so the UI
#: can say which happened -- never nothing.
BACKSTOP_ENFORCED = "enforced"
BACKSTOP_UNAVAILABLE = "unavailable"
BACKSTOP_UNKNOWN_BUDGET = "unknown_budget"
BACKSTOP_UNKNOWN_TOTAL = "unknown_total"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m backend.infrastructure.graph_task_worker",
        description="Run one graph execution and report through an event file.",
    )
    p.add_argument("--execution", type=int, required=True)
    p.add_argument("--graph", required=True, help="JSON GraphDefinition")
    p.add_argument("--events", required=True, help="append-only event file")
    p.add_argument("--commands", default=None, help="folder a page's actions arrive in (command_inbox); absent = no actions")
    # MEM-05 #1: the row's numbers, optional so a caller that has none
    # (and every test that never knew about them) still spawns -- the
    # child treats an absent pair as its explicit unknown.
    p.add_argument(
        "--memory-budget-mb",
        type=float,
        default=None,
        help="allocator MB this run may use (absent = unknown)",
    )
    p.add_argument(
        "--memory-grant-mb",
        type=float,
        default=None,
        help="device MB admission granted this run (absent = unknown)",
    )
    p.add_argument(
        "--memory-adaptive",
        action="store_true",
        help="the grant is a ceiling (budget was 'auto'): shrink it to the "
             "card's real free memory instead of refusing",
    )
    p.add_argument(
        "--vram-min-mb",
        type=float,
        default=0.0,
        help="the graph's declared floor; an adaptive run refuses below it",
    )
    p.add_argument(
        "--ram-max-mb",
        type=float,
        default=None,
        help="host-memory ceiling: the run is asked to stop when the process holds more (absent = no ceiling)",
    )
    p.add_argument("--holder", default=None, help="folder a worker that stays after a clean run waits in (standby_channel); absent = exit after the run")
    p.add_argument("--keep-warm-s", type=float, default=0.0, help="how long to wait for the next run once this one ended well (0 = exit)")
    return p


class _EventReporter:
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
    from .graph import tree
    from .graph.contract_catalog import process_environment
    from .graph.runtime import ContractGraphRuntime

    budget = None if memory is None else memory.budget_mb
    return ContractGraphRuntime(
        registry,
        reporter=_EventReporter(writer),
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


#: Head-room an adaptive run leaves below the card's free memory: the
#: allocator's fragmentation and the driver's own bookkeeping are not in
#: the free reading's accounting, and a run sized to the last megabyte
#: dies on the first spike.
ADAPTIVE_MARGIN_MB = 256.0

#: The least an adaptive run will start with when the graph states no
#: floor of its own. Below this nothing in this project's graphs does
#: useful work, and "ran in 600 MB" is a worse report than a refusal.
ADAPTIVE_FLOOR_MB = 1024.0


def physical_check_or_refuse(
    memory, writer, *, device="xpu", device_ctx=None,
    adaptive=False, vram_min_mb=0.0,
) -> bool:
    """MEM-05 #2: can the card really give what admission granted?

    The child's check, run after ``GraphMemory`` is built and before
    the graph runs anything: admission's ledger counts this project's
    own claims plus a fixed foreign reserve, and neither knows ComfyUI
    or the desktop -- the driver's real free memory is the only number
    that sees what they took. ``device`` is the graph file's device
    (``MemorySettings.device``); ``device_ctx`` is injectable for the
    scripted tests, which otherwise get a real ``DeviceContext``.

    The child's alone on purpose: an in-process run lives inside the
    admission process, where the ledger's own check just answered, and
    MEM-05 scopes this to the child -- where "exit cleanly" means
    something. True = proceed. A shortfall *becomes the run's outcome*
    (both numbers plus the party the ledger cannot see) and the child
    returns 1: the supervisor finalises from the outcome record alone
    and never reads the exit code, so this is the worker's normal
    error-outcome exit, not a crash. Unknowns -- the grant never
    travelled, or the backend cannot report free memory -- are logged
    and continue: when the question cannot be asked, say so rather than
    refuse on a zero or pretend it passed.
    """
    if device_ctx is None:
        device_ctx = DeviceProbe.for_device(device)

    check = memory.physical_check(device_ctx)
    if check.refused and adaptive:
        # The run asked for "auto": its grant is the most the ledger could
        # give, not a number the user chose, and the card has less free
        # than that (the ledger cannot see ComfyUI or the desktop).
        # Refusing here is what made every default run fail on a shared
        # card. Shrink to the real free memory, minus head-room, as long
        # as that still clears the graph's own floor.
        target = float(check.free_mb) - ADAPTIVE_MARGIN_MB
        floor = max(float(vram_min_mb or 0.0), ADAPTIVE_FLOOR_MB)
        if target >= floor:
            logger.warning(
                "memory 'auto': %.0f MB granted but only %.0f MB is free; "
                "running inside %.0f MB",
                check.grant_mb, check.free_mb, target,
            )
            memory.shrink_to(target)
            return True
        message = (
            f"memory: only {check.free_mb:.0f} MB is free on the card "
            f"({target:.0f} MB after {ADAPTIVE_MARGIN_MB:.0f} MB head-room), "
            f"below the {floor:.0f} MB this graph needs to start "
            f"(a foreign process such as ComfyUI or the desktop holds the rest)"
        )
        logger.warning("physical memory check refused the run: %s", message)
        writer.outcome(error=message, results_count=0)
        return False
    if check.refused:
        message = check.refusal_message()
        logger.warning("physical memory check refused the run: %s", message)
        writer.outcome(error=message, results_count=0)
        return False
    if check.status == CHECK_UNKNOWN:
        logger.warning(
            "physical memory check could not be performed: %s", check.reason
        )
    return True


def apply_allocator_backstop(memory, device) -> str:
    """MEM-05 #3: cap this process's allocator at ``budget / total``.

    The grant is what admission held on the device; the budget is what
    this process may hand out; the fraction is the one lever the
    allocator itself gives. Best-effort by design: a backstop that
    cannot be applied -- no budget stated, no total to divide by, no
    ``set_per_process_memory_fraction`` on this torch build -- is one
    warning and a continue, never a refusal. The physical check is the
    refusal; this is the belt to its braces.

    ``device`` is anything with ``total_memory_mb()`` and (on a real
    backend) ``set_per_process_memory_fraction()`` -- a
    ``DeviceContext`` or a fake -- mirroring ``GraphMemory``'s own
    duck-typed ``physical_check``.

    Returns the case, which the caller records in the telemetry: the
    UI says "enforced" or names why not, never nothing.
    """
    budget = memory.budget_mb
    if budget is None:
        logger.warning(
            "budget not enforced by the allocator: no budget was stated "
            "for this run"
        )
        return BACKSTOP_UNKNOWN_BUDGET
    total = device.total_memory_mb()
    if total is None or not math.isfinite(total) or total <= 0:
        logger.warning(
            "budget not enforced by the allocator: the device total is "
            "unknown"
        )
        return BACKSTOP_UNKNOWN_TOTAL
    # A budget above the total is a misconfiguration, not a license to
    # over-subscribe: the fraction is capped at "everything" and the
    # over-reach is left for the physical check to refuse (it compares
    # the grant against what is free, and the grant is the budget plus
    # overhead).
    fraction = budget / total
    if fraction > 1.0:
        logger.warning(
            "budget %.0f MB exceeds the device total %.0f MB; capping the "
            "allocator fraction at 1.0",
            budget,
            total,
        )
        fraction = 1.0
    if not hasattr(device, "set_per_process_memory_fraction"):
        logger.warning("budget not enforced by the allocator")
        return BACKSTOP_UNAVAILABLE
    if not device.set_per_process_memory_fraction(fraction):
        logger.warning("budget not enforced by the allocator")
        return BACKSTOP_UNAVAILABLE
    return BACKSTOP_ENFORCED


#: Seconds between memory telemetry frames (MEM-05 #4). One second
#: matches the monitor frames' own cadence (the writer's header's
#: "about one a second") and keeps even a multi-hour run's event file
#: to a few records a minute.
MEMORY_TELEMETRY_INTERVAL_S = 1.0


def _engine_high_water_mb() -> float:
    """What the engine saw before it reset its peak counters (it resets them after every step, so a sample of the
    counters alone misses the preparation phase and whatever peaked between two samples)."""
    try:
        from engine.devices import high_water_mb
    except Exception:  # noqa: BLE001 - a child without the engine on its path reports the counters only
        return 0.0
    return high_water_mb()


class MemoryTelemetry:
    """The child's fixed-interval memory producer (MEM-05 #4).

    A daemon thread, because the run must never wait for it: it writes
    a frame every ``interval_s`` until stopped, then writes one final
    frame -- the last numbers before the outcome, so the peak the
    watcher files is the run's true high-water mark rather than the
    last interval's (a run that ends between intervals would
    otherwise report a stale peak).

    A frame the device cannot answer (CPU: ``memory_stats()`` is None)
    is skipped, not zeroed -- unknown is never a zero (task rule 2).
    """

    def __init__(self, device, writer, memory, backstop, cancel,
                 interval_s: float = MEMORY_TELEMETRY_INTERVAL_S, guard: HostRamGuard | None = None) -> None:
        if interval_s <= 0:
            raise ValueError(
                f"interval_s must be positive, got {interval_s!r}"
            )
        self._device = device
        self._writer = writer
        self._memory = memory
        self._backstop = backstop
        self._cancel = cancel
        self._halt = threading.Event()  # its own: the run's `cancel` must stay a stop request, because the process may serve a next run
        self._guard = guard
        self._interval_s = interval_s
        self._thread = threading.Thread(
            target=self._loop,
            name="backend-graph-memory-telemetry",
            daemon=True,
        )

    def _frame(self) -> None:
        stats = self._device.memory_stats()
        if stats is None:
            return
        self._writer.memory(
            reserved_mb=stats["reserved_mb"],
            allocated_mb=stats["allocated_mb"],
            # The high-water mark of what the process *held* -- reserved
            # includes the allocator's cache, which is what admission's
            # remembered demand has to assume stays held.
            peak_mb=max(stats["peak_allocated_mb"], stats["peak_reserved_mb"], _engine_high_water_mb()),
            budget_mb=self._memory.budget_mb,
            backstop=self._backstop,
        )

    def _loop(self) -> None:
        # wait(timeout) returns True the instant the telemetry is halted, so a
        # stop costs no extra frame here -- stop() writes the final
        # one itself. A stop request ends the frames too: the run is winding down.
        while not self._halt.wait(self._interval_s) and not self._cancel.is_set():
            # Before the device frame: a CPU run has no device frames, and the ceiling is about the host.
            if self._guard is not None:
                self._guard.check()
            self._frame()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        # The final frame first: the run's last numbers, so the peak
        # the watcher files is the true high-water mark. Then cancel
        # (the loop exits at once) and join -- a daemon thread that
        # outlived the process would be a thread writing to a closed
        # file.
        self._frame()
        self._halt.set()
        self._thread.join()

    def __enter__(self) -> MemoryTelemetry:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        self.stop()
        # False, explicitly: a telemetry stop must never swallow an
        # exception the run is trying to raise.
        return False


def _commands_for(directory, dispatcher):
    """The run's command inbox as a context manager; a run launched without a folder accepts no actions."""
    from .command_inbox import CommandInbox

    if not directory:
        return contextlib.nullcontext()
    return CommandInbox(Path(directory), dispatcher.dispatch)


class _OwnedMemoryDevice:
    """A device that counts what this process already holds as free: a worker reused for a next run keeps its models on the card,
    and the physical check must not take them for somebody else's."""

    def __init__(self, device) -> None:
        self._device = device

    def free_memory_mb(self):
        free = self._device.free_memory_mb()
        stats = self._device.memory_stats()
        return free if free is None or stats is None else float(free) + float(stats["reserved_mb"])

    def __getattr__(self, name):
        return getattr(self._device, name)


class GraphWorker:
    """One worker process: runs the job it was started with and, when it was allowed to stay, waits for the next one with its models loaded.

    It stays only after a run that ended well and left something worth keeping; any stop, error, eviction or timer ends the process,
    which gives the card back. What it keeps is the ``WarmStore``: the next run gets a fresh runtime with its own settings and claims the
    kept models like anything it loaded itself.
    """

    POLL_S = 0.25

    def __init__(self, cancel: threading.Event, *, holder=None, keep_warm_s: float = 0.0) -> None:
        self._cancel = cancel
        self._holder = holder
        self._keep_warm_s = keep_warm_s
        self._warm = None
        self._served = 0
        self._device_ctx = None
        self._device_name = None
        self._backstop = None
        self._cap_mb: float | None = None

    @property
    def stays(self) -> bool:
        return self._holder is not None and self._keep_warm_s > 0

    def serve(self, job) -> int:
        code, clean = self._run(job)
        while clean and self.stays:
            job = self._wait()
            if job is None:
                break
            code, clean = self._run(job)
        return code

    # -- waiting -----------------------------------------------------------------------------------------------------------------

    def _state(self, state: str, job, **more) -> None:
        from .standby_channel import HolderState

        self._holder.publish(HolderState(pid=os.getpid(), state=state, execution=job.execution, device=self._device_name or "xpu",
                                         cap_mb=self._cap_mb, **more))

    def _wait(self):
        """Idle with the models loaded until a job arrives (it is returned), the timer ends, or a stop/eviction comes (None)."""
        from .standby_channel import BUSY, CLOSING, IDLE

        until = time.time() + self._keep_warm_s
        self._state(IDLE, self._last, until=until, held_mb=round(self._warm.megabytes(), 1))
        while not self._cancel.wait(self.POLL_S):
            job = self._holder.take_job()
            if job is not None:
                self._state(BUSY, job)  # at once: the pool must not offer this worker a second run while the first one starts
                return job
            if time.time() >= until:
                break
        self._state(CLOSING, self._last)
        return self._holder.take_job() if not self._cancel.is_set() else None  # an offer that came in at the last moment is still honoured

    # -- one run -----------------------------------------------------------------------------------------------------------------

    def _run(self, job) -> tuple[int, bool]:
        """Returns the exit code and whether the process may stay for another run."""
        from backend.domain.graph import GraphDefinition
        from graph import ActionDispatcher

        from .admission.graph_memory import GraphMemory
        from .graph_event_stream import ExecutionEventWriter
        from .standby_channel import BUSY

        self._last = job
        if job.log:
            self._redirect_log(job.log)
        writer = ExecutionEventWriter(Path(job.events))
        try:
            # MEM-05 #1: the memory picture first -- before discovery, before torch. A GraphMemory built later could only judge
            # what had already loaded; built here, a bad number fails the run while nothing is loaded yet (the except below
            # turns the ValueError into an outcome record, like any other run outcome). Reading the graph file itself is not
            # "loading": it is the small definition JSON, and it names the device.
            memory = GraphMemory(grant_mb=job.memory_grant_mb, budget_mb=job.memory_budget_mb)
            graph = GraphDefinition.from_dict(json.loads(Path(job.graph).read_text(encoding="utf-8")))
            first = self._device_ctx is None
            if first:
                self._device_name = graph.memory.device
                self._device_ctx = DeviceProbe.for_device(self._device_name)
            if self.stays:
                self._state(BUSY, job)
            if not first:
                self._device_ctx.forget_peaks()
            # MEM-05 #2, after the device context exists and before any node has built anything: if the card cannot actually
            # give the grant the ledger held, this becomes the outcome and the process exits cleanly -- before any model is
            # loaded. Unknowns continue with a warning (see the helper). The context is shared with the backstop below: the
            # check asks it what is free, the backstop asks it what exists in total.
            checked = self._device_ctx if first else _OwnedMemoryDevice(self._device_ctx)
            if not physical_check_or_refuse(memory, writer, device=self._device_name, device_ctx=checked,
                                            adaptive=job.memory_adaptive, vram_min_mb=job.vram_min_mb):
                return 1, False
            if first:
                # MEM-05 #3: the allocator's own cap, best-effort; set once per process, so a later run may not ask for more.
                self._backstop = apply_allocator_backstop(memory, self._device_ctx)
                self._cap_mb = memory.budget_mb if self._backstop == BACKSTOP_ENFORCED else None
            writer.memory(reserved_mb=0.0, allocated_mb=0.0, peak_mb=0.0, budget_mb=memory.budget_mb, backstop=self._backstop)
            if self.stays and self._warm is None:
                from engine.generate.warm import WarmStore

                self._warm = WarmStore()
            # The fixed-interval producer wraps the whole run -- discovery included, which is the longest stretch of
            # device-quiet time and would otherwise be the one part of the process no frame covers.
            dispatcher = ActionDispatcher(_EventReporter(writer))
            guard = None if job.ram_max_mb is None else HostRamGuard(job.ram_max_mb, self._cancel)
            with MemoryTelemetry(self._device_ctx, writer, memory, self._backstop, self._cancel, guard=guard), \
                    _commands_for(job.commands, dispatcher):
                outcome = run_execution(graph, writer, self._cancel, build_runtime(writer, memory=memory, commands=dispatcher, warm=self._warm), guard)
            failed = bool(outcome.error or (guard is not None and guard.breach))
            return (1 if failed else 0), self._worth_keeping(failed, writer)
        except Exception as exc:  # noqa: BLE001 -- the server needs to hear about this
            writer.outcome(error=f"{type(exc).__name__}: {exc}", results_count=0)
            traceback.print_exc(file=sys.stderr)
            return 1, False
        finally:
            writer.close()

    def _worth_keeping(self, failed: bool, writer) -> bool:
        """After a run: stay only when it ended well, nobody asked it to stop, and it left models worth the wait."""
        self._served += 1
        if failed or self._cancel.is_set() or self._warm is None or not self.stays:
            return False
        try:
            kept = self._warm.settle()
        except Exception:  # noqa: BLE001 -- a store that cannot settle is not worth trusting with the card
            logger.exception("settling the kept models failed")
            return False
        if kept:
            writer.released()  # everything this run wrote is on the file; the process stays on for the next one
        return bool(kept)

    @staticmethod
    def _redirect_log(path: str) -> None:
        """A run on a reused worker writes its own log, not the one the worker was started with."""
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(fd)
        except OSError:
            logger.debug("could not redirect the log to %s", path)


def main(argv: list[str] | None = None) -> int:
    # The floor first, before the signal handlers: a child that cannot run
    # should say why on stderr, where the supervisor's log will keep it.
    require_python()

    # Signals first, before anything that can take time -- which is the
    # whole point, because a stop that arrives before this line lands on
    # Python's default handler and kills the process instead of asking it.
    # `cancel` and `signal` are stdlib and already imported at module scope,
    # so this costs nothing and needs no project code.
    cancel = threading.Event()

    def _on_stop(_signum, _frame):
        # The gateway sends SIGINT for a cooperative stop and escalates to
        # SIGKILL after its grace period, so the only thing to do here is
        # let the runtime notice between steps.
        #
        # SIGTERM gets the same treatment: unhandled, the default disposition
        # kills the child on arrival and no outcome record is written
        # (docs/internals/backend-measurements.md). A run stopped by SIGTERM is stopped *on purpose* -- `kill`,
        # `docker stop` and systemd all send it -- and with no record the
        # supervisor falls back to "execution process exited without
        # reporting an outcome (crashed, or a device fault killed it)",
        # which is false, sends the reader to a crash that did not happen,
        # and loses the results the run had already produced.
        #
        # Making it cooperative does mean a SIGTERM does not kill
        # instantly: the stop is noticed at the next step boundary, so a
        # container runtime that wanted it gone sooner still sends
        # SIGKILL, and the project's own escalation is SIGINT -> SIGKILL
        # either way. What it buys is the outcome record and a released
        # device instead of an unexplained death. A worker waiting for its next run takes the same signal as "leave".
        cancel.set()

    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGTERM, _on_stop)

    args = _build_parser().parse_args(argv)

    # Before anything imports torch: SYCL reads these at its own runtime
    # init, so setting them even slightly late is too late.
    from engine.xpu_env import set_perf_env

    set_perf_env()

    from .standby_channel import StandbyChannel
    from .worker_job import WorkerJob

    holder = StandbyChannel(Path(args.holder)) if args.holder else None
    try:
        return GraphWorker(cancel, holder=holder, keep_warm_s=args.keep_warm_s).serve(WorkerJob.from_args(args))
    finally:
        if holder is not None:
            holder.remove()


if __name__ == "__main__":
    sys.exit(main())
