"""``GraphWorker``: one worker process, one run at a time, optionally waiting with its models loaded for the next."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from ..device_probe import DeviceProbe
from .ram_guard import HostRamGuard
from .execution import EventReporter, build_runtime, commands_for, run_execution
from .memory_guard import BACKSTOP_ENFORCED, OwnedMemoryDevice, apply_allocator_backstop, physical_check_or_refuse
from .telemetry import MemoryTelemetry

logger = logging.getLogger(__name__)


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
        from ..graph_run.standby_channel import HolderState

        self._holder.publish(HolderState(pid=os.getpid(), state=state, execution=job.execution, device=self._device_name or "xpu",
                                         cap_mb=self._cap_mb, **more))

    def _wait(self):
        """Idle with the models loaded until a job arrives (it is returned), the timer ends, or a stop/eviction comes (None)."""
        from ..graph_run.standby_channel import BUSY, CLOSING, IDLE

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

        from ..admission.graph_memory import GraphMemory
        from ..graph_run.graph_event_stream import ExecutionEventWriter
        from ..graph_run.standby_channel import BUSY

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
            checked = self._device_ctx if first else OwnedMemoryDevice(self._device_ctx)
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
            dispatcher = ActionDispatcher(EventReporter(writer))
            guard = None if job.ram_max_mb is None else HostRamGuard(job.ram_max_mb, self._cancel)
            with MemoryTelemetry(self._device_ctx, writer, memory, self._backstop, self._cancel, guard=guard), \
                    commands_for(job.commands, dispatcher):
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
