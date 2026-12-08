"""ExecutionWatcher: tails one run's event file until the run ends, then hands the outcome to whoever finalises.

It re-reads the row instead of trusting its own memory (the authoritative status lives there) and contains its own exceptions: losing
progress reporting must never lose the run, because the final write carries the results anyway.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..domain.value_objects import ExecutionId, GraphStatus
from .child_stopper import ChildStopper
from .execution_recorder import ExecutionRecorder
from .lifecycle_writer import ExecutionLifecycleWriter
from .ports.clock import Clock
from .ports.graph_execution_repository import GraphExecutionRepository
from .ports.graph_task_gateway import GraphTaskGateway

logger = logging.getLogger(__name__)

#: ``(execution_id, pid, saw_outcome, outcome_error, abandoned)``: called once per watched run, whichever way the watch ended.
OnEnd = Callable[[ExecutionId, int, bool, "str | None", bool], None]


@dataclass
class _Watched:
    """One run being watched; what the loop learns is kept here so the failure path sees it too."""

    execution_id: ExecutionId
    pid: int
    tail: Any
    catch_up: bool
    outcomes: list[dict] = field(default_factory=list)


class ExecutionWatcher:
    def __init__(
        self,
        *,
        executions: GraphExecutionRepository,
        writer: ExecutionLifecycleWriter,
        clock: Clock,
        gateway: GraphTaskGateway,
        recorder: ExecutionRecorder,
        stopper: ChildStopper,
        on_end: OnEnd,
        on_caught_up: Callable[[ExecutionId], None],
        poll_interval: float,
        max_poll_failures: int,
    ) -> None:
        self._executions = executions
        self._writer = writer
        self._clock = clock
        self._gateway = gateway
        self._recorder = recorder
        self._stopper = stopper
        self._on_end = on_end
        self._on_caught_up = on_caught_up
        self._poll_interval = poll_interval
        # How many consecutive poll failures the watcher rides out before giving up on a run it is otherwise watching.
        # One transient error (a locked database) must not cost the run its supervisor; a persistent one must not
        # cost the server a thread that retries forever.
        self.max_poll_failures = max_poll_failures

    def claim(self, execution_id: ExecutionId) -> bool:
        """``queued -> running``, or lose the race and do nothing.

        The stop use case signals before it CASes, so if it wins the row from ``queued`` the child is killed by the caller
        rather than left building a graph nobody is waiting for.
        """
        execution = self._executions.get(execution_id)
        if execution is None or execution.status is not GraphStatus.QUEUED:
            return False  # stopped/reconciled before the claim; that writer won
        execution.mark_running(at=self._clock.now())
        return self._writer.commit(execution, expected=GraphStatus.QUEUED)

    def watch(self, execution_id: ExecutionId, pid: int, tail, catch_up: bool = False) -> None:
        """Tail one run until it ends, then call ``on_end``. Runs on the thread the supervisor started for this run.

        ``catch_up`` is set only for an adopted run: the file is read from the top over a span that already happened, and node
        records in that span must not be recorded again.
        """
        run = _Watched(execution_id, pid, tail, catch_up)
        abandoned = False
        try:
            if not catch_up and not self.claim(execution_id):
                # A stop won the row while the child was still starting. It never wrote anything and nothing will read its
                # event file, so it goes now.
                self._gateway.kill(pid)
                return
            self._follow(run)
        except Exception:  # noqa: BLE001 -- the thread must not die silently
            logger.exception("watcher for graph execution %s can no longer continue", execution_id)
            abandoned = self._stopper.abandon(execution_id, pid)
            if abandoned:
                # The child may well have finished as it was being stopped, and its own record is better evidence than our
                # failure to watch it.
                try:
                    run.outcomes += self._recorder.apply(execution_id, tail.poll(), run.catch_up)
                except Exception:  # noqa: BLE001 -- already giving up
                    logger.exception("final drain after abandoning execution %s failed", execution_id)
        finally:
            self._stopper.forget(execution_id)
            outcomes = run.outcomes
            self._on_end(execution_id, pid, bool(outcomes), outcomes[-1].get("error") if outcomes else None, abandoned)

    def _follow(self, run: _Watched) -> None:
        execution_id, pid, tail = run.execution_id, run.pid, run.tail
        consecutive_failures = 0
        while True:
            # Guarded per iteration, not around the whole loop: a single failed poll must not end the supervision of a
            # healthy run, or the terminal write would release the single-active check while the child carries on and two
            # trainers end up on one card. Most poll failures are transient (a locked database), so they are ridden out;
            # only a run of them means the watcher cannot continue.
            try:
                # `tail.poll()` advances its offset as it hands a batch over, so a retry cannot re-read it. That costs
                # nothing: every path inside `apply` is guarded per record, so a failing cycle loses no records.
                batch = tail.poll()
                if batch:
                    self._stopper.heard(execution_id)
                run.outcomes += self._recorder.apply(execution_id, batch, run.catch_up)
                execution = self._executions.get(execution_id)
                if run.catch_up and tail.caught_up:
                    # Exactly caught up, not "a poll came back empty": a poll is also empty while the child is mid-line, and
                    # treating that as caught-up would start recording node results the row already has.
                    run.catch_up = False
                    self._on_caught_up(execution_id)
                # A worker that stays alive for another run says so with a `released` record, last in the file: this run is
                # over for the watcher although the process is not.
                if self._recorder.released(execution_id) or not self._gateway.is_alive(pid):
                    # A final drain: the child writes its outcome record and *then* exits, so everything it said is on disk
                    # by the time liveness says no. A watcher that was mid-batch when that happened (persisting one node
                    # result per CAS is slow on a long graph) would otherwise break without reading the outcome and report a
                    # successful run as "exited without reporting an outcome".
                    run.outcomes += self._recorder.apply(execution_id, tail.poll(), run.catch_up)
                    return
                if execution is None or execution.status.is_terminal:
                    # The stop path owns the outcome now; re-deciding would overwrite a terminal row with a second ending.
                    return
                consecutive_failures = 0
            except Exception:  # noqa: BLE001 -- one bad poll, not the run
                consecutive_failures += 1
                logger.warning("polling graph execution %s failed (%d in a row)", execution_id, consecutive_failures, exc_info=True)
                if consecutive_failures >= self.max_poll_failures:
                    raise
            threading.Event().wait(self._poll_interval)
