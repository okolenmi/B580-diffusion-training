"""SweepExecutionScratch -- remove the scratch of runs that are over.

The rule is state, not age: a run that is queued or running keeps its files (the watcher reads them, and a restarted server
adopts from them); a finished or vanished one's are read by nobody, because its results and outcome are in the row. The one
exception is the log of a run that failed or was stopped: the newest few are kept, so a traceback can be read in full and not
only as the tail the row carries. A row that cannot be read counts as such a run, because unreadable is not absent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..execution_scratch import ExecutionScratch
from ..limits import GRAPH_FAILED_LOG_KEEP
from ..ports.execution_metrics import ExecutionMetrics
from ..ports.graph_execution_repository import GraphExecutionRepository
from ...domain.value_objects import ExecutionId, GraphStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SweepExecutionScratchResult:
    """What was removed, so a caller can say so out loud."""

    runs: int = 0
    files: int = 0
    bytes: int = 0
    kept: int = 0


class SweepExecutionScratch:
    """Delete the scratch of runs that are over, and report what that freed."""

    def __init__(
        self,
        executions: GraphExecutionRepository,
        scratch: ExecutionScratch,
        failed_log_keep: int = GRAPH_FAILED_LOG_KEEP,
        metrics: ExecutionMetrics | None = None,
    ) -> None:
        self._executions = executions
        self._metrics = metrics
        self._scratch = scratch
        self._failed_log_keep = max(0, failed_log_keep)

    @property
    def scratch_dir(self) -> Path:
        return self._scratch.folder

    def execute(self) -> SweepExecutionScratchResult:
        runs = self._scratch.runs()
        # The newest N failures keep their logs. (``[-0:]`` would be all of them, hence the test for 0.)
        failed = sorted(run_id for run_id in runs if self._ends_badly(run_id))
        keep_logs = set(failed[-self._failed_log_keep:]) if self._failed_log_keep else set()
        removed_files = removed_bytes = removed_runs = kept = dropped_logs = 0

        for run_id, paths in sorted(runs.items()):
            if self._is_live(run_id):
                kept += 1
                continue
            self._keep_charts(run_id)
            if run_id in keep_logs:
                paths = [path for path in paths if path != self._scratch.log(run_id)]
            elif run_id in failed:
                dropped_logs += 1
            removed = self._scratch.remove(paths)
            if removed.files:
                removed_runs += 1
                removed_files += removed.files
                removed_bytes += removed.bytes

        self._drop_orphan_charts()
        if removed_files:
            logger.info(
                "removed scratch for %d finished graph execution(s): "
                "%d file(s), %.1f MB", removed_runs, removed_files,
                removed_bytes / 1_000_000,
            )
        if dropped_logs:
            logger.info(
                "removed %d old failed-run log(s) beyond the newest %d",
                dropped_logs, self._failed_log_keep,
            )
        return SweepExecutionScratchResult(
            runs=removed_runs, files=removed_files,
            bytes=removed_bytes, kept=kept,
        )

    def _keep_charts(self, run_id: int) -> None:
        """A finished run's monitor frames outlive its event file: the curves are what is worth keeping from a run."""
        if self._metrics is None:
            return
        try:
            if self._executions.get(ExecutionId(run_id)) is not None:
                self._metrics.archive(run_id)
        except Exception:  # noqa: BLE001 -- losing charts must not stop the sweep
            logger.warning("could not keep the charts of execution %s", run_id, exc_info=True)

    def _drop_orphan_charts(self) -> None:
        """Archives of runs whose row is gone (history deleted, database replaced) are debris like their scratch."""
        if self._metrics is None:
            return
        for run_id in self._metrics.ids():
            try:
                if self._executions.get(ExecutionId(run_id)) is None:
                    self._metrics.remove(run_id)
            except Exception:  # noqa: BLE001 -- unreadable is not absent: keep it
                logger.debug("could not read execution %s to judge its charts", run_id, exc_info=True)

    def _ends_badly(self, run_id: int) -> bool:
        """Whether the run's row says it failed or was stopped. A vanished row says nothing: its files are debris."""
        try:
            record = self._executions.get(ExecutionId(run_id))
        except Exception:  # noqa: BLE001 -- unreadable is not absent
            logger.debug("could not read execution %s for the sweep", run_id, exc_info=True)
            return True
        return record is not None and record.status in (GraphStatus.ERROR, GraphStatus.STOPPED)

    def _is_live(self, run_id: int) -> bool:
        """A row that exists and has not ended. An absent one is not live: nothing can adopt the run or is watching it."""
        execution = self._executions.get(ExecutionId(run_id))
        return execution is not None and not execution.status.is_terminal
