"""What a run's event records turn into: stored node results, progress announcements, republished telemetry, filed peaks."""

from __future__ import annotations

import logging
import math
import threading

from ..domain.events import GraphExecutionProgressed
from ..domain.graph import GraphDefinition, NodeResult
from ..domain.modules import GRAPH_STREAM, node_stream_id, run_stream_id
from ..domain.value_objects import ExecutionId, GraphStatus
from .ports.graph_task_stream import EventKind
from .ports.journal import Journal
from .ports.peak_store import PeakStore
from .event_publisher import EventPublisher
from .lifecycle_writer import ExecutionLifecycleWriter
from .ports.clock import Clock
from .ports.graph_execution_repository import GraphExecutionRepository


logger = logging.getLogger(__name__)


class ExecutionRecorder:
    """Applies the records a watcher reads from a run's event file. Every method contains its own failures: a record that cannot be applied costs that record, never the run's supervision."""

    def __init__(self, *, executions: GraphExecutionRepository, writer: ExecutionLifecycleWriter, events: EventPublisher, clock: Clock,
                 monitor_bus=None, journal: Journal | None = None, peak_store: PeakStore | None = None, max_record_attempts: int = 3) -> None:
        self._executions = executions
        self._writer = writer
        self._events = events
        self._clock = clock
        self._monitor_bus = monitor_bus
        self._journal = journal
        # None only in tests that do not exercise peaks: a run whose peaks are not recorded still runs.
        self._peak_store = peak_store
        # Separate from the poll bound: a failed poll can simply be repeated, a failed *record* cannot (see record_node).
        self._max_record_attempts = max_record_attempts
        # The highest peak each live run reported, filed or dropped when the run ends (see note_peak and settle_peak).
        self._peaks: dict[ExecutionId, float] = {}
        # Runs whose allocator cap the child lowered to what the card really had free.
        self._squeezed: set[ExecutionId] = set()
        self._released: set[ExecutionId] = set()

    def forget(self, execution_id: ExecutionId) -> None:
        self._peaks.pop(execution_id, None)
        self._squeezed.discard(execution_id)
        self._released.discard(execution_id)

    def released(self, execution_id: ExecutionId) -> bool:
        """True once the run's process said it is done writing and stays alive for another run."""
        return execution_id in self._released

    def apply(
        self, execution_id: ExecutionId, events, catch_up: bool
    ) -> list[dict]:
        """Apply one batch of records; return the outcome records in it.

        A batch, rather than a record, because that is what a poll
        returns and because the two calls the watcher makes of it -- the
        steady one and the final drain -- must apply records identically.
        """
        outcomes: list[dict] = []
        for event in events:
            kind = event.kind
            if kind is EventKind.NODE:
                if not catch_up:
                    self.record_node(execution_id, event.payload)
            elif kind is EventKind.MONITOR:
                self.republish_monitor(execution_id, event.payload, catch_up)
            elif kind is EventKind.MEMORY:
                self.note_peak(execution_id, event.payload)
                self.republish_memory(execution_id, event.payload)
            elif kind is EventKind.RELEASED:
                self._released.add(execution_id)
            else:  # OUTCOME
                outcomes.append(event.payload)
        return outcomes

    def record_node(self, execution_id: ExecutionId, payload: dict) -> None:
        """Persist a finished node's result and announce its progress.

        Re-fetches the row on every attempt (the authoritative status lives
        there, not in this thread's memory) and never raises into the
        watcher.

        **Why it retries.** A record that fails to persist is gone, not
        deferred. `tail.poll()` advances its offset as it hands over a
        batch, so by the time a node's result is being written the record
        exists only in this call -- the watcher cannot re-read it and the
        retry above it re-polls an empty tail. So a single "database is
        locked" during a write cost the run that step's result, silently:
        the row still finished, the child's own `outcome` still reported
        the full count, and the two simply disagreed.

        Losing one step of a long run to a locked database is not acceptable, so the write is retried.

        The retry is idempotent rather than blind, because "the write
        failed" does not mean "the row is unchanged": `commit` swaps the row
        and *then* publishes, so a failure in the second half leaves the
        first half done. Re-reading the row and skipping when this node's
        result is already on it is what makes repeating safe -- and the
        event is emitted outside the retry for the same reason.
        """
        node_id = str(payload.get("node_id", ""))
        duration_ms = float(payload.get("duration_ms") or 0.0)
        committed = False
        already_stored = False
        failure: Exception | None = None

        for attempt in range(1, self._max_record_attempts + 1):
            try:
                execution = self._executions.get(execution_id)
                if execution is None or execution.status is not GraphStatus.RUNNING:
                    return  # stopped/deleted mid-run; drop this sample
                if any(r.node_id == node_id for r in execution.results):
                    # Already stored: `commit` is a compare-and-swap *and then* a publish, so it can fail after the
                    # row was updated, and the retry would append a second copy. A node runs once per execution, so a
                    # duplicate node_id is never legitimate and skipping on sight is both the fix and the invariant.
                    already_stored = True
                    break
                execution.record_result(
                    NodeResult(
                        node_id=node_id,
                        ok=bool(payload.get("ok")),
                        outputs=dict(payload.get("outputs") or {}),
                        error=payload.get("error"),
                        duration_ms=duration_ms,
                    ),
                    at=self._clock.now(),
                )
                if not self._writer.commit(execution, expected=GraphStatus.RUNNING):
                    return  # terminal writer won between get and update
                committed = True
                break
            except Exception as exc:  # noqa: BLE001 -- one step, not the run
                failure = exc
                logger.warning(
                    "recording result for node %r (execution %s) failed on "
                    "attempt %d/%d: %s: %s",
                    node_id, execution_id, attempt, self._max_record_attempts,
                    type(exc).__name__, exc,
                )
                if attempt < self._max_record_attempts:
                    threading.Event().wait(min(0.05 * attempt, 0.5))

        if not committed and not already_stored:
            # The one honest thing left: say which result is missing, loudly,
            # rather than leave a short row that looks complete.
            logger.error(
                "giving up on node %r of execution %s after %d attempts; "
                "this run's row will be missing that result (%s: %s)",
                node_id, execution_id, self._max_record_attempts,
                type(failure).__name__ if failure else "unknown",
                failure,
            )
            return

        try:
            self._events.emit(
                GraphExecutionProgressed(
                    execution_id=execution_id,
                    node_id=node_id,
                    ok=bool(payload.get("ok")),
                    duration_ms=duration_ms,
                    occurred_at=self._clock.now(),
                )
            )
        except Exception:  # noqa: BLE001 -- a missed progress ping, not a lost result
            logger.exception(
                "announcing progress for node %r (execution %s) failed; the "
                "result itself is stored", node_id, execution_id,
            )

    def republish_monitor(self, execution_id: ExecutionId, payload: dict, catch_up: bool = False) -> None:
        """Put a child's monitor report onto this server's own bus.

        The child's bus is unreachable -- a per-process deque of asyncio
        queues -- so this is the bridge that makes a dashboard opened
        mid-run work, including its history, because the file the watcher
        replays *is* the history.
        """
        stream, data = str(payload.get("monitor_id", "")), dict(payload.get("data") or {})
        if stream == "warning" and self._journal is not None and data.get("message") and not catch_up:
            self._journal.add("warn", f"run #{execution_id}", str(data["message"]))
        if self._monitor_bus is None:
            return
        try:
            self._monitor_bus.report(stream, data)
            self._monitor_bus.report(run_stream_id(execution_id, stream), data)
        except Exception:  # noqa: BLE001 -- telemetry must not abort the run
            logger.exception("republishing a monitor report failed")

    #: The memory-frame keys the graph-scope memory modules read.
    _MEMORY_FRAME_KEYS = (
        "t", "reserved_mb", "allocated_mb", "peak_mb", "budget_mb", "event", "mb",
    )

    def republish_memory(self, execution_id: ExecutionId, payload: dict) -> None:
        """Put a child's memory frame onto the graph-scope stream.

        This is the data behind the "Device memory" chart a page can show
        (``domain/modules.GRAPH_DISPLAYS``): the same frames the peak
        store already listens to, now also visible live. Guarded like the
        monitor republish -- telemetry never costs the run's supervision.
        """
        if self._monitor_bus is None:
            return
        try:
            frame = {k: payload[k] for k in self._MEMORY_FRAME_KEYS if k in payload}
            self._monitor_bus.report(GRAPH_STREAM, frame)
            self._monitor_bus.report(run_stream_id(execution_id, GRAPH_STREAM), frame)
        except Exception:  # noqa: BLE001 -- telemetry must not abort the run
            logger.exception("republishing a memory frame failed")

    def clear_streams(self, graph: GraphDefinition) -> None:
        """A new run starts with empty widget streams.

        The child's own ``clear`` is a no-op across the process boundary
        (its bus is not this server's), so the run that is *starting* is
        the one place that can honestly say "drop the last run's history":
        otherwise a page opened on the same node ids would draw the new
        run's line over the old one -- the overlay bug MonitorBus.clear
        exists to prevent, here for widget streams.
        """
        if self._monitor_bus is None:
            return
        for stream in (GRAPH_STREAM, *(node_stream_id(n.uid) for n in graph.nodes)):
            try:
                self._monitor_bus.clear(stream)
            except Exception:  # noqa: BLE001 -- a stale chart is not worth a failed launch
                logger.exception("clearing stream %r failed", stream)

    def note_peak(self, execution_id: ExecutionId, payload: dict) -> None:
        """Remember the highest peak a child reports; ``settle_peak`` decides at the end of the run whether it is filed.

        A peak is a statement about what a configuration *needs* only when the run got what it asked for and finished.
        A run that died, or that the child squeezed into the card's real free memory (a foreign program such as ComfyUI
        held the rest), peaked at what it was given, and filing that would cap every later "auto" run at the same
        too-small number. Frames that carry no usable number are ignored: unknown, never zero (a peak of 0 means the
        run never touched the device).
        """
        try:
            peak = float(payload.get("peak_mb") or math.nan)
        except (TypeError, ValueError):
            logger.warning(
                "execution %s: memory record without a usable peak_mb (%r); not noted",
                execution_id, payload.get("peak_mb"),
            )
            return
        if not math.isfinite(peak) or peak <= 0.0:
            return
        if peak > self._peaks.get(execution_id, 0.0):
            self._peaks[execution_id] = peak
        budget, admitted = payload.get("budget_mb"), self._admitted_mb(execution_id)
        if isinstance(budget, (int, float)) and admitted is not None and budget < admitted:
            self._squeezed.add(execution_id)

    def settle_peak(self, execution_id: ExecutionId, how: str) -> None:
        """The run ended (``how``: "finished", "failed" or "stopped"): file its peak when it finished unsqueezed; when it
        failed on a remembered peak, drop that peak. A stopped run says nothing either way.

        Both halves keep "auto" honest. A good run teaches the next one how much to claim; a failure under a claim sized
        by an earlier peak says that peak was not enough (or no longer applies), so the next run measures again, with
        the free-memory recheck, instead of repeating the same cap.
        """
        peak = self._peaks.get(execution_id)
        squeezed = execution_id in self._squeezed
        if self._peak_store is None:
            return
        try:
            execution = self._executions.get(execution_id)
            memory = None if execution is None else execution.memory
            if memory is None or memory.fingerprint_key is None:
                return  # exactly what admission saw: an unknown fingerprint has no configuration to file under
            key = memory.fingerprint_key
            if how == "finished":
                if peak is not None and not squeezed:
                    self._peak_store.record(key, peak)
            elif how == "failed" and memory.demand_source == "observed":
                self._peak_store.forget(key)
        except Exception:  # noqa: BLE001 -- telemetry must not abort the run
            logger.exception("settling the peak of execution %s failed", execution_id)

    def _admitted_mb(self, execution_id: ExecutionId) -> float | None:
        """The allocator MB the run was admitted with, which is the child's budget until it lowers it."""
        execution = self._executions.get(execution_id)
        memory = None if execution is None else execution.memory
        return None if memory is None else memory.demand_mb
