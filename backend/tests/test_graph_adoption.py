"""Adoption: a graph run that outlived the server that started it.

WP-22 moved execution into a child process, and a child in its own
session does not die with its parent. That is the entire reason
isolation is worth having -- a device fault or an OOM kill takes the run
down instead of the server -- but it has a second consequence that has
to be handled rather than discovered: a server restart is no longer the
end of a run that is still going.

These tests are the restart. They are built around the real pieces rather
than a mock of them, because the thing being tested is the *handover*:

* the gateway's pid discovery reads live ``/proc``, so the child found
  is the one actually running, not a recorded number;
* the supervisor's replay reads the real event file the child is
  appending to, so a torn line or a mid-write offset is exercised for
  real rather than simulated.

What is faked is the database: the interesting assertions are about which
records the watcher chose to apply, and an in-memory recorder shows that
directly where a row would only show its consequences. The row's own CAS
is already covered by test_graph_execution.py.

Run directly: python backend/tests/test_graph_adoption.py
"""

from __future__ import annotations

import datetime
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.event_publisher import EventPublisher
from backend.application.graph_supervisor import GraphExecutionSupervisor
from backend.application.ports.execution_launcher import ExecutionLauncher
from backend.application.ports.graph_task_gateway import (
    GraphTaskGateway,
    GraphTaskLaunch,
)
from backend.domain.graph import GraphDefinition, NodeSpec
from graph.document import GraphDoc
from backend.domain.value_objects import ExecutionId, GraphStatus
from backend.infrastructure.graph_run.graph_event_stream import (
    EventKind,
    ExecutionEventTail,
    ExecutionEventWriter,
)
from backend.infrastructure.graph_run.graph_task_gateway import SubprocessGraphTaskGateway
from backend.tests.support import (
    FakeClock,
    ThisInterpreterLayout,
    RecordingEventBus,
    check,
    run_tests_concurrently,
    use_temporary_comfy_dir,
    wait_until,
)

# One test in this file spawns a real child, which resolves a ComfyUI
# path in its own process. Without a directory to resolve, that test
# dies with "Cannot find ComfyUI directory" on a checkout with no
# COMFY_DIR -- a fresh clone, or a CI runner. See
# support.use_temporary_comfy_dir.
COMFY = use_temporary_comfy_dir(prefix="backend-graph-adopt-comfy-")

REPO_ROOT = Path(__file__).resolve().parents[2]
TMP = Path(tempfile.mkdtemp(prefix="backend-graph-adopt-"))

#: Generous, because a child costs ~2s of startup and these tests are
#: about a handover rather than about latency.
WAIT = 90.0


# --------------------------------------------------------------------------
# Doubles
# --------------------------------------------------------------------------

class RecordingGateway(GraphTaskGateway):
    """A gateway whose children are dicts of records the test wrote.

    Lets the replay semantics be asserted directly -- which record kinds
    the watcher applied, in which order -- instead of inferred from a
    row's final state. Also the only way to produce a file the test
    controls the timing of, which is what makes "the replay window closed
    before the live records arrived" testable at all.
    """

    def __init__(self, event_path: Path, *, alive: bool = True) -> None:
        self.event_path = event_path
        self.alive = alive
        self.stopped: list[int] = []
        self.killed: list[int] = []
        self.found: int | None = None
        #: Two children claiming one execution id. `find_running`
        #: refuses to pick between them; both are still running, which
        #: is what `find_running_all` is for.
        self.found_many: list[int] = []

    def spawn(self, launch: GraphTaskLaunch) -> int:
        raise AssertionError("adoption tests never spawn")

    def request_stop(self, pid: int) -> None:
        self.stopped.append(pid)

    def kill(self, pid: int) -> None:
        self.killed.append(pid)

    def is_alive(self, pid: int) -> bool:
        return self.alive

    def find_running_all(self, execution_id: ExecutionId) -> list[int]:
        # What the test declared: `found` is the one child, `found_many`
        # the "two children claim it" case that `find_running` collapses.
        if self.found_many:
            return list(self.found_many)
        return [self.found] if self.found is not None else []

    def find_running(self, execution_id: ExecutionId) -> int | None:
        matches = self.find_running_all(execution_id)
        return matches[0] if len(matches) == 1 else None

    def write(self, *records: dict) -> None:
        """Append records as the fake child would.

        Goes through the real writer, so the bytes on disk are the bytes a
        child would have written -- sanitisation, allow_nan and all. A
        double that hand-rolled its JSON would be testing a format nothing
        produces.
        """
        writer = ExecutionEventWriter(self.event_path)
        for record in records:
            writer.node(record) if record["kind"] == "node" else (
                writer.monitor(record["monitor_id"], record["data"])
                if record["kind"] == "monitor"
                else writer.outcome(error=record["error"],
                                    results_count=record["results_count"])
            )
        writer.close()


class RecordingWriter:
    """A lifecycle writer that records commits instead of writing rows.

    Records the *node* each commit carries, not just the execution id: the
    assertion this exists for is about which node results reached the row,
    and an id alone cannot tell "recorded node c" from "recorded c again".
    """

    def __init__(self) -> None:
        self.committed: list[str] = []
        self.failed: list[tuple] = []

    def commit(self, execution, expected=None) -> bool:
        recorded = getattr(execution, "results", ())
        newest = recorded[-1].node_id if recorded else None
        if newest is not None:
            self.committed.append(newest)
        return True

    def fail_if_unfinished(self, execution, error: str) -> bool:
        self.failed.append((execution.id, error))
        return True


class StubExecutions:
    """The one row an adoption watcher reads.

    The watcher re-reads the row on every poll because the row's status is
    the authority on whether the run is still live -- so a double that
    returned nothing would make the watcher conclude the row had gone
    terminal and exit, and every assertion here would be about a watcher
    that had already stopped watching. One real ``GraphExecution`` in
    ``running``, and the re-read is honest.
    """

    def __init__(self, execution_id: int = 1, *, graph: GraphDefinition | None = None) -> None:
        from backend.domain.entities.graph_execution import GraphExecution

        self._execution = GraphExecution.create(graph=graph or GraphDefinition(), created_at=_NOW)
        self._execution.assign_id(ExecutionId(execution_id))
        self._execution.mark_running(at=_NOW)

    def get(self, execution_id):
        return self._execution if execution_id == self._execution.id else None


_NOW = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


class RunningExecutions(ExecutionLauncher):
    """Launcher that keeps runs alive forever, so the watcher is the only
    thing that ends them. The watcher exits when the row goes terminal,
    which is what stops the test from hanging."""

    def __init__(self) -> None:
        self._terminal: set = set()

    def launch(self, execution_id, graph) -> None:
        raise AssertionError("adoption tests never launch")

    def cancel(self, execution_id) -> None:
        raise AssertionError("adoption tests never cancel")

    def adopt(self, execution_id):
        return None

    def recorded_outcome(self, execution_id):
        return None

    def has_running_child(self, execution_id) -> bool:
        # This launcher is a stand-in for the supervisor's watcher, not a
        # process table, so it has no children to find -- the runs it
        # represents live in a thread here and cannot outlive the server.
        return False

    def go_terminal(self, execution_id) -> None:
        self._terminal.add(execution_id)


def _supervisor(gateway, monitor_bus=None, poll: float = 0.02,
                writer=None, executions=None, scratch_dir=None,
                stop_grace: float = 0.5) -> GraphExecutionSupervisor:
    return GraphExecutionSupervisor(
        executions=executions if executions is not None else StubExecutions(),
        writer=writer if writer is not None else RecordingWriter(),
        gateway=gateway,
        events=EventPublisher(events=RecordingEventBus()),
        clock=FakeClock(),
        monitor_bus=monitor_bus,
        scratch_dir=scratch_dir if scratch_dir is not None else TMP,
        make_tail=ExecutionEventTail,
        poll_interval=poll,
        stop_grace=stop_grace,
    )


def _wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class CollectingBus:
    """Monitor bus that keeps every report, so history can be asserted."""

    def __init__(self) -> None:
        self.reports: list[tuple[str, dict]] = []
        self.cleared: list[str] = []
        self._lock = threading.Lock()

    def report(self, monitor_id: str, data: dict) -> None:
        with self._lock:
            self.reports.append((monitor_id, data))

    def clear(self, monitor_id: str) -> None:
        self.cleared.append(monitor_id)

    def ids(self) -> list[str]:
        with self._lock:
            return [monitor_id for monitor_id, _ in self.reports]


# --------------------------------------------------------------------------
# The replay boundary
# --------------------------------------------------------------------------

def test_replay_skips_node_results_but_keeps_monitor_history() -> None:
    print("\n== adoption: node results are not recorded twice, history is kept ==")
    bus = CollectingBus()
    # The writer and repository are handed in rather than swapped in
    # afterwards: the assertion is about which records the watcher chose
    # to apply *across the whole run*, so a double installed after
    # adoption would only ever see the live half -- and the double-count
    # bug this test exists to catch is entirely in the replayed half.
    writer = RecordingWriter()
    executions = StubExecutions()
    supervisor = _supervisor(RecordingGateway(TMP / "unused.jsonl"),
                             monitor_bus=bus, writer=writer, executions=executions)
    supervisor._gateway.found = 4242
    gateway = supervisor._gateway

    # The gateway writes where the supervisor *looks*, not where the test
    # picked: adoption resolves the event file from the execution id, so a
    # test that invented its own path would exercise a lookup that finds
    # nothing -- silently, and with the same result as adoption working.
    path = supervisor._paths_for(ExecutionId(1))["events"]
    gateway.event_path = path

    # Two nodes and two reports already written -- the span the new
    # server missed.
    gateway.write(
        {"kind": "node", "node_id": "a", "ok": True, "outputs": {}, "error": None,
         "duration_ms": 1.0},
        {"kind": "monitor", "monitor_id": "m1", "data": {"step": 1}},
        {"kind": "node", "node_id": "b", "ok": True, "outputs": {}, "error": None,
         "duration_ms": 1.0},
        {"kind": "monitor", "monitor_id": "m1", "data": {"step": 2}},
    )
    check(supervisor.adopt(ExecutionId(1)) == 4242,
          "the run is adopted by the pid the gateway found")

    check(_wait_for(lambda: len(bus.reports) == 4),
          f"both missed reports are republished, each on the shared and the run's own stream (got {bus.reports})")
    check(bus.ids() == ["m1", "run:1:m1", "m1", "run:1:m1"], "under the monitor id the child used, and its per-run form")

    # The replay is over once the *watcher's own* tail has consumed
    # everything. Watching a second tail for it would be a different
    # reader: its offset starts at zero, so it is never caught up on a
    # file that has records, and the wait would spin until it timed out
    # rather than reporting the bug it was meant to detect.
    check(_wait_for(lambda: supervisor._replayed(ExecutionId(1))),
          "the replay window closed on a file the child is done with")
    gateway.write(
        {"kind": "node", "node_id": "c", "ok": True, "outputs": {}, "error": None,
         "duration_ms": 1.0},
        {"kind": "outcome", "error": None, "results_count": 3},
    )
    # Waited on the *live* record specifically, not on "some commit":
    # waiting on the first commit would be satisfied by the very bug this
    # is checking for, since a replay that wrongly records the two
    # historical nodes commits them first and immediately.
    check(_wait_for(lambda: "c" in writer.committed),
          f"the live node result reached the row (got {writer.committed})")

    check(
        writer.committed == ["c"],
        f"and only the live one: the two replayed results were not recorded "
        f"again, which would leave the row with three results for a graph "
        f"the domain says has two (got {writer.committed})",
    )
    check(len(bus.reports) == 4,
          f"while the monitor history the run missed is still there "
          f"(got {bus.reports})")
    check(gateway.killed == [],
          f"nothing was killed: the run was adopted, not restarted "
          f"(got {gateway.killed})")


def test_a_live_child_is_found_by_argv_not_by_a_stored_pid() -> None:
    print("\n== adoption: the child is found by what its argv says it is ==")
    # Spawned for real. The point is that discovery reads the live system:
    # a pid kept in a row is a claim about the past, and read after a
    # reboot it names whatever process the number was recycled to.
    graph = TMP / "adopt_graph.json"
    graph.write_text(
        '{"format": 1, "nodes": [{"id": "a", "class_name": "FloatConstantNode",'
        ' "params": {"value": 1.0}}], "edges": []}',
        encoding="utf-8",
    )
    gateway = SubprocessGraphTaskGateway(ThisInterpreterLayout(REPO_ROOT))
    pid = gateway.spawn(
        GraphTaskLaunch(
            execution_id=ExecutionId(77),
            graph_path=graph,
            event_path=TMP / "adopt_real.events.jsonl",
            log_path=TMP / "adopt_real.log",
        )
    )
    try:
        check(gateway.find_running(ExecutionId(77)) == pid,
              f"the running child is found for its execution id (got {pid})")
        check(gateway.find_running(ExecutionId(78)) is None,
              "and a different id finds nothing, rather than the nearest "
              "match -- the substring trap that would adopt another run's "
              "history into this row")
    finally:
        gateway.kill(pid)
        wait_until(lambda: not gateway.is_alive(pid), timeout=30.0)

    check(gateway.find_running(ExecutionId(77)) is None,
          "once it is gone there is nothing to adopt")


def test_a_real_child_that_cannot_be_adopted_is_still_reported_running() -> None:
    print("\n== adoption: refusing to adopt is not the same as being gone ==")
    # Spawned for real, and the event file removed underneath it, which is
    # the reachable way to get here: a sweep that cleans scratch, or a
    # layout change between the run and the restart, leaves a live child
    # whose output has no reader.
    #
    # This is the check that separates two questions the code was answering
    # with one. `adopt` answers "can the new server watch it" -> no, and
    # refuses to kill it, deliberately (the test above). `has_running_child`
    # answers "is it still there" -> yes. Before it existed, a caller read
    # the first answer as the second, failed the row, and released the
    # single-active check while a real process held the card.
    scratch = TMP / "orphan_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    graph = scratch / "orphan_graph.json"
    graph.write_text(
        '{"format": 1, "nodes": [{"id": "a", "class_name": "FloatConstantNode",'
        ' "params": {"value": 1.0}}], "edges": []}',
        encoding="utf-8",
    )
    gateway = SubprocessGraphTaskGateway(ThisInterpreterLayout(REPO_ROOT))
    pid = gateway.spawn(
        GraphTaskLaunch(
            execution_id=ExecutionId(88),
            graph_path=graph,
            # The name `_paths_for` will look for, so the deletion below is
            # the real thing and not a mismatch that passes for one.
            event_path=scratch / "88.events.jsonl",
            log_path=scratch / "88.log",
        )
    )
    try:
        supervisor = _supervisor(gateway, scratch_dir=scratch)
        check(supervisor.has_running_child(ExecutionId(88)),
              "a real spawned child is reported as still running")

        (scratch / "88.events.jsonl").unlink(missing_ok=True)
        check(gateway.is_alive(pid),
              "fixture: it is alive with its output deleted")
        check(supervisor.adopt(ExecutionId(88)) is None,
              "and still not adoptable -- nothing would read its records")
        check(
            supervisor.has_running_child(ExecutionId(88)),
            "but still reported as running, which is the whole point: "
            "'I will not adopt it' and 'it is gone' are different answers "
            "and the reconciler needs the second one to avoid failing the "
            "row and releasing the single-active check",
        )
        check(not supervisor.has_running_child(ExecutionId(89)),
              "and a different execution id finds nothing, so this is the "
              "child's own argv rather than 'anything of ours is alive'")
    finally:
        gateway.kill(pid)
        wait_until(lambda: not gateway.is_alive(pid), timeout=30.0)

    check(not supervisor.has_running_child(ExecutionId(88)),
          "once it is gone, it is reported gone -- so leaving a row alone is "
          "a pause that the next sweep settles, not a permanent orphan")


def test_a_run_with_no_event_file_is_not_adopted() -> None:
    print("\n== adoption: a live child whose output goes nowhere is debris ==")
    gateway = RecordingGateway(TMP / "never-written.events.jsonl")
    gateway.found = 555
    supervisor = _supervisor(gateway)
    check(supervisor.adopt(ExecutionId(2)) is None,
          "adoption refuses a run the new server could not observe")
    check(gateway.killed == [],
          f"and does not kill it either: the supervisor is not the owner of "
          f"a process it did not start, and a user can still find it in "
          f"`ps` (got {gateway.killed})")


def test_an_in_process_run_is_never_adoptable() -> None:
    print("\n== adoption: a thread run cannot outlive the server, and says so ==")
    from backend.infrastructure.graph_run.graph_task_gateway import InProcessGraphTaskGateway

    check(InProcessGraphTaskGateway().find_running(ExecutionId(3)) is None,
          "the in-process gateway reports nothing to adopt, which is the "
          "honest answer rather than a limitation")


def test_adoption_counts_are_reported_separately() -> None:
    print("\n== reconcile: adopted and failed are counted apart ==")
    from backend.application.dto import ReconcileResult

    # One type for both reconcilers, and the dataset one adopts nothing --
    # so the field has to default or that call site changes for no reason.
    check(ReconcileResult(cleaned=3).adopted == 0,
          "the dataset reconciler's single-argument construction still "
          "works, and reports nothing adopted")
    check(ReconcileResult(cleaned=2, adopted=1) == ReconcileResult(cleaned=2, adopted=1),
          "and a graph reconcile can report both counts at once")
    check(ReconcileResult(cleaned=0, adopted=5).cleaned == 0,
          "counting them together would hide how much was thrown away, so "
          "they are separate fields rather than one")


def test_the_default_is_the_child() -> None:
    print("\n== the default is isolation, and stays that way ==")
    from backend.config import (
        DEFAULT_GRAPH_EXECUTION_MODE,
        GRAPH_EXECUTION_CHILD,
        Settings,
    )

    # Pinned because the default was deliberately left on the old path
    # while the new one was being built, and flipping it was the last
    # step rather than the first. A later edit that moved it back would
    # otherwise pass every test in the suite: the tests build their own
    # gateway explicitly, so the default is the one thing they never
    # exercise.
    check(DEFAULT_GRAPH_EXECUTION_MODE == GRAPH_EXECUTION_CHILD,
          f"the named default is the child gateway (got {DEFAULT_GRAPH_EXECUTION_MODE!r})")
    check(Settings.load({}).graph_execution_mode == GRAPH_EXECUTION_CHILD,
          "and an unset environment gets it")
    check(Settings(project_root=Path(".")).graph_execution_mode == GRAPH_EXECUTION_CHILD,
          "and so does a constructed Settings, whose field default and the "
          "env default are separate paths that could disagree")

    # The rollback has to keep working, or "flip it back" is not a plan.
    check(
        Settings.load({"BACKEND_GRAPH_EXECUTION": "inprocess"}).graph_execution_mode
        == "inprocess",
        "and the rollback still overrides it",
    )


def test_memory_mb_settings_from_env() -> None:
    print("\n== memory MB settings (ADR 0005 constants) ==")
    from backend.application.memory_ledger import (
        DEFAULT_FOREIGN_RESERVE_MB,
        DEFAULT_PROCESS_OVERHEAD_MB,
    )
    from backend.config import Settings

    plain = Settings.load({})
    check(
        plain.memory_foreign_reserve_mb == DEFAULT_FOREIGN_RESERVE_MB
        and plain.memory_process_overhead_mb == DEFAULT_PROCESS_OVERHEAD_MB,
        "unset environment gets the measured ADR defaults",
    )
    pinned = Settings.load({
        "BACKEND_MEMORY_FOREIGN_RESERVE_MB": "2048",
        "BACKEND_MEMORY_PROCESS_OVERHEAD_MB": "768.5",
    })
    check(
        pinned.memory_foreign_reserve_mb == 2048.0
        and pinned.memory_process_overhead_mb == 768.5,
        "and both constants pin from the environment",
    )
    garbage = Settings.load({"BACKEND_MEMORY_FOREIGN_RESERVE_MB": "lots"})
    check(
        garbage.memory_foreign_reserve_mb == DEFAULT_FOREIGN_RESERVE_MB,
        "garbage falls back to the default, not to a crash",
    )
    negative = Settings.load({"BACKEND_MEMORY_FOREIGN_RESERVE_MB": "-1"})
    check(
        negative.memory_foreign_reserve_mb == DEFAULT_FOREIGN_RESERVE_MB,
        "a negative reserve falls back -- it would admit past the card",
    )


def test_a_run_that_finishes_while_the_watcher_is_busy_is_not_a_crash() -> None:
    print("\n== the outcome arrives after the last poll, not before it ==")
    # Found live, not thought of: a 3000-node graph whose child finished
    # and exited while the watcher was still persisting the batch it had
    # already read. The event file ended with a clean outcome; the row
    # said "exited without reporting an outcome (crashed, or a device
    # fault killed it)".
    #
    # The ordering is reproduced rather than raced for: the fake child
    # writes the rest of its records at the moment the watcher asks
    # whether it is still alive, which is precisely when a real child
    # that is faster than the watcher does it -- it finishes writing and
    # exits between the watcher's poll and its liveness check.
    gateway = _LateFinishingGateway(TMP / "unused.jsonl")
    executions = StubExecutions(9, graph=_graph_of(800))
    supervisor = _supervisor(gateway, executions=executions)
    gateway.found = 7777
    # Where the supervisor looks, not where the test picked: adoption
    # resolves the event file from the execution id, so a fake writing to
    # a path of its own choosing would find nothing and fail for a reason
    # that has nothing to do with the bug.
    gateway.event_path = supervisor._paths_for(ExecutionId(9))["events"]

    # The part the watcher reads first: half the graph, no outcome.
    gateway.write(
        *(
            {"kind": "node", "node_id": f"n{i}", "ok": True, "outputs": {},
             "error": None, "duration_ms": 1.0}
            for i in range(400)
        )
    )

    check(supervisor.adopt(ExecutionId(9)) == 7777, "the run is adopted")
    check(
        _wait_for(lambda: gateway.finished),
        f"the child finished and exited (got finished={gateway.finished})",
    )
    check(
        _wait_for(lambda: executions.get(ExecutionId(9)).status.is_terminal),
        f"the watcher finalised the row (got "
        f"{executions.get(ExecutionId(9)).status})",
    )
    final = executions.get(ExecutionId(9))
    check(
        final.status is GraphStatus.FINISHED,
        "as **finished**, read from the outcome record the child wrote -- "
        "before this was fixed the row said the process crashed, which is "
        f"how a successful run gets reported as a hardware fault "
        f"(got {final.status}: {final.error})",
    )
    check(
        final.results[-1].node_id == "n799",
        "and every node result is on the row, including the 400 the "
        f"watcher had not read when liveness said no (got "
        f"{len(final.results)} results, last {final.results[-1].node_id})",
    )


def _graph_of(node_count: int) -> GraphDefinition:
    """A graph with ``node_count`` distinct nodes, for the domain's own rule.

    The entity refuses to load a row carrying more results than the graph
    has nodes, so a stub whose graph was empty would be asserting against
    a row that cannot exist.
    """
    return GraphDefinition(GraphDoc(nodes=tuple(
        NodeSpec(uid=f"n_{i:06d}", class_name="FloatConstantNode") for i in range(node_count)
    )))


class _LateFinishingGateway(RecordingGateway):
    """Writes the rest of its records when asked whether it is alive."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.finished = False
        self._rest = [
            {"kind": "node", "node_id": f"n{i}", "ok": True, "outputs": {},
             "error": None, "duration_ms": 1.0}
            for i in range(400, 800)
        ] + [{"kind": "outcome", "error": None, "results_count": 800}]

    def is_alive(self, pid: int) -> bool:
        if self.finished:
            return False
        self.write(*self._rest)
        self.finished = True
        return False  # it exited as it finished writing


def test_a_new_run_does_not_inherit_the_last_one_s_records() -> None:
    print("\n== execution 1 today is not execution 1 yesterday's file ==")
    # Observed live: deleting backend.db restarts row ids at 1, so a new
    # execution 1 lands on the previous execution 1's event file. Records
    # are appended, so the new run inherited 3000 stale node records; the
    # watcher read 6000 results for a 3000-node graph, which the domain
    # refuses to load, and the row was stuck running forever with every
    # read and write of it raising.
    scratch = TMP / "reused-id"
    scratch.mkdir(parents=True, exist_ok=True)
    events = scratch / "execution_1.events.jsonl"

    stale = ExecutionEventWriter(events)
    stale.node({"node_id": "n0", "ok": True, "outputs": {}, "error": None,
                "duration_ms": 1.0})
    stale.outcome(error="a previous run's ending", results_count=1)
    stale.close()
    check(events.stat().st_size > 0, "the previous run left records behind")

    written: list[int] = []

    class _Recording(RecordingGateway):
        """Writes one record at spawn, the way a child would."""

        def spawn(self, launch):
            writer = ExecutionEventWriter(self.event_path)
            writer.node({"node_id": "fresh", "ok": True, "outputs": {},
                         "error": None, "duration_ms": 1.0})
            writer.outcome(error=None, results_count=1)
            writer.close()
            written.append(1)
            return 1

    gateway = _Recording(events)
    supervisor = _supervisor(gateway)
    supervisor._paths_for = lambda execution_id: {
        "graph": scratch / "execution_1.graph.json",
        "events": events,
        "log": scratch / "execution_1.log",
    }
    # Written where launch says it will be, so the assertion is about the
    # real path rather than about a path the test substituted afterwards.
    scratch.joinpath("execution_1.graph.json").write_text("{}", encoding="utf-8")

    written_now: list[str] = []
    original_spawn = gateway.spawn

    def spawn_capturing(launch):
        pid = original_spawn(launch)
        written_now.append(launch.event_path.name)
        return pid

    gateway.spawn = spawn_capturing  # type: ignore[method-assign]
    supervisor.launch(ExecutionId(1), _graph_of(1))

    check(written_now == ["execution_1.events.jsonl"],
          f"the child was told where to write (got {written_now})")
    check(
        [e.payload.get("node_id")
         for e in ExecutionEventTail(events).poll()
         if e.kind is EventKind.NODE] == ["fresh"],
        "and the only node record in the file is this run's -- not the "
        "previous run's, which would be read as this graph's own results",
    )


def test_one_failed_poll_does_not_cost_a_run_its_supervisor() -> None:
    """A transient poll failure must be ridden out, not fatal.

    Round-3 finding N3-01. The watcher re-reads the row on every poll, and
    that read was not guarded individually, so one "database is locked"
    landed in the loop's outer handler -- which then finalised the row as a
    dead process while the child carried on. Nothing stopped the child, and
    a terminal row releases the single-active check, so the next start put
    a second trainer on the same card.
    """
    # A private scratch dir, because the supervisor derives the event-file
    # path from `scratch_dir` and not from the gateway: point it at the
    # shared TMP and the watcher reads whatever another concurrently-running
    # test left in `execution_1.events.jsonl`. Which is exactly what
    # happened while writing this, and it produced a green run that was
    # asserting nothing.
    scratch = Path(tempfile.mkdtemp(prefix="adopt-transient-"))
    events = scratch / "execution_1.events.jsonl"
    events.write_text("")
    gw = RecordingGateway(events, alive=True)
    gw.found = 4242

    executions = StubExecutions()
    reads = {"n": 0}
    original_get = executions.get

    def flaky(execution_id):
        reads["n"] += 1
        if reads["n"] == 3:
            raise RuntimeError("database is locked")   # once, then fine
        return original_get(execution_id)

    executions.get = flaky

    sup = _supervisor(gw, executions=executions, poll=0.02, scratch_dir=scratch)
    check(sup.adopt(1) == 4242, "adopted the live child")

    # Let the watcher's first poll happen on an *empty* file, so the replay
    # window closes before the record below is written.
    #
    # Without this the test is a coin flip on a loaded machine, and it lost
    # one gate run in ten. Adoption deliberately skips node records already
    # in the file when it first sees them -- on a restart those were
    # persisted by the previous process, and re-recording them would
    # double-count. So a record written before that first poll is treated as
    # pre-adoption history and correctly discarded, and this test, which is
    # about riding out a transient error rather than about adoption, saw
    # "0 results" and called it a lost write.
    time.sleep(0.3)

    # A node record arrives and must still be persisted: proof the watcher
    # survived, rather than merely that the row has not moved yet.
    gw.write({"kind": "node", "node_id": "a", "ok": True,
              "outputs": {"value": 1.0}, "error": None, "duration_ms": 1.0})
    check(_wait_for(lambda: len(executions._execution.results) == 1),
          f"the node result was persisted across the failed poll "
          f"(got {len(executions._execution.results)})")
    check(executions._execution.status.value == "running",
          f"and the row is still running, not written off "
          f"(got {executions._execution.status.value})")
    check(gw.stopped == [] and gw.killed == [],
          f"nothing was signalled: a healthy run is not stopped "
          f"(stop={gw.stopped}, kill={gw.killed})")


def test_a_watcher_that_cannot_continue_stops_the_child_it_was_watching() -> None:
    """...but a *persistent* failure must not leave a run unobserved.

    The other half of N3-01, and the reason the retry is bounded rather
    than infinite: when the watcher really cannot continue, the invariant
    is that a row is never terminal while its child is alive. So it asks
    the child to stop, escalates, and says what actually happened --
    instead of reporting a crash that did not occur and leaving a process
    holding the card with nobody able to stop it through the API.
    """
    scratch = Path(tempfile.mkdtemp(prefix="adopt-persistent-"))
    events = scratch / "execution_1.events.jsonl"
    events.write_text("")
    gw = RecordingGateway(events, alive=True)
    gw.found = 4343

    executions = StubExecutions()

    # The *liveness* check is what breaks, not the repository. That is the
    # realistic shape: the watcher cannot tell whether its child is alive,
    # so it must not assume either -- and the row is still writable, so it
    # can be finalised honestly once the child has been stopped. (Making
    # `executions.get` fail instead would leave the row unfinalisable, which
    # is a different problem and not the one under test.)
    def liveness_fails(pid):
        raise RuntimeError("cannot read /proc")

    gw.is_alive = liveness_fails

    sup = _supervisor(gw, executions=executions, poll=0.01, stop_grace=0.05,
                      scratch_dir=scratch)
    sup._watcher.max_poll_failures = 2
    check(sup.adopt(1) == 4343, "adopted the live child")

    finalised = _wait_for(lambda: executions._execution.status.is_terminal)
    check(finalised,
          "the row was finalised rather than left blocking the next start "
          f"(status {executions._execution.status.value})")
    check(gw.stopped == [4343],
          f"the child was asked to stop (stop={gw.stopped})")
    check(gw.killed == [4343],
          f"and killed when it did not (kill={gw.killed})")
    error = executions._execution.error or ""
    check("supervision of this run failed" in error,
          f"the row says supervision failed, not that the process crashed "
          f"(got {error!r})")
    check("crashed, or a device fault" not in error,
          "and does not claim a crash that did not happen")


def test_a_failed_read_does_not_swallow_the_records_it_arrived_with() -> None:
    """A poll cycle that fails must not cost the run the batch in hand.

    The other half of round-3 N3-01, and the reason a lost result is
    permanent rather than deferred. `tail.poll()` advances its offset as it
    hands a batch over, so from that moment the batch lives only in the
    caller's frame, and the loop-level retry re-polls an empty tail.

    What stops that from mattering is that every path inside `_apply` is
    guarded per record: `_record_node` retries its own write and
    `_republish_monitor` swallows its failure, so a cycle that fails part
    way has still recorded everything before the failure.

    This test pins the *outcome* rather than the mechanism, because the
    mechanism is not one place: which call the injected failure lands on is
    not fixed -- the loop's row read, or one of the reads inside
    `_record_node` -- and both are worth covering. So the assertion is that
    every node written is on the row, which holds either way. (An earlier
    version of this claimed a reordering of the poll cycle fixed a measured
    4-of-40 loss. It did not: with `_record_node` retrying its own write,
    moving the row read changes nothing, so the reordering was reverted and
    this comment is what is left of the claim.)
    """
    scratch = Path(tempfile.mkdtemp(prefix="adopt-batch-"))
    events = scratch / "execution_1.events.jsonl"
    events.write_text("")
    gw = RecordingGateway(events, alive=True)
    gw.found = 4545

    executions = StubExecutions()
    armed = {"yes": False, "fired": False}
    original_get = executions.get

    def get(execution_id):
        # Fires once, on the first read that happens after the batch is on
        # disk -- which is the read at the top of the poll cycle.
        if armed["yes"] and not armed["fired"] and events.stat().st_size > 0:
            armed["fired"] = True
            armed["yes"] = False
            raise RuntimeError("database is locked")
        return original_get(execution_id)

    executions.get = get

    sup = _supervisor(gw, executions=executions, poll=0.01, scratch_dir=scratch)
    check(sup.adopt(1) == 4545, "adopted the live child")
    # Let the replay window close on an empty file, so the batch below is
    # this watcher's to record rather than pre-adoption history.
    time.sleep(0.3)

    batch = [
        {"kind": "node", "node_id": f"m{i}", "ok": True, "outputs": {},
         "error": None, "duration_ms": 1.0}
        for i in range(6)
    ]
    armed["yes"] = True
    gw.write(*batch)
    check(_wait_for(lambda: len(executions._execution.results) >= len(batch)),
          f"the batch was recorded despite the failure "
          f"({len(executions._execution.results)} of {len(batch)})")
    check(armed["fired"], "and the failure really did fire during the read")

    recorded = {r.node_id for r in executions._execution.results}
    missing = [r["node_id"] for r in batch if r["node_id"] not in recorded]
    check(not missing,
          f"every node that reached the watcher is on the row, so a failed "
          f"read cost nothing (missing {missing})")
    check(executions._execution.status is GraphStatus.RUNNING,
          "and the run is still being supervised")


def main() -> None:
    tests = [
        test_replay_skips_node_results_but_keeps_monitor_history,
        test_a_live_child_is_found_by_argv_not_by_a_stored_pid,
        test_a_real_child_that_cannot_be_adopted_is_still_reported_running,
        test_a_run_with_no_event_file_is_not_adopted,
        test_an_in_process_run_is_never_adoptable,
        test_adoption_counts_are_reported_separately,
        test_the_default_is_the_child,
        test_memory_mb_settings_from_env,
        test_a_run_that_finishes_while_the_watcher_is_busy_is_not_a_crash,
        test_a_new_run_does_not_inherit_the_last_one_s_records,
        test_one_failed_poll_does_not_cost_a_run_its_supervisor,
        test_a_failed_read_does_not_swallow_the_records_it_arrived_with,
        test_a_watcher_that_cannot_continue_stops_the_child_it_was_watching,
    ]
    run_tests_concurrently(tests)


if __name__ == "__main__":
    main()
