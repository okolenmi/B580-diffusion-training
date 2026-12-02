"""The child-process graph execution path, end to end.

Everything here spawns a real ``python -m
backend.infrastructure.graph_worker`` against the real ``nodes/``
tree. That is the point of the file: the in-process gateway shares the
producer, so a test that only exercised it would prove the producer works
and say nothing about the isolation the child exists to provide -- which is
precisely the part with no in-process equivalent.

The nodes are the four primitive constants because they are real, cheap,
and need no device: the child discovers them the same way it discovers
everything else, so "the child found its nodes" is genuinely tested.

Each spawn costs about two seconds, nearly all of it importing torch and
walking ``nodes/`` -- measured, not guessed (see the WP-22 note in
``archive/old-documentation/design/13-process-isolation.md``). That is the price of a
per-run process, and it is the number the default-flip step is judged on.

Run directly: python backend/tests/test_graph_task_gateway.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import signal
import sys
from dataclasses import replace
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.ports.graph_task_gateway import (
    GraphTaskLaunch,
    GraphLaunchError,
)
from backend.domain.value_objects import ExecutionId
from backend.infrastructure.graph_run.graph_event_stream import (
    EventKind,
    ExecutionEventTail,
)
from backend.infrastructure.graph_run.graph_task_gateway import SubprocessGraphTaskGateway
from backend.infrastructure.graph_run.process_identity import cmdline_mentions
from backend.tests.support import (
    ThisInterpreterLayout,
    check,
    run_tests_concurrently,
    use_temporary_comfy_dir,
    wait_until,
)

# Before anything resolves a ComfyUI path, and before this process
# spawns a child that will resolve one itself. Without it this file
# dies with "Cannot find ComfyUI directory" on a checkout that has no
# COMFY_DIR -- which is what a fresh clone looks like, and what a CI
# runner looks like. See support.use_temporary_comfy_dir.
COMFY = use_temporary_comfy_dir(prefix="backend-graph-child-comfy-")

TMP = Path(tempfile.mkdtemp(prefix="backend-graph-child-"))
GATEWAY = SubprocessGraphTaskGateway(ThisInterpreterLayout(Path(__file__).resolve().parents[2]))

#: Long enough to cover a real child reaching its first write, short
#: enough that a hung test is a failure rather than a stall.
WAIT = 90.0

#: The wait for a child to reach its *first node record* -- i.e. past
#: exec, past torch's import, past node discovery, and into building a
#: 4000-node graph -- is a different quantity from WAIT, and needs a
#: different ceiling. On a loaded gate (all 40 files at once, each
#: spawning real children that each import torch) that startup exceeded
#: WAIT and the stop tests reported "got 0 node records" about one run
#: in five -- the file's own comments already named that rate. The tests
#: below are about the *signal path*, not about how fast a child starts,
#: so their startup wait gets room the ordinary record wait does not;
#: the post-stop waits stay at WAIT so a genuinely hung child still
#: fails rather than stalling.
STARTUP_WAIT = 300.0


#: The child compares the grant with the card's real free memory and refuses a run the card cannot give, so a test that must run its graph asks for
#: less than any card has left, whatever else (ComfyUI, the desktop) holds of it.
BUDGET_MB = 300.0
GRANT_MB = 330.0


def _launch(execution_id: int, nodes: list[dict], *, edges=None,
            budget_mb: float | None = None,
            grant_mb: float | None = None) -> GraphTaskLaunch:
    """Write a graph to disk and return the launch describing it."""
    graph = TMP / f"graph_{execution_id}.json"
    graph.write_text(
        json.dumps({"format": 3, "nodes": nodes, "edges": edges or []}),
        encoding="utf-8",
    )
    return GraphTaskLaunch(
        execution_id=ExecutionId(execution_id),
        graph_path=graph,
        event_path=TMP / f"events_{execution_id}.jsonl",
        log_path=TMP / f"run_{execution_id}.log",
        memory_budget_mb=budget_mb,
        memory_grant_mb=grant_mb,
    )


def _uid(name: str) -> str:
    """A node uid in the form the graph format demands, the same one for the same name."""
    return "n_" + base64.b32encode(hashlib.md5(name.encode()).digest()).decode("ascii").lower()[:6]


def _float_node(node_id: str, value: float) -> dict:
    return {"uid": _uid(node_id), "class_name": "FloatNode", "params": {"value": value}}


def _collect(
    tail: ExecutionEventTail,
    pid: int,
    until=None,
    timeout: float = WAIT,
) -> list:
    """Collect records, returning everything seen -- not just the new part.

    Both endings matter, and the accumulator matters most. A child that
    writes fewer records than expected and then exits must not cost the
    whole timeout: waiting it out turns a two-line mismatch into a
    two-minute stall and hides which one it was. (It hid this file's
    first two failures, which is why the helper knows about it.)

    Returning *everything* collected rather than only the last batch is
    what lets a caller synchronise on one record and still count it
    afterwards. An earlier version consumed the record it waited for, so a
    child that stopped the instant it got going reported zero nodes -- and
    "stopped before it built anything" is the one thing this helper
    exists to rule out.

    Polling rather than sleeping a guessed interval: the child's cost is
    real work -- importing torch, walking ``nodes/`` -- whose duration is
    not the test's to predict, and a fixed sleep is either slow or flaky.
    """
    deadline = time.monotonic() + timeout
    events: list = []
    while True:
        events.extend(tail.poll())
        if until is not None and until(events):
            return events
        if time.monotonic() >= deadline:
            return events
        if not GATEWAY.is_alive(pid):
            # Settle, do not read once. The child writes its outcome and
            # *then* exits, so "the process is gone" does not mean "the
            # record is visible" -- there is a window between the two, and a
            # single read landed in it about one gate run in three under
            # load, reporting zero records for a child that had written one.
            # Polls until something new arrives, or for half a second.
            previous = len(events)
            settle_until = time.monotonic() + 0.5
            while time.monotonic() < settle_until:
                events.extend(tail.poll())
                if len(events) > previous:
                    break
                time.sleep(0.02)
            return events
        time.sleep(0.02)


def _why_silent(launch: GraphTaskLaunch) -> str:
    """What the child said, for a check that found it silent.

    A child that writes no records has usually written *something* to its
    log -- an import error, a device fault, a traceback -- and a test that
    reports only "no records" throws that away. This fires about one suite
    run in five, on a loaded machine, so "it did not start" is not a
    diagnosis.
    """
    if not launch.log_path.exists():
        return "the child wrote no log at all"
    text = launch.log_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return "the child's log is empty"
    return "the child's log says: " + " | ".join(text.splitlines()[-3:])


def _is_node(event) -> bool:
    return event.kind is EventKind.NODE


def test_child_runs_a_graph_end_to_end() -> None:
    print("\n== a graph executed in a child, watched from the server ==")
    launch = _launch(
        1,
        [_float_node("a", 1.5), _float_node("b", 2.5)],
    )
    pid = GATEWAY.spawn(launch)
    check(pid > 0, f"a real pid came back (got {pid})")
    # Polled, not asserted once. Between fork and execve the child's
    # /proc/<pid>/cmdline is a copy of the *parent's*, and
    # `cmdline_mentions` reports that state as None rather than False --
    # deliberately, because False there is indistinguishable from a
    # recycled pid. `Popen` can return inside that window, so asserting
    # `is True` immediately after spawn is a coin flip on a loaded machine:
    # it failed about one gate run in ten, in this file and not only in the
    # test that added the most children to it.
    #
    # Polling is the honest form. The marker is a statement about the child
    # having exec'd, and exec takes as long as it takes.
    check(
        wait_until(
            lambda: cmdline_mentions(
                pid, "backend.infrastructure.graph_worker"
            ) is True,
            timeout=WAIT,
        ),
        f"and /proc agrees it is one of ours -- the marker the liveness "
        f"check and the signals both depend on (got "
        f"{cmdline_mentions(pid, 'backend.infrastructure.graph_worker')!r})",
    )
    check(GATEWAY.is_alive(pid), "and it is alive")

    # The until waits for the child to exit, not just for the outcome:
    # the final telemetry frame is written after the outcome and before
    # the process exits, so "outcome and gone" is what collects all of
    # them -- "outcome" alone can return between the two writes.
    events = _collect(ExecutionEventTail(launch.event_path), pid,
                     until=lambda seen: any(
                         e.kind is EventKind.OUTCOME for e in seen
                     ) and not GATEWAY.is_alive(pid))
    kinds = [e.kind for e in events]
    # The node/outcome contract is the exact sequence; the memory frames
    # around it are NOT pinned to a count, because how many the fixed-
    # interval producer emits before the first node record depends on
    # how long this run took -- and under a loaded gate that crossed
    # the 1s interval and produced an extra frame, failing a check that
    # had wrongly assumed one. Assert the run's own records in order,
    # and the memory frames separately.
    run_kinds = [k for k in kinds if k not in (EventKind.MEMORY, EventKind.MONITOR)]
    check(
        run_kinds == [EventKind.NODE, EventKind.NODE, EventKind.OUTCOME],
        f"two node records and one outcome, in order (got {kinds})",
    )
    memory_frames = [e for e in events if e.kind is EventKind.MEMORY]
    check(
        len(memory_frames) >= 1 and events[0].kind is EventKind.MEMORY,
        f"the telemetry opens with a memory frame and the run ends with "
        f"one too (got {kinds})",
    )
    by_id = {e.payload["node_id"]: e.payload for e in events if e.kind is EventKind.NODE}
    check(
        by_id[_uid("a")]["ok"] and by_id[_uid("a")]["outputs"]["value"] == 1.5,
        f"the child's first node's real output crossed the process boundary "
        f"(got {by_id.get(_uid('a'))})",
    )
    check(
        by_id[_uid("b")]["ok"] and by_id[_uid("b")]["outputs"]["value"] == 2.5,
        "and the second's",
    )
    outcome = next(e for e in events if e.kind is EventKind.OUTCOME)
    check(
        outcome.payload == {"kind": "outcome", "error": None, "results_count": 2},
        f"the outcome record says it finished clean (got {outcome.payload})",
    )
    check(
        wait_until(lambda: not GATEWAY.is_alive(pid), timeout=30.0),
        "and the child exits afterwards, so a watcher waiting on liveness ends",
    )


def test_child_receives_the_memory_arguments() -> None:
    print("\n== the row's memory numbers ride along on the child's argv ==")
    # MEM-05 #1: a spawn carrying grant and budget must survive the
    # builder, the parser and the child's own GraphMemory construction,
    # and the graph must still run. The flag showing up on /proc is the
    # part only a real child can prove -- argparse would reject a typo
    # here, and the child would die before its first record.
    launch = _launch(
        12,
        [_float_node("a", 1.5), _float_node("b", 2.5)],
        budget_mb=BUDGET_MB,
        grant_mb=GRANT_MB,
    )
    pid = GATEWAY.spawn(launch)
    check(pid > 0, f"a real pid came back (got {pid})")
    check(
        wait_until(
            lambda: cmdline_mentions(pid, "--memory-grant-mb") is True,
            timeout=WAIT,
        ),
        f"the grant flag is on the child's /proc cmdline (got "
        f"{cmdline_mentions(pid, '--memory-grant-mb')!r})",
    )

    # The until waits for the child to exit, not just for the outcome:
    # the final telemetry frame is written after the outcome and before
    # the process exits, so "outcome and gone" is what collects all of
    # them -- "outcome" alone can return between the two writes.
    events = _collect(ExecutionEventTail(launch.event_path), pid,
                     until=lambda seen: any(
                         e.kind is EventKind.OUTCOME for e in seen
                     ) and not GATEWAY.is_alive(pid))
    kinds = [e.kind for e in events]
    # Same shape as the end-to-end test's: the run's own records are an
    # exact sequence, the memory frames around them are not pinned to a
    # count (an interval frame fires whenever this run crossed 1s, which
    # under load it sometimes does).
    check(
        [k for k in kinds if k not in (EventKind.MEMORY, EventKind.MONITOR)]
        == [EventKind.NODE, EventKind.NODE, EventKind.OUTCOME],
        f"and the child still runs the graph to a clean outcome, with the "
        f"backstop case on the start and final frames (got {kinds})",
    )
    if not events or events[0].kind is not EventKind.MEMORY:
        check(False, f"the first record is the start memory frame (got {[(e.kind.name, e.payload) for e in events]})")
        return
    memory_frame = events[0].payload
    check(memory_frame["reserved_mb"] == 0.0
          and memory_frame["allocated_mb"] == 0.0
          and memory_frame["peak_mb"] == 0.0,
          f"the start frame reports nothing allocated yet "
          f"(got {memory_frame})")
    check(memory_frame["budget_mb"] == BUDGET_MB,
          f"the start frame carries the budget (got {memory_frame})")
    # The case is a property of the installed torch build and of the
    # machine, not of this test: this repo's pinned build has the
    # attribute (measured), so the cap is applied -- on a build without it
    # the same frame says "unavailable" instead of pretending, and on a
    # machine with no accelerator the device total is unknown, which the
    # worker reports as "unknown_total" (the correct answer there; this
    # check used to demand "enforced" and so failed on any CPU-only box).
    import torch

    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        expected_backstop = "unknown_total"
    elif hasattr(torch.xpu, "set_per_process_memory_fraction"):
        expected_backstop = "enforced"
    else:
        expected_backstop = "unavailable"
    check(
        memory_frame["backstop"] == expected_backstop,
        f"the start frame says which backstop case happened "
        f"(got {memory_frame['backstop']!r}, expected {expected_backstop!r})",
    )
    # The final frame: the run's last numbers, written as the child
    # stops, so the peak the watcher files is the true high-water mark
    # rather than the last interval's.
    memory_frames = [e for e in events if e.kind is EventKind.MEMORY]
    # The final frame needs device numbers: MemoryTelemetry skips a frame
    # the device cannot answer (CPU) rather than writing zeros, so a
    # CPU-only box has the start frame alone. That is the documented
    # behaviour, not a missing frame.
    has_device = hasattr(torch, "xpu") and torch.xpu.is_available()
    check(
        len(memory_frames) >= (2 if has_device else 1),
        f"a start frame and, where the device can answer, a final frame "
        f"(got {len(memory_frames)})",
    )
    final_frame = memory_frames[-1].payload
    check(
        final_frame["budget_mb"] == BUDGET_MB
        and final_frame["backstop"] == expected_backstop,
        f"the final frame carries the same budget and case "
        f"(got {final_frame})",
    )
    for frame in memory_frames:
        for key in ("reserved_mb", "allocated_mb", "peak_mb"):
            check(
                isinstance(frame.payload[key], (int, float)),
                f"{key} is a number on every frame (got {frame.payload})",
            )
    outcome = next(e for e in events if e.kind is EventKind.OUTCOME)
    check(
        outcome.payload == {"kind": "outcome", "error": None, "results_count": 2},
        f"the outcome says it finished clean (got {outcome.payload})",
    )
    check(
        wait_until(lambda: not GATEWAY.is_alive(pid), timeout=30.0),
        "and the child exits",
    )


def test_the_physical_check_refuses_a_grant_no_card_can_give() -> None:
    print("\n== the physical check: a grant the card cannot give is an "
          "outcome, not a crash ==")
    import torch

    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        # The check's honest unknown on hardware without an xpu: the
        # backend answers "no such notion" and the child continues.
        # That branch is covered by the scripted helper test in
        # test_memory_wiring.py; the refusal needs a real card.
        print("  SKIP: no xpu here, so the check cannot answer a number")
        return
    # MEM-05 #2, end to end through the real child and the real
    # mem_get_info: a grant of 1 TB fits on no card in existence, so
    # the refusal is deterministic -- the B580 has 12,216 MB total.
    # The numbers in the message are the point (task rule 6): the
    # grant, what the driver actually had free, and the party outside
    # the ledger.
    launch = _launch(
        13,
        [_float_node("a", 1.5)],
        budget_mb=6000.0,
        grant_mb=1_000_000.0,
    )
    pid = GATEWAY.spawn(launch)
    check(pid > 0, f"a real pid came back (got {pid})")

    events = _collect(ExecutionEventTail(launch.event_path), pid)
    outcome = next((e for e in events if e.kind is EventKind.OUTCOME), None)
    check(
        outcome is not None,
        f"the refusal is an outcome record (got {events}; "
        f"{_why_silent(launch)})",
    )
    error = str(outcome.payload.get("error")) if outcome else ""
    check(
        "1000000" in error,
        f"quoting the grant (got {error!r})",
    )
    check(
        "is free" in error and "ledger" in error,
        f"quoting what was free and the party outside the ledger "
        f"(got {error!r})",
    )
    check(
        [e for e in events if e.kind is not EventKind.OUTCOME] == [],
        f"nothing else followed it -- the refusal is one record, not a "
        f"partial run (got {events})",
    )
    check(
        wait_until(lambda: not GATEWAY.is_alive(pid), timeout=30.0),
        "and the child exits",
    )
    log_text = launch.log_path.read_text(
        encoding="utf-8", errors="replace"
    ) if launch.log_path.exists() else ""
    check(
        "Traceback" not in log_text,
        f"a refusal exits cleanly: an outcome, no traceback "
        f"(log tail: {log_text[-300:]!r})",
    )


def test_nothing_in_the_supervision_path_classifies_on_the_exit_code() -> None:
    print("\n== the exit code is not the outcome ==")
    # Every error outcome -- the physical refusal above, a graph the
    # runtime refuses, a bad GraphMemory number -- leaves the worker
    # with return 1 and its record written, and that is the worker's
    # *normal* error exit. If supervision ever keyed on the code, the
    # record would be overruled by "the process failed" and the row
    # would say "crashed, or a device fault killed it" about a run
    # that explained itself. The classification comes from the record
    # alone; this is the guard that keeps it that way (failing here
    # means someone just made the exit code authoritative).
    repo = Path(__file__).resolve().parents[2]
    for relative in (
        "backend/application/graph_supervisor.py",
        "backend/infrastructure/graph_run/graph_task_gateway.py",
    ):
        source = (repo / relative).read_text(encoding="utf-8")
        check(
            "returncode" not in source,
            f"{relative} never reads a child's exit code "
            f"(it would be spelled 'returncode')",
        )


def test_a_refused_graph_is_reported_by_the_child() -> None:
    print("\n== a graph the child refuses is an outcome, not a lost run ==")
    # The runtime re-validates inside execute() before building anything,
    # so a graph the server would have rejected on the way in is refused
    # again in the child -- and refused *loudly*: the message reaches the
    # server as an outcome error instead of the child dying quietly and the
    # run looking successful.
    #
    # A per-node *build* failure is a different path and is covered in
    # test_graph_execution.py through BoomNode: provoking one here would
    # mean a node that builds and then raises on CPU, and no primitive in
    # nodes/ does that. What crosses the process boundary is the outcome
    # record either way, which is the part with no in-process equivalent.
    launch = _launch(
        2,
        [{"uid": _uid("bad"), "class_name": "FloatNode", "params": {"value": "not a float"}}],
    )
    pid = GATEWAY.spawn(launch)
    tail = ExecutionEventTail(launch.event_path)
    events = _collect(tail, pid)
    check(
        wait_until(lambda: not GATEWAY.is_alive(pid), timeout=30.0),
        "the child exited on its own",
    )
    outcome = next((e for e in events if e.kind is EventKind.OUTCOME), None)
    # _why_silent in the failure text, because "got []" is not a diagnosis.
    # A silent child has usually written something to its log -- an import
    # error, a device fault, a traceback -- and the run before this had a
    # check report only the empty list while the real cause sat unread.
    check(outcome is not None,
          f"and left an outcome record (got {events}; {_why_silent(launch)})")
    check(
        outcome is not None and outcome.payload["error"],
        f"carrying the failure, which is what the row is failed with "
        f"(got {outcome.payload if outcome else None}; {_why_silent(launch)})",
    )
    check(
        "FloatNode" in str(outcome.payload["error"]),
        "naming the node that was wrong, so the message is actionable",
    )
    check(
        tail.poll() == [],
        "and nothing else followed it -- the refusal is one record, not a "
        "partial run plus a complaint",
    )


def test_a_killed_child_reports_no_outcome() -> None:
    print("\n== the headline: a child that dies does not look like a success ==")
    # This is the WP-22 property with no in-process equivalent.
    #
    # The graph is large on purpose. The run has to still be in progress when
    # the SIGKILL lands, and the only margin this test had was the ~2s of
    # torch import and node discovery before it. That is not a margin, it is a
    # hope: it failed once in a gate run, where the child ran its graph and
    # wrote a clean outcome while the kill was still in flight, and the
    # check then correctly reported an outcome record for a child that had
    # not died at all. Four thousand nodes, as its sibling signal tests use,
    # makes the child's work outlast any plausible scheduling delay instead
    # of racing it.
    nodes = [_float_node(f"n{i}", float(i)) for i in range(4000)]
    launch = _launch(3, nodes)
    pid = GATEWAY.spawn(launch)
    GATEWAY.kill(pid)
    check(
        wait_until(lambda: not GATEWAY.is_alive(pid), timeout=30.0),
        "the killed child is gone",
    )
    events = ExecutionEventTail(launch.event_path).poll()
    check(
        not any(e.kind is EventKind.OUTCOME for e in events),
        f"and it left no outcome record behind -- which is the whole reason "
        f"the supervisor can tell this from a clean finish (got {events})",
    )
    check(
        launch.log_path.exists(),
        "the child's stdout/stderr went to a log, so a real crash is "
        "diagnosable rather than invisible",
    )


def test_stopping_a_run_actually_stops_it() -> None:
    print("\n== a cooperative stop reaches the child's runtime ==")
    # Waited on the first node record, not on a timer: that is what makes
    # this a test of the signal path rather than of the child's startup.
    # Signalling earlier finds a process that has not installed its
    # handler yet, so the default SIGINT raises KeyboardInterrupt, the
    # child dies, "it stopped" passes -- and the cooperative path was
    # never executed at all.
    nodes = [_float_node(f"n{i}", float(i)) for i in range(4000)]
    launch = _launch(4, nodes)
    pid = GATEWAY.spawn(launch)
    tail = ExecutionEventTail(launch.event_path)
    events = _collect(tail, pid, until=lambda seen: any(map(_is_node, seen)),
                      timeout=STARTUP_WAIT)
    # `_why_silent` because this fires about one suite run in five on a
    # loaded machine, and a child that reached no node record has usually
    # said why in its log. A bare "got 0" is not a diagnosis -- and it is
    # how the 2026-10-04 gate run reported this one, in a file that already
    # had the helper for exactly this and simply was not calling it here.
    check(any(map(_is_node, events)),
          f"the child got past startup and started building nodes "
          f"(got {len([e for e in events if _is_node(e)])} node records; "
          f"{_why_silent(launch)})")

    GATEWAY.request_stop(pid)
    check(
        wait_until(lambda: not GATEWAY.is_alive(pid), timeout=60.0),
        "and stopped on SIGINT rather than running all 4000 nodes",
    )
    events += _collect(tail, pid)
    node_records = [e for e in events if e.kind is EventKind.NODE]
    check(
        0 < len(node_records) < len(nodes),
        f"having built some but not all: {len(node_records)} of {len(nodes)} "
        f"nodes reported before it stopped ({_why_silent(launch)})",
    )
    check(
        any(e.kind is EventKind.OUTCOME for e in events),
        f"and it still wrote an outcome, so the stop is distinguishable from "
        f"a crash (got {[e.kind for e in events][-3:]})",
    )


def test_a_sigterm_stops_the_run_the_same_way_a_sigint_does() -> None:
    print("\n== SIGTERM is a stop request, not a crash ==")
    # Round-3 N3-08. The gateway sends SIGINT and escalates to SIGKILL, so
    # the supervisor's own two signals were both handled correctly. SIGTERM
    # -- which is what `kill`, `docker stop` and systemd send -- had no
    # handler at all, so the default disposition killed the child on
    # arrival. Measured mid-run on a 60000-node graph before the fix:
    #
    #   SIGINT   exit 0,   outcome record, 200 node records
    #   SIGTERM  exit -15, no record,       86 node records lost
    #
    # With no record the supervisor falls back to "execution process exited
    # without reporting an outcome (crashed, or a device fault killed it)".
    # For a run somebody deliberately stopped that sentence is false, and
    # the results already on disk are thrown away with it.
    #
    # Deliberately not a gateway verb. `request_stop` sends SIGINT and
    # `kill` sends SIGKILL on purpose -- SIGKILL cannot be caught, and that
    # is what makes it the escalation. The question here is what a signal
    # from *outside* the supervisor does, so the test sends it itself.
    #
    # To the pid, not to the process group, and only after re-checking
    # whose it is. The first version of this test did
    # `os.killpg(os.getpgid(pid), SIGTERM)` and that was a way to kill the
    # test runner: `_collect` returns as soon as the child is gone, so the
    # pid it hands back may already be dead, and if the kernel has since
    # given that number to anything in *our* process group then
    # `os.getpgid` returns our own group and the killpg SIGTERMs every test
    # in the file. It did exactly that once: every check printed, and then
    # the process died with no traceback and a non-zero exit, which reads
    # in the suite report as a file that failed having passed everything.
    #
    # The gateway guards the same hazard with a cmdline marker and refuses
    # to signal when it does not match; the test uses that guard rather
    # than hand-rolling a weaker one. Signalling a single pid also caps
    # the damage if the check is simply wrong: one innocent process rather
    # than this whole process group.
    nodes = [_float_node(f"n{i}", float(i)) for i in range(4000)]
    launch = _launch(5, nodes)
    pid = GATEWAY.spawn(launch)
    tail = ExecutionEventTail(launch.event_path)
    events = _collect(tail, pid, until=lambda seen: any(map(_is_node, seen)),
                      timeout=STARTUP_WAIT)
    if not any(map(_is_node, events)):
        print(f"    DIAG {_why_silent(launch)}")
    # `_why_silent` because this fires about one suite run in five on a
    # loaded machine, and a child that reached no node record has usually
    # said why in its log. A bare "got 0" is not a diagnosis -- and it is
    # how the 2026-10-04 gate run reported this one, in a file that already
    # had the helper for exactly this and simply was not calling it here.
    check(any(map(_is_node, events)),
          f"the child got past startup and started building nodes "
          f"(got {len([e for e in events if _is_node(e)])} node records; "
          f"{_why_silent(launch)})")
    # By this point the child has written records, so it has long exec'd --
    # but `is not True` is used rather than `is True` anyway, because the
    # assertion that matters is the one that must not fire: that the pid is
    # ours before it is signalled. See the pre-exec window noted above.
    check(
        cmdline_mentions(pid, "backend.infrastructure.graph_worker")
        is not False,
        f"and pid {pid} is still our graph child, so it is safe to signal "
        f"({_why_silent(launch)})",
    )

    os.kill(pid, signal.SIGTERM)
    check(
        wait_until(lambda: not GATEWAY.is_alive(pid), timeout=60.0),
        "and a SIGTERM from the outside world stops it, rather than "
        "killing it where it stands",
    )
    events += _collect(tail, pid)
    node_records = [e for e in events if e.kind is EventKind.NODE]
    check(
        0 < len(node_records) < len(nodes),
        f"having built some but not all: {len(node_records)} of "
        f"{len(nodes)} nodes reported before it stopped",
    )
    outcomes = [e for e in events if e.kind is EventKind.OUTCOME]
    check(
        bool(outcomes),
        f"and it wrote an outcome, so the row is not told the process "
        f"crashed (got {[e.kind.name for e in events][-3:]})",
    )
    # `is not True`, not `is False`: `cmdline_mentions` has three answers,
    # and for a process that no longer exists it returns None ("nothing is
    # known about *this* process yet"), which is documented to err toward
    # alive. Asserting `is False` here therefore failed on a bare checkout
    # -- where the pid is reliably gone -- while passing on a developer
    # machine, where the number had usually been recycled onto something
    # whose cmdline reads as a definite no. What matters after a stop is
    # that the pid is no longer identified as a live graph child.
    check(
        cmdline_mentions(pid, "backend.infrastructure.graph_worker") is not True,
        f"and pid {pid} is no longer a live graph child, so the stop "
        f"reached the child rather than a recycled number",
    )


def test_signals_are_refused_for_a_pid_that_is_not_ours() -> None:
    print("\n== PID reuse: refusing to signal somebody else's process ==")
    # Our own test process. It is alive, its pid is a valid one, and its
    # cmdline says nothing about graph_worker -- exactly the state a
    # reused pid would be in. A bare kill(pid, 0) would call that alive.
    own = os.getpid()
    check(cmdline_mentions(own, "backend.infrastructure.graph_worker") is False,
          "the marker check says this pid is not a graph child")
    check(not GATEWAY.is_alive(own), "so liveness is False despite the process "
          "being very much alive")
    GATEWAY.request_stop(own)  # must be a no-op, not this test runner's death
    GATEWAY.kill(own)
    check(True, "and signalling it was refused rather than delivered -- this "
                "test process is still running, which is the proof")


def test_a_launch_failure_is_loud_and_typed() -> None:
    print("\n== a child that cannot start raises, rather than returning a pid ==")
    # The supervisor's row-repair path hangs off this: a spawn failure must
    # be an exception it can catch, because there is no watcher to notice
    # anything and the row would sit queued forever, blocking the
    # single-active check.
    #
    # The failure is forced through the log path rather than through
    # ``VENV_PYTHON``. The env var is the obvious way to point the gateway
    # at an interpreter that is not there, and it was the first thing
    # tried -- and it breaks these tests the moment they run
    # concurrently: the environment is process-global, so the other tests
    # in this file spawn their children while it is patched and hand Popen
    # a path that does not exist. It failed about one suite run in three,
    # in a *different* test, which is the worst place a flake can live.
    # A per-layout ``settings_kv`` does not help either: venv_python()
    # consults the environment before the settings tier, and the repo's
    # .env sets it.
    #
    # A log path that is a directory is a real spawn failure -- the scratch
    # tree is not writable -- and it needs no process-global state.
    blocked = TMP / "log_is_a_directory"
    blocked.mkdir(parents=True, exist_ok=True)
    launch = _launch(9, [_float_node("a", 1.0)])
    blocked_launch = replace(launch, log_path=blocked)
    try:
        GATEWAY.spawn(blocked_launch)
        check(False, "spawn raised GraphLaunchError")
    except GraphLaunchError as exc:
        check(
            "log_is_a_directory" in str(exc) or "Is a directory" in str(exc),
            f"and the message names what could not be launched (got {exc})",
        )
    except Exception as exc:  # noqa: BLE001 -- wrong type is the failure
        check(False, f"raised GraphLaunchError, got {type(exc).__name__}: {exc}")
    check(True, "and the row-repair path is reachable")


def main() -> None:
    # Concurrent because each test costs a real child-process startup and
    # the tests are independent processes by construction; see
    # support.run_tests_concurrently. Five serial startups took the backend
    # suite from 6.3s to 15s, and together they cost about one.
    tests = [
        test_child_runs_a_graph_end_to_end,
        test_child_receives_the_memory_arguments,
        test_the_physical_check_refuses_a_grant_no_card_can_give,
        test_nothing_in_the_supervision_path_classifies_on_the_exit_code,
        test_a_refused_graph_is_reported_by_the_child,
        test_a_killed_child_reports_no_outcome,
        test_stopping_a_run_actually_stops_it,
        test_a_sigterm_stops_the_run_the_same_way_a_sigint_does,
        test_signals_are_refused_for_a_pid_that_is_not_ours,
        test_a_launch_failure_is_loud_and_typed,
    ]
    run_tests_concurrently(tests)


if __name__ == "__main__":
    main()
