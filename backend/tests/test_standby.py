"""Workers that keep their models between runs: the folder protocol, the pool's decisions, the worker's rules for staying and leaving.

No process is started and no device is touched: the worker's wait loop runs on a thread against the real channel folder, and the pool
runs against a fake worker that behaves as the real one does (publishes its state, takes an offer by deleting it, leaves on request).

Run directly: python backend/tests/test_standby.py
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.ports.graph_task_gateway import GraphTaskLaunch
from backend.domain.value_objects import ExecutionId
from backend.infrastructure.graph_run.graph_event_stream import EventKind, ExecutionEventTail, ExecutionEventWriter
from backend.infrastructure.graph_worker.worker import GraphWorker
from backend.infrastructure.graph_run.standby_channel import BUSY, CLOSING, IDLE, HolderState, StandbyChannel
from backend.infrastructure.graph_run.standby_pool import StandbyPool
from backend.infrastructure.graph_worker.job import WorkerJob
from backend.infrastructure.graph_run.graph_task_gateway import SubprocessGraphTaskGateway
from backend.tests.support import ThisInterpreterLayout, check, finish, use_temporary_comfy_dir, wait_until

COMFY = use_temporary_comfy_dir(prefix="backend-standby-comfy-")
TMP = Path(tempfile.mkdtemp(prefix="backend-standby-"))


def launch(execution=1, *, warm=300.0, budget=4000.0, device="xpu") -> GraphTaskLaunch:
    return GraphTaskLaunch(execution_id=ExecutionId(execution), graph_path=TMP / "g.json", event_path=TMP / f"e{execution}.jsonl",
                           log_path=TMP / f"l{execution}.log", memory_budget_mb=budget, keep_warm_s=warm, device=device)


def test_channel() -> None:
    print("\n== channel: two files, each replaced whole ==")
    channel = StandbyChannel(TMP / "channel")
    check(channel.state() is None and channel.take_job() is None, "an empty folder says nothing and offers nothing")
    channel.publish(HolderState(pid=5, state=IDLE, execution=3, cap_mb=4000.0, until=12.5, held_mb=5000.0))
    state = channel.state()
    check(state is not None and (state.pid, state.state, state.cap_mb, state.held_mb) == (5, IDLE, 4000.0, 5000.0), "the published state reads back")
    job = WorkerJob.from_launch(launch(7, budget=3000.0))
    channel.offer(job)
    check(not channel.was_taken(), "an offer stays until the worker takes it")
    check(channel.take_job() == job and channel.was_taken(), "the worker takes the job whole, and taking it is the proof for the server")
    channel.offer(job)
    check(channel.withdraw() and not channel.withdraw(), "a withdrawn offer is gone, and withdrawing again says it was already taken")
    channel.remove()
    check(not channel.folder.exists(), "removing the channel removes the folder")


class FakeWorker:
    """What the real worker does in the channel, on a thread: state, taking an offer, leaving on request."""

    def __init__(self, channel: StandbyChannel, pid: int, *, device="xpu", cap=None, takes=True) -> None:
        self.channel, self.pid, self.device, self.cap, self.takes = channel, pid, device, cap, takes
        self.alive, self.taken, self.asked = True, [], False
        channel.publish(HolderState(pid=pid, state=IDLE, execution=1, device=device, cap_mb=cap))
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.alive:
            if self.asked:
                self.alive = False
                self.channel.remove()
                return
            job = self.channel.take_job() if self.takes else None
            if job is not None:
                self.taken.append(job)
                self.channel.publish(HolderState(pid=self.pid, state=BUSY, execution=job.execution, device=self.device, cap_mb=self.cap))
            time.sleep(0.02)


def pool_with(workers: dict) -> StandbyPool:
    def ask(pid):
        workers[pid].asked = True

    pool = StandbyPool(TMP / f"pool-{time.monotonic_ns()}", alive=lambda pid: workers[pid].alive, ask_to_leave=ask, kill=lambda pid: setattr(workers[pid], "alive", False))
    pool.TAKE_WAIT_S, pool.LEAVE_WAIT_S = 1.0, 2.0
    return pool


def add(pool, workers, pid, **kw) -> FakeWorker:
    worker = FakeWorker(pool.new_channel(launch(pid)), pid, **kw)
    workers[pid] = worker
    return worker


def test_pool() -> None:
    print("\n== pool: a matching run is handed over, any other makes the waiting worker leave first ==")
    workers: dict = {}
    pool = pool_with(workers)
    one = add(pool, workers, 11, cap=4000.0)
    check(pool.claim(launch(2, budget=3500.0)) == 11 and wait_until(lambda: one.taken, timeout=2), "a run on the same device within the worker's cap goes to it")
    check(one.taken[0].execution == 2 and pool.serving(2) == [11], "it is the job's execution that the worker now serves")
    check(pool.reused_for_other(11, 1) and not pool.reused_for_other(11, 2), "the argv of its first run no longer names what it does")
    check(pool.claim(launch(3)) is None and one.alive, "a worker that is busy is never touched, and the next run starts its own process")

    workers.clear()
    pool = pool_with(workers)
    add(pool, workers, 21, cap=4000.0)
    check(pool.claim(launch(4, budget=5000.0)) is None and not workers[21].alive, "a run that wants more than the worker's cap makes it leave, and waits for it to be gone")
    add(pool, workers, 22)
    check(pool.claim(launch(5, device="cpu")) is None and not workers[22].alive, "another device: the worker leaves")
    add(pool, workers, 23)
    check(pool.claim(launch(6, warm=0.0)) is None and not workers[23].alive, "a graph that did not ask to keep models does not use the worker, which leaves the card first")
    add(pool, workers, 24, cap=None)
    check(pool.claim(launch(7, budget=None)) == 24, "an uncapped worker takes a run whatever its budget says")

    workers.clear()
    pool = pool_with(workers)
    add(pool, workers, 31, takes=False)
    check(pool.claim(launch(8)) is None and not workers[31].alive, "a worker that does not answer is dismissed and the run starts normally")
    dead = add(pool, workers, 32)
    dead.alive = False
    check(pool.claim(launch(9)) is None and not any(True for _ in pool._holders()), "a worker that died without cleaning up is forgotten")

    workers.clear()
    pool = pool_with(workers)
    add(pool, workers, 41)
    add(pool, workers, 42)
    pool.sweep()
    check(not workers[41].alive and not workers[42].alive, "after a restart every waiting worker is asked to leave")


class WarmStub:
    def __init__(self, kept=1) -> None:
        self.kept, self.settled = kept, 0

    def settle(self) -> int:
        self.settled += 1
        return self.kept

    def megabytes(self) -> float:
        return 1234.0

    def begin_run(self) -> None:
        self.runs = getattr(self, "runs", 0) + 1


def worker_with(**kw) -> tuple[GraphWorker, threading.Event, StandbyChannel]:
    cancel = threading.Event()
    channel = StandbyChannel(TMP / f"w-{time.monotonic_ns()}")
    worker = GraphWorker(cancel, holder=channel, keep_warm_s=kw.pop("keep", 30.0))
    worker._warm = kw.pop("warm", WarmStub())
    return worker, cancel, channel


def test_worker_rules() -> None:
    print("\n== worker: stays only after a good run that left something worth keeping ==")
    writer_path = TMP / "events.jsonl"
    writer = ExecutionEventWriter(writer_path)
    worker, cancel, _ = worker_with()
    check(worker._worth_keeping(False, writer) and ExecutionEventTail(writer_path).poll()[-1].kind is EventKind.RELEASED, "a good run with models kept stays, and says so as its last record")
    check(not worker._worth_keeping(True, writer), "a failed run leaves with the process")
    cancel.set()
    check(not worker._worth_keeping(False, writer), "a run that was asked to stop leaves with the process")
    worker, _, _ = worker_with(warm=WarmStub(kept=0))
    check(not worker._worth_keeping(False, writer), "nothing worth keeping: no reason to wait")
    worker, _, _ = worker_with(keep=0.0)
    check(not worker.stays and not worker._worth_keeping(False, writer), "a worker started without a wait time never stays")
    writer.close()

    print("\n== worker: the wait ==")
    jobs: list = []

    def serve(worker, first):
        runs = iter([(0, True)] + [(0, True)] * 5)
        worker._run = lambda job: (jobs.append(job.execution) or next(runs))
        worker._last = first
        return worker.serve(first)

    worker, cancel, channel = worker_with(keep=30.0)
    first = WorkerJob.from_launch(launch(1))
    thread = threading.Thread(target=serve, args=(worker, first), daemon=True)
    thread.start()
    check(wait_until(lambda: (channel.state() or HolderState(0, "", 0)).state == IDLE, timeout=3), "after a run the worker publishes that it waits, with what it holds")
    check(channel.state().held_mb == 1234.0, "and how much that is")
    channel.offer(WorkerJob.from_launch(launch(2)))
    check(wait_until(lambda: jobs == [1, 2], timeout=3), "an offer is taken and run")
    cancel.set()
    thread.join(3)
    check(not thread.is_alive() and (channel.state() or HolderState(0, "", 0)).state == CLOSING, "a stop signal ends the wait, saying it is closing")

    worker, _, channel = worker_with(keep=0.4)
    jobs.clear()
    started = time.monotonic()
    thread = threading.Thread(target=serve, args=(worker, first), daemon=True)
    thread.start()
    thread.join(5)
    check(not thread.is_alive() and jobs == [1] and time.monotonic() - started < 4, "the worker leaves by itself when its time is up")


def test_released_record_ends_the_watch() -> None:
    print("\n== recorder: a released record is what ends a run for the watcher ==")
    from backend.application.execution_recorder import ExecutionRecorder
    from backend.application.ports.graph_task_stream import ExecutionEvent

    recorder = ExecutionRecorder(executions=None, writer=None, events=None, clock=None)
    check(not recorder.released(ExecutionId(5)), "not released before the record")
    recorder.apply(ExecutionId(5), [ExecutionEvent(EventKind.RELEASED, {})], False)
    check(recorder.released(ExecutionId(5)), "released after it")
    recorder.forget(ExecutionId(5))
    check(not recorder.released(ExecutionId(5)), "and forgotten with the run")


def test_graph_setting() -> None:
    print("\n== graph: the wait time comes from the setting ==")
    from backend.domain.graph import GraphDefinition

    def graph(value):
        return GraphDefinition.from_dict({"format": 3, "nodes": [], "edges": [], "settings": {} if value is None else {"runtime.keep_warm_min": value}})

    from backend.domain.graph import KEEP_WARM_DEFAULT_MIN
    from graph.settings import CORE_SETTINGS

    spec = next(x for x in CORE_SETTINGS if x.key == "runtime.keep_warm_min")
    check(spec.default == KEEP_WARM_DEFAULT_MIN == 5 and graph(None).keep_warm_s == 300.0, "a graph that does not say gets the default: 5 minutes, the same number in the spec and in the backend")
    check(graph(0).keep_warm_s == 0.0 and graph("x").keep_warm_s == 0.0 and graph(True).keep_warm_s == 0.0, "zero and nonsense mean no wait")
    check(graph(5).keep_warm_s == 300.0 and graph(0.5).keep_warm_s == 30.0, "minutes become seconds")


def test_real_worker_without_models_leaves_with_its_run() -> None:
    print("\n== a real worker that kept nothing exits with its run, and a graph that asked for a wait is not held up ==")
    import base64
    import hashlib
    import json

    uid = "n_" + base64.b32encode(hashlib.md5(b"a").digest()).decode("ascii").lower()[:6]
    graph = TMP / "float.json"
    graph.write_text(json.dumps({"format": 3, "nodes": [{"uid": uid, "class_name": "FloatNode", "params": {"value": 1.0}}], "edges": []}), encoding="utf-8")
    holders = TMP / "holders"
    gateway = SubprocessGraphTaskGateway(ThisInterpreterLayout(Path(__file__).resolve().parents[2]), holders_dir=holders)
    events = TMP / "real.events.jsonl"
    pid = gateway.spawn(GraphTaskLaunch(execution_id=ExecutionId(91), graph_path=graph, event_path=events, log_path=TMP / "real.log", keep_warm_s=120.0))
    check(wait_until(lambda: not gateway.is_alive(pid), timeout=120.0), "the process is gone after a run that left no models, though it was allowed to wait")
    kinds = [e.kind for e in ExecutionEventTail(events).poll()]
    check(EventKind.OUTCOME in kinds and EventKind.RELEASED not in kinds, "it reported its outcome and did not claim to stay")
    check(not any(holders.glob("worker-*")), "and it left no holder folder behind")


def test_one_worker_runs_two_jobs() -> None:
    print("\n== a worker that stays runs the next job for real: its own events, a released record after each, the store carried ==")
    import base64
    import hashlib
    import json
    from dataclasses import replace

    uid = "n_" + base64.b32encode(hashlib.md5(b"a").digest()).decode("ascii").lower()[:6]
    graph = TMP / "two.json"
    graph.write_text(json.dumps({"format": 3, "nodes": [{"uid": uid, "class_name": "FloatNode", "params": {"value": 1.0}}], "edges": []}), encoding="utf-8")

    def job(n):
        return replace(WorkerJob.from_launch(launch(n)), graph=str(graph), events=str(TMP / f"two{n}.jsonl"), log=None, memory_budget_mb=None)

    worker, cancel, channel = worker_with(keep=60.0)
    stub = worker._warm
    thread = threading.Thread(target=worker.serve, args=(job(1),), daemon=True)
    thread.start()
    kinds = lambda n: [e.kind for e in ExecutionEventTail(TMP / f"two{n}.jsonl").poll()]  # noqa: E731
    check(wait_until(lambda: (channel.state() or HolderState(0, "", 0)).state == IDLE, timeout=120.0), "the first job ends and the worker waits")
    channel.offer(job(2))
    check(wait_until(lambda: EventKind.RELEASED in kinds(2), timeout=120.0), "the second job runs in the same process and ends with its own released record")
    first, second = kinds(1), kinds(2)
    check(first[-2:] == [EventKind.OUTCOME, EventKind.RELEASED] or first[-1] is EventKind.RELEASED, "the first job's file ends with released too, after its outcome")
    check(second.count(EventKind.OUTCOME) == 1 and EventKind.OUTCOME not in [k for k in first if k is EventKind.RELEASED], "each job has exactly one outcome in its own file")
    check(getattr(stub, "runs", 0) == 2 and stub.settled == 2, "the same store served both runs and was settled after each")
    cancel.set()
    thread.join(10)
    check(not thread.is_alive(), "a stop ends the worker")


def main() -> None:
    test_channel()
    test_pool()
    test_worker_rules()
    test_released_record_ends_the_watch()
    test_graph_setting()
    test_one_worker_runs_two_jobs()
    test_real_worker_without_models_leaves_with_its_run()
    finish()


if __name__ == "__main__":
    main()
