"""The order in which a run builds and runs its nodes."""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from .document import Edge

BUILD, RUN = "build", "run"


@dataclass(frozen=True)
class Step:
    kind: str
    uid: str


class Schedule:
    """Build every node whose inputs exist; when none is left to build, run the oldest node that has a ``run``, which makes its final outputs
    and frees the nodes that wait for them. So a node that only needs what a long node has at build time (its observers) is built before the
    long work starts, and a node that needs its result comes after.

    ``runs(uid)`` says whether a node has a run; ``final(edge)`` whether an edge carries a final output. ``before(uid)`` are nodes that should
    be built ahead of ``uid`` when possible (the subscribers of its events), never at the price of a deadlock; ``early`` are nodes that
    listen without a wire (scoped listeners), built ahead of whatever else is ready, since any emitter's work may start with its own build.
    """

    def __init__(self, uids: list[str], edges: list[Edge], runs: Callable[[str], bool], final: Callable[[Edge], bool],
                 before: Callable[[str], set[str]] | None = None, early: frozenset[str] = frozenset()):
        self.uids, self.runs, self.final = uids, runs, final
        self.before = before or (lambda _uid: set())
        self.early = early
        self.incoming: dict[str, list[Edge]] = {uid: [] for uid in uids}
        for edge in edges:
            if edge.to_node in self.incoming and edge.from_node in self.incoming:
                self.incoming[edge.to_node].append(edge)

    def steps(self) -> list[Step]:
        """Raises ValueError naming the nodes that wait for each other."""
        return _Ordering(self).run()


class _Ordering:
    """One ordering pass. Linear in nodes and edges (plus heaps): per node it counts the inputs not yet available and the observers still
    to be built, and keeps two heaps of the nodes that are ready, so a graph of thousands of nodes is ordered as fast as a small one.
    ``wanted`` holds the ready nodes whose observers are all built; it is preferred over ``ready``. Heaps drop built nodes lazily."""

    def __init__(self, schedule: Schedule):
        self.schedule = schedule
        uids = schedule.uids
        self.waiting = set(uids)
        self.missing = {uid: len(schedule.incoming[uid]) for uid in uids}
        self.feeds: dict[str, list[Edge]] = {uid: [] for uid in uids}
        for edges in schedule.incoming.values():
            for edge in edges:
                self.feeds[edge.from_node].append(edge)
        self.blocked: dict[str, int] = {}
        self.observers: dict[str, list[str]] = {}
        for uid in uids:
            ahead = schedule.before(uid) & self.waiting
            self.blocked[uid] = len(ahead)
            for other in ahead:
                self.observers.setdefault(other, []).append(uid)
        self.ready: list[tuple[bool, str]] = []
        self.wanted: list[tuple[bool, str]] = []
        self.queued: set[str] = set()
        self.queued_wanted: set[str] = set()
        for uid in uids:
            self.consider(uid)

    def key(self, uid: str) -> tuple[bool, str]:
        return (uid not in self.schedule.early, uid)

    def consider(self, uid: str) -> None:
        if self.missing[uid]:
            return
        if uid not in self.queued:
            self.queued.add(uid)
            heapq.heappush(self.ready, self.key(uid))
        if not self.blocked[uid] and uid not in self.queued_wanted:
            self.queued_wanted.add(uid)
            heapq.heappush(self.wanted, self.key(uid))

    def pop(self, heap: list[tuple[bool, str]]) -> str | None:
        while heap:
            uid = heap[0][1]
            if uid in self.waiting:
                return uid
            heapq.heappop(heap)
        return None

    def release(self, uid: str, final: bool) -> None:
        for edge in self.feeds[uid]:
            if bool(self.schedule.final(edge)) is final:
                self.missing[edge.to_node] -= 1
                self.consider(edge.to_node)

    def build(self, uid: str) -> None:
        self.waiting.discard(uid)
        for observer in self.observers.get(uid, ()):
            self.blocked[observer] -= 1
            self.consider(observer)
        self.release(uid, False)
        if not self.schedule.runs(uid):
            self.release(uid, True)

    def run(self) -> list[Step]:
        long: deque[str] = deque()
        plan: list[Step] = []
        while self.waiting or long:
            uid = self.pop(self.wanted) or self.pop(self.ready)
            if uid is not None:
                self.build(uid)
                plan.append(Step(BUILD, uid))
                if self.schedule.runs(uid):
                    long.append(uid)
            elif long:
                uid = long.popleft()
                plan.append(Step(RUN, uid))
                self.release(uid, True)
            else:
                raise ValueError(f"cycle among nodes: {sorted(self.waiting)}")
        return plan
