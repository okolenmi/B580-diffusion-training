"""The order in which a run builds and runs its nodes."""

from __future__ import annotations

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
        built: set[str] = set()
        ran: set[str] = set()
        waiting = sorted(self.uids)
        long: list[str] = []
        plan: list[Step] = []
        while waiting or long:
            ready = [uid for uid in waiting if all(self._available(e, built, ran) for e in self.incoming[uid])]
            if ready:
                wanted = [uid for uid in ready if not (self.before(uid) & set(waiting))]
                uid = min(wanted or ready, key=lambda u: (u not in self.early, u))
                waiting.remove(uid)
                built.add(uid)
                plan.append(Step(BUILD, uid))
                if self.runs(uid):
                    long.append(uid)
                else:
                    ran.add(uid)
            elif long:
                uid = long.pop(0)
                ran.add(uid)
                plan.append(Step(RUN, uid))
            else:
                raise ValueError(f"cycle among nodes: {sorted(waiting)}")
        return plan

    def _available(self, edge: Edge, built: set[str], ran: set[str]) -> bool:
        return edge.from_node in (ran if self.final(edge) else built)
