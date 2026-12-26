"""SubscriberBuffer, the backlog of one live-stream client, and the delivery class that ranks a domain event in it.

Run directly: python backend/tests/test_subscriber_buffer.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.event_delivery import is_lifecycle
from backend.application.subscriber_buffer import SubscriberBuffer
from backend.tests.support import check, finish


def _contents(*puts: tuple[str, int], capacity: int = 16) -> tuple[list[str], dict[int, int]]:
    """What is left to read after ``(item, rank)`` puts, and what was dropped per rank."""

    async def scenario():
        buffer: SubscriberBuffer[str] = SubscriberBuffer(capacity)
        for item, rank in puts:
            buffer.put(item, rank)
        return await buffer.take(len(puts)), dict(buffer.dropped)

    return asyncio.run(scenario())


def test_order_and_reading() -> None:
    print("\n== buffer: read in the order put, whatever the ranks ==")
    items, dropped = _contents(("a", 1), ("b", 0), ("c", 1), ("d", 0))
    check(items == ["a", "b", "c", "d"] and not dropped, f"arrival order across ranks (got {items})")

    async def scenario() -> None:
        buffer: SubscriberBuffer[int] = SubscriberBuffer(8)
        try:
            await asyncio.wait_for(buffer.take(), 0.01)
            waited = False
        except TimeoutError:
            waited = True
        check(waited, "an empty buffer waits, and a time limit ends the wait: the heartbeat path")
        for item in range(3):
            buffer.put(item)
        check(await buffer.take(2) == [0, 1] and len(buffer) == 1, "at most `limit` items at a time")
        asyncio.get_running_loop().call_later(0.01, buffer.put, 9)
        check(await buffer.take(5) == [2] and await asyncio.wait_for(buffer.take(), 1.0) == [9], "a waiting read wakes on the next put, after a cancelled one")

    asyncio.run(scenario())


def test_overflow() -> None:
    print("\n== buffer: a full backlog loses the least important, oldest first ==")
    items, dropped = _contents(("low1", 0), ("high1", 1), ("low2", 0), ("high2", 1), capacity=3)
    check(items == ["high1", "low2", "high2"] and dropped == {0: 1}, f"the oldest of the lowest rank goes (got {items})")

    items, dropped = _contents(("high1", 1), ("high2", 1), ("low", 0), capacity=2)
    check(items == ["high1", "high2"] and dropped == {0: 1}, f"an arriving item of the lowest rank is the one lost (got {items})")

    items, dropped = _contents(("a", 1), ("b", 1), ("c", 1), capacity=2)
    check(items == ["b", "c"] and dropped == {1: 1}, f"among equals the oldest goes, and the order is kept (got {items})")


def test_event_ranks() -> None:
    print("\n== only node progress may go first; every other event changes what a client believes ==")
    check(not is_lifecycle("graph_execution_progressed"), "node progress can be read again from the rows")
    for kind in ("graph_execution_queued", "graph_execution_started", "graph_execution_finished", "graph_execution_failed",
                 "graph_execution_stopped", "graph_executions_deleted", "something_new"):
        check(is_lifecycle(kind), f"{kind} is kept")


def main() -> None:
    test_order_and_reading()
    test_overflow()
    test_event_ranks()
    finish()


if __name__ == "__main__":
    main()
