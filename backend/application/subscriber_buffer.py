"""The backlog between a publisher that never waits and one subscriber that may fall behind."""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections import Counter, deque

logger = logging.getLogger(__name__)


class SubscriberBuffer[T]:
    """A bounded queue, filled and drained on one event loop.

    Every item has a ``rank``: how much its loss would matter. When the buffer overflows, the oldest item of the lowest rank present
    is dropped, the arriving one included, so nothing is lost to make room for something that matters less. What stays is read in the
    order it was put.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        #: How many items of each rank were dropped.
        self.dropped: Counter[int] = Counter()
        # One queue per rank, each item numbered by arrival: dropping and reading are both a ``popleft``.
        self._lanes: dict[int, deque[tuple[int, T]]] = {}
        self._arrivals = itertools.count()
        self._size = 0
        self._filled = asyncio.Event()

    def __len__(self) -> int:
        return self._size

    def put(self, item: T, rank: int = 0) -> None:
        self._lanes.setdefault(rank, deque()).append((next(self._arrivals), item))
        self._size += 1
        if self._size > self.capacity:
            self._drop_one()
        self._filled.set()

    async def take(self, limit: int = 1) -> list[T]:
        """Up to ``limit`` items, waiting for the first one. Cancelling the wait (a time limit) loses nothing."""
        while not self._size:
            self._filled.clear()
            await self._filled.wait()
        return [self._pop_oldest() for _ in range(min(limit, self._size))]

    def _pop_oldest(self) -> T:
        lane = min((lane for lane in self._lanes.values() if lane), key=lambda waiting: waiting[0][0])
        self._size -= 1
        return lane.popleft()[1]

    def _drop_one(self) -> None:
        rank = min(rank for rank, lane in self._lanes.items() if lane)
        self._lanes[rank].popleft()
        self._size -= 1
        if not self.dropped:
            logger.warning("a subscriber is not keeping up; its oldest frames are being dropped")
        self.dropped[rank] += 1
