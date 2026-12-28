"""The order an epoch's batches are served in, and where a run starts in it.

The batcher decides what a batch is; an order decides only when it comes. It is read every time an epoch is laid out, so a
changed setting applies from the next epoch without anyone being told, and whoever looks ahead sees what will be served.
"""

from __future__ import annotations

from collections.abc import Sequence


class BatchOrder:
    INCORPORATED = True
    SEQUENCES = ("planned", "largest-first")

    def __init__(self, sequence: str = "planned", start_epoch: int = 0, skip: int = 0):
        """``skip`` is a number of batches already handed out by the run that is being continued."""
        if sequence not in self.SEQUENCES:
            raise ValueError(f"sequence must be one of {self.SEQUENCES}, got {sequence!r}")
        if skip < 0 or start_epoch < 0:
            raise ValueError("the start of a run cannot be before its beginning")
        if skip and start_epoch:
            raise ValueError("start at an epoch or after a number of batches, not both")
        self.sequence, self.start_epoch, self.skip = sequence, start_epoch, skip

    def arrange(self, epoch: int, batches: Sequence[tuple[tuple[str, ...], tuple[int, int]]]) -> list:
        """The planned batches of ``epoch`` in the order they are to be served. ``largest-first`` puts the heaviest batches
        at the start, so a run that will not fit in memory fails at once instead of hours in."""
        del epoch  # the same rule for every epoch
        if self.sequence == "planned":
            return list(batches)
        return sorted(batches, key=lambda batch: -len(batch[0]) * batch[1][0] * batch[1][1])
