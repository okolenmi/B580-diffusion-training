"""Which pictures are held out of training, and a feed that draws batches ahead of the card."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

from torch import Tensor

from data.prefetch import Prefetch


def split_held_out(paths: Sequence[str], share: int = 10) -> tuple[list[str], list[str]]:
    """``(train, held out)``: a picture is held out when a hash of its file name falls in one of ``share`` buckets, so adding pictures to the dataset never moves an old one across
    (a continued run keeps scoring on pictures it never trained on). At least one picture is on each side; with no picture in the bucket the lowest hash is held out."""
    keys = {path: int(hashlib.sha1(Path(path).name.encode()).hexdigest(), 16) for path in paths}
    held = [path for path in paths if keys[path] % share == 0]
    if not held or len(held) == len(paths):
        held = [min(paths, key=keys.__getitem__)]
    return [path for path in paths if path not in held], held


class CropsAhead:
    """``source(batch)`` drawn on a worker thread a few batches ahead, so reading and cropping overlap with the card's work. The batches come in the order the source
    would have drawn them, so a seed gives the same run. ``close()`` stops the thread."""

    def __init__(self, source: Callable[[int], Tensor], batch: int, depth: int = 3):
        self.batch = batch
        self._prefetch = Prefetch(lambda: iter(lambda: source(batch), None), depth)  # the source never returns None: the pass ends only when closed
        self._feed = iter(self._prefetch)

    def __call__(self, batch: int) -> Tensor:
        if batch != self.batch:
            raise ValueError(f"this feed was made for batches of {self.batch}, not {batch}")
        return next(self._feed)

    def close(self) -> None:
        self._prefetch.close()
