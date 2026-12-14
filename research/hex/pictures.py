"""Random crops of picture files at their own pixel scale, as tensors in [-1, 1]."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from data.prefetch import Prefetch

MAX_SIDE = 1536  # larger pictures are shrunk once on reading, so a picture is at most about 7 MB in memory


def split_held_out(paths: Sequence[str], share: int = 10) -> tuple[list[str], list[str]]:
    """``(train, held out)``: a picture is held out when a hash of its file name falls in one of ``share`` buckets, so adding pictures to the dataset never moves an old one across
    (a continued run keeps scoring on pictures it never trained on). At least one picture is on each side; with no picture in the bucket the lowest hash is held out."""
    keys = {path: int(hashlib.sha1(Path(path).name.encode()).hexdigest(), 16) for path in paths}
    held = [path for path in paths if keys[path] % share == 0]
    if not held or len(held) == len(paths):
        held = [min(paths, key=keys.__getitem__)]
    return [path for path in paths if path not in held], held


class PictureCrops:
    """``__call__(batch)`` draws ``batch`` crops of ``crop`` x ``crop`` pixels (a flip at random) from random pictures; ``fixed(n)`` always returns the same ``n``.
    A picture that cannot be read (damaged file, failing disk) is skipped when drawing and remembered in ``unreadable``,
    so one bad file does not end a long run; ``fixed`` still raises (naming the file), since the held-out set must not quietly change."""

    def __init__(self, paths: Sequence[str], crop: int, seed: int = 0, budget_mb: int = 1536):
        """Decoded pictures stay in memory up to ``budget_mb``, the least recently used going first: a set that fits is decoded once, one that does not is decoded again as it is drawn."""
        if not paths:
            raise ValueError("no pictures to draw crops from")
        self.paths, self.crop, self.budget = list(paths), crop, budget_mb << 20
        self.generator = np.random.default_rng(seed)
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.unreadable: list[str] = []
        self._held = 0
        self._lock = threading.Lock()  # a thread that reads ahead and the one that evaluates share the cache

    def _picture(self, path: str) -> np.ndarray:
        with self._lock:
            if path in self.cache:
                self.cache.move_to_end(path)
                return self.cache[path]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                scale = min(1.0, MAX_SIDE / max(image.size))
                floor = self.crop / min(image.size)  # a picture smaller than the crop is enlarged to fit it
                factor = max(scale, floor)
                if factor != 1.0:
                    image = image.resize((max(self.crop, round(image.width * factor)), max(self.crop, round(image.height * factor))), Image.LANCZOS)
                array = np.asarray(image)
        except OSError as error:
            raise OSError(f"cannot read picture {path}: {error}") from error
        with self._lock:
            if path not in self.cache:
                self.cache[path] = array
                self._held += array.nbytes
            while self._held > self.budget and len(self.cache) > 1:
                self._held -= self.cache.popitem(last=False)[1].nbytes
        return array

    def _crop(self, path: str, rng: np.random.Generator, flip: bool) -> np.ndarray:
        array = self._picture(path)
        top, left = int(rng.integers(0, array.shape[0] - self.crop + 1)), int(rng.integers(0, array.shape[1] - self.crop + 1))
        part = array[top:top + self.crop, left:left + self.crop]
        return part[:, ::-1] if flip else part

    @staticmethod
    def _tensor(parts: list[np.ndarray]) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(np.stack(parts))).permute(0, 3, 1, 2).float() / 127.5 - 1.0

    def __call__(self, batch: int) -> Tensor:
        upcoming = iter(self.generator.integers(0, len(self.paths), batch).tolist())
        parts: list[np.ndarray] = []
        for _ in range(len(self.paths) + 8 * batch):  # bounded: a set with nothing readable fails instead of looping
            if len(parts) == batch:
                break
            pick = next(upcoming, None)
            if pick is None:
                pick = int(self.generator.integers(0, len(self.paths)))
            path = self.paths[pick]
            try:
                parts.append(self._crop(path, self.generator, bool(self.generator.integers(0, 2))))
            except OSError:
                if path not in self.unreadable:
                    self.unreadable.append(path)
        if len(parts) < batch:
            raise OSError(f"cannot draw {batch} crops: {len(self.unreadable)} of {len(self.paths)} pictures are unreadable "
                          f"({', '.join(self.unreadable)})")
        return self._tensor(parts)

    def fixed(self, count: int, seed: int = 1234) -> Tensor:
        rng = np.random.default_rng(seed)
        return self._tensor([self._crop(self.paths[i % len(self.paths)], rng, False) for i in range(count)])


class CropsAhead:
    """``source(batch)`` drawn on a worker thread a few batches ahead, so decoding and cropping overlap with the card's work. The batches come in the order the source
    would have drawn them, so a seed gives the same run. ``close()`` stops the thread."""

    def __init__(self, source: PictureCrops, batch: int, depth: int = 3):
        self.batch = batch
        self._prefetch = Prefetch(lambda: iter(lambda: source(batch), None), depth)  # the source never returns None: the pass ends only when closed
        self._feed = iter(self._prefetch)

    def __call__(self, batch: int) -> Tensor:
        if batch != self.batch:
            raise ValueError(f"this feed was made for batches of {self.batch}, not {batch}")
        return next(self._feed)

    def close(self) -> None:
        self._prefetch.close()
