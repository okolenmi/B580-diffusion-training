"""Random crops of picture files at their own pixel scale, as tensors in [-1, 1]."""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor

MAX_SIDE = 1536  # larger pictures are shrunk once on reading so a handful of them stay in memory


class PictureCrops:
    """``__call__(batch)`` draws ``batch`` crops of ``crop`` x ``crop`` pixels (a flip at random) from random pictures; ``fixed(n)`` always returns the same ``n``."""

    def __init__(self, paths: Sequence[str], crop: int, seed: int = 0, keep: int = 48):
        if not paths:
            raise ValueError("no pictures to draw crops from")
        self.paths, self.crop, self.keep = list(paths), crop, keep
        self.generator = np.random.default_rng(seed)
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _picture(self, path: str) -> np.ndarray:
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        with Image.open(path) as image:
            image = image.convert("RGB")
            scale = min(1.0, MAX_SIDE / max(image.size))
            floor = self.crop / min(image.size)  # a picture smaller than the crop is enlarged to fit it
            factor = max(scale, floor)
            if factor != 1.0:
                image = image.resize((max(self.crop, round(image.width * factor)), max(self.crop, round(image.height * factor))), Image.LANCZOS)
            array = np.asarray(image)
        self.cache[path] = array
        if len(self.cache) > self.keep:
            self.cache.popitem(last=False)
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
        picks = self.generator.integers(0, len(self.paths), batch)
        return self._tensor([self._crop(self.paths[i], self.generator, bool(self.generator.integers(0, 2))) for i in picks])

    def fixed(self, count: int, seed: int = 1234) -> Tensor:
        rng = np.random.default_rng(seed)
        return self._tensor([self._crop(self.paths[i % len(self.paths)], rng, False) for i in range(count)])
