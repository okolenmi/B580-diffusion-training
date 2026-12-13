"""Where the numbers of a score channel come from: measured from the pixels, read from a table, or read from a file beside each image."""

from __future__ import annotations

import csv
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from .library import ImageSet

MEASURE_SIDE = 512  # pictures are looked at no larger than this, so a measure does not depend on the file's resolution


class ScoreSource(ABC):
    @abstractmethod
    def read(self, images: ImageSet, progress: Callable[[int, int], None] | None = None) -> tuple[dict[str, float], list[str]]:
        """``(scores, problems)``: a number for every image the source knows, and what could not be read."""


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def laplacian_variance(gray: np.ndarray) -> float:
    lap = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return float(lap.var())


# name -> (function of the picture as float RGB in 0..1 of shape (h, w, 3), what the number says)
MEASURES: dict[str, tuple[Callable[[np.ndarray], float], str]] = {
    "brightness": (lambda rgb: float(luminance(rgb).mean()), "mean luminance, 0 black to 1 white"),
    "contrast": (lambda rgb: float(luminance(rgb).std()), "spread of the luminance"),
    "saturation": (lambda rgb: float(((rgb.max(-1) - rgb.min(-1)) / np.maximum(rgb.max(-1), 1e-6)).mean()), "mean colour saturation, 0 grey to 1 pure"),
    "warmth": (lambda rgb: float(rgb[..., 0].mean() - rgb[..., 2].mean()), "red minus blue, negative = cool"),
    "sharpness": (lambda rgb: math.log10(1.0 + 1e4 * laplacian_variance(luminance(rgb))), "log of the variance of the second derivative: more fine detail, higher"),
}


class Measured(ScoreSource):
    """A number computed from the picture itself. Exact and free of opinion, which makes it the way to check that a strength follows its score."""

    def __init__(self, measure: str):
        if measure not in MEASURES:
            raise ValueError(f"no measure {measure!r}; choose from {', '.join(MEASURES)}")
        self.measure = measure

    def read(self, images, progress=None):
        function, scores, problems = MEASURES[self.measure][0], {}, []
        for n, image_id in enumerate(images.ids, 1):
            try:
                with Image.open(images.paths[image_id]) as picture:
                    picture = picture.convert("RGB")
                    picture.thumbnail((MEASURE_SIDE, MEASURE_SIDE))
                    scores[image_id] = function(np.asarray(picture, dtype=np.float32) / 255.0)
            except Exception as error:  # noqa: BLE001 -- one unreadable picture must not stop the rest
                problems.append(f"{Path(images.paths[image_id]).name}: {error}")
            if progress:
                progress(n, len(images))
        return scores, problems


class FromTable(ScoreSource):
    """A CSV (``name,value`` per row, a header row allowed) or a JSON object (``{"name": value}``). A name is a file name with or without its
    extension, or the image's id."""

    def __init__(self, path: str):
        self.path = Path(path)

    def _rows(self) -> dict[str, float]:
        if not self.path.is_file():
            raise ValueError(f"the score file does not exist: {self.path}")
        text = self.path.read_text(encoding="utf-8-sig")
        if self.path.suffix.lower() == ".json":
            table = json.loads(text)
            if not isinstance(table, dict):
                raise ValueError("a JSON score file is one object of names and numbers")
            return {str(k): float(v) for k, v in table.items()}
        rows: dict[str, float] = {}
        for row in csv.reader(text.splitlines()):
            if len(row) >= 2:
                try:
                    rows[row[0].strip()] = float(row[1])
                except ValueError:
                    continue  # the header row
        return rows

    def read(self, images, progress=None):  # noqa: ARG002 -- the source interface
        table = self._rows()
        scores: dict[str, float] = {}
        used: set[str] = set()
        for image_id in images.ids:
            name = Path(images.paths[image_id]).name
            for key in (image_id, name, Path(name).stem):
                if key in table:
                    scores[image_id] = table[key]
                    used.add(key)
                    break
        unknown = len(table) - len(used)
        return scores, [f"{unknown} name(s) of the file match no image of this set"] if unknown else []


class Sidecar(ScoreSource):
    """A text file with one number beside each image (``a.png`` and ``a.score.txt``); ``suffix`` is what replaces the image's extension."""

    def __init__(self, suffix: str):
        if not suffix.startswith(".") or "/" in suffix or "\\" in suffix:
            raise ValueError("the suffix of a score file starts with a dot, like .score.txt")
        self.suffix = suffix

    def read(self, images, progress=None):  # noqa: ARG002 -- the source interface
        scores, problems = {}, []
        for image_id in images.ids:
            file = Path(images.paths[image_id])
            sidecar = file.with_name(file.stem + self.suffix)
            if not sidecar.is_file():
                continue
            try:
                scores[image_id] = float(sidecar.read_text(encoding="utf-8").strip().split()[0])
            except (ValueError, IndexError):
                problems.append(f"{sidecar.name} does not hold a number")
        return scores, problems
