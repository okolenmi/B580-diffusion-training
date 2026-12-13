"""Numeric scores of images, and the adapter strength each image trains at.

A *score* is one number per image in a named channel of the library (how bright, how well drawn, how much of a style). ``Strengths`` turns the
scores of a channel into the multiplier of the adapter for each image: the adapter is applied to that image at ``multiplier`` times its normal
strength, so what the score measures is what the strength comes to mean. The saved adapter holds the weights at strength 1; at generation the
strength is set to the multiplier the score asks for.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from typing import TYPE_CHECKING

from .ids import image_of

if TYPE_CHECKING:
    import torch

CHANNEL = re.compile(r"[a-z][a-z0-9_]{0,31}")
NORMALISE = ("linear", "rank")


def check_channel(name: str) -> str:
    if not CHANNEL.fullmatch(name):
        raise ValueError(f"a score channel is a lowercase name of letters, digits and _ (up to 32), got {name!r}")
    return name


def ranks(values: Mapping[str, float]) -> dict[str, float]:
    """Each value's place among the others, 0 for the smallest and 1 for the largest; ties share their mean place."""
    order = sorted(values, key=values.__getitem__)
    out: dict[str, float] = {}
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for key in order[start:end + 1]:
            out[key] = ((start + end) / 2) / max(len(order) - 1, 1)
        start = end + 1
    return out


def median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


@dataclass(frozen=True)
class StrengthSpec:
    """How scores become strengths. ``middle`` is the score of what the model already does, which gets ``at_middle`` (0: the plain model); a score at ``low`` or ``high`` (or beyond) is ``limit`` away from
    it, below or above. ``None`` for a point takes it from the data: the median, the smallest, the largest. ``rank`` replaces every score by its
    place among the images (0..1) first, so a few extreme scores do not squeeze the rest and ``middle``, ``low`` and ``high`` are places."""

    middle: float | None = None
    low: float | None = None
    high: float | None = None
    at_middle: float = 0.0
    limit: float = 1.0
    normalise: str = "linear"
    balance: bool = False  # weight the loss so the two sides of the middle pull equally (see ``Strengths.loss_weights``)

    def __post_init__(self) -> None:
        if self.normalise not in NORMALISE:
            raise ValueError(f"normalise is one of {NORMALISE}, got {self.normalise!r}")
        if not math.isfinite(self.limit) or self.limit == 0 or not math.isfinite(self.at_middle):
            raise ValueError("the limit must be a number other than 0 (a negative one turns the direction round) and at_middle a number")
        known = [v for v in (self.low, self.middle, self.high) if v is not None]
        if known != sorted(known) or len(set(known)) != len(known):
            raise ValueError("the points must rise: low below middle below high")

    def to_dict(self) -> dict:
        return {"middle": self.middle, "low": self.low, "high": self.high, "at_middle": self.at_middle, "limit": self.limit, "normalise": self.normalise, "balance": self.balance}


class Strengths:
    """The multiplier of each image of a dataset. Images without a score train at ``at_middle``."""

    def __init__(self, scores: Mapping[str, float], spec: StrengthSpec, channel: str = "score", reference: Iterable[float] = ()):
        """``reference``: scores of pictures the model itself draws; their median is the middle (``spec.middle`` must then be empty)."""
        reference = list(reference)
        if reference and spec.middle is not None:
            raise ValueError("the middle is either given or taken from the reference pictures, not both")
        if not scores:
            raise ValueError(f"no image has a score in {channel!r}")
        bad = [k for k, v in scores.items() if not math.isfinite(v)]
        if bad:
            raise ValueError(f"the score of {bad[0]} is not a number")
        self.spec, self.channel = spec, channel
        used = ranks(scores) if spec.normalise == "rank" else dict(scores)
        values = list(used.values())
        if min(values) == max(values):
            raise ValueError(f"every image has the same score in {channel!r}: there is nothing to scale by")
        self.low = min(values) if spec.low is None else spec.low
        self.middle = self._middle(scores, reference) if spec.middle is None else spec.middle
        self.high = max(values) if spec.high is None else spec.high
        if not self.low < self.middle < self.high:
            raise ValueError(f"the points of {channel!r} must rise, got low {self.low:g}, middle {self.middle:g}, high {self.high:g}; "
                             f"choose a middle between the extremes of the scores")
        self._by_image = {k: self.multiplier(v) for k, v in used.items()}
        self._weights = self._balance() if spec.balance else {}

    def _balance(self) -> dict[str, float]:
        """Loss weights that make what the images share cancel. An offset every image has in common (the dataset's style against the model's) adds a gradient
        proportional to the strength; the adapter can only follow the direction of the score when the weighted strengths sum to zero, which equal numbers
        of images on both sides give only when the sides are equally strong. Both sides present is required."""
        up = sum(m for m in self._by_image.values() if m > 0)
        down = -sum(m for m in self._by_image.values() if m < 0)
        if up <= 0 or down <= 0:
            raise ValueError("balancing needs images with a positive and images with a negative strength")
        weights = {k: (up + down) / (2 * up) if m > 0 else (up + down) / (2 * down) if m < 0 else 1.0 for k, m in self._by_image.items()}
        mean = sum(weights.values()) / len(weights)
        return {k: w / mean for k, w in weights.items()}

    def loss_weights(self, samples: Iterable[str]) -> torch.Tensor | None:
        """One loss weight per sample (None without balancing)."""
        if not self._weights:
            return None
        import torch

        return torch.tensor([self._weights.get(image_of(s), 1.0) for s in samples], dtype=torch.float32)

    def _middle(self, scores: Mapping[str, float], reference: list[float]) -> float:
        values = list(scores.values())
        if not reference:
            return 0.5 if self.spec.normalise == "rank" else median(values)
        where = median(reference)
        if self.spec.normalise == "linear":
            return where
        return (sum(1 for v in values if v < where) + 0.5 * sum(1 for v in values if v == where)) / len(values)  # the reference's place among the images

    def multiplier(self, score: float) -> float:
        """The strength a score asks for, on the scale ``score`` was normalised to."""
        side = (score - self.middle) / ((self.high - self.middle) if score >= self.middle else (self.middle - self.low))
        return self.spec.at_middle + self.spec.limit * max(-1.0, min(1.0, side))

    def of(self, sample: str) -> float:
        return self._by_image.get(image_of(sample), self.spec.at_middle)

    def for_samples(self, samples: Iterable[str]) -> torch.Tensor:
        """One strength per sample of a batch, in its order."""
        import torch  # here and not at the top: the library imports this module for the channel names, and the server runs without torch

        return torch.tensor([self.of(s) for s in samples], dtype=torch.float32)

    def covered(self, ids: Iterable[str]) -> tuple[int, int]:
        """How many of ``ids`` have a score, and how many there are."""
        ids = list(ids)
        return sum(1 for i in ids if i in self._by_image), len(ids)

    def idle_share(self, below: float = 0.1) -> float:
        """The share of the scored images whose strength is closer to 0 than ``below``: the adapter is nearly switched off for them, so they teach it almost nothing."""
        return sum(1 for m in self._by_image.values() if abs(m) < below) / len(self._by_image)

    def summary(self) -> dict:
        """What a saved adapter says about its strengths: the channel, the points on the score's own scale and the range of strengths."""
        strengths = self._by_image.values()
        return {"channel": self.channel, **self.spec.to_dict(), "low": self.low, "middle": self.middle, "high": self.high,
                "strength_min": round(min(strengths), 4), "strength_max": round(max(strengths), 4), "images": len(self._by_image)}
