"""A concept that cannot be measured, as two sides: pictures that have it (+1) and pictures that show the opposite or do without it (-1)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .library import ImageSet


def terms_of(text: str) -> list[str]:
    """Terms separated by commas or new lines."""
    return [t.strip() for t in re.split(r"[,\n]", text) if t.strip()]


def matcher(terms: Iterable[str]):
    """A test for a caption: true when it holds one of the terms as a whole word or phrase, whatever the case."""
    pattern = "|".join(rf"(?<![\w-]){re.escape(t)}(?![\w-])" for t in terms)
    found = re.compile(pattern, re.IGNORECASE).search if pattern else (lambda _text: None)
    return lambda text: found(text) is not None


@dataclass(frozen=True)
class Labelled:
    scores: dict[str, float]
    positive: int
    negative: int
    neutral: int
    conflicts: int

    def summary(self) -> str:
        text = f"{self.positive} positive, {self.negative} negative, {self.neutral} neutral"
        return text + (f"; {self.conflicts} had both and stay neutral" if self.conflicts else "")


class Sides:
    """Which side each picture is on: by words of its caption, by membership in a set of the library, or both (either puts a picture on a side).
    A picture on both sides stays neutral. ``rest`` is where the others go: ``neutral`` (they teach nothing), ``negative`` or ``positive``."""

    def __init__(self, positive_terms: Iterable[str] = (), negative_terms: Iterable[str] = (), positive_ids: Iterable[str] = (),
                 negative_ids: Iterable[str] = (), rest: str = "neutral"):
        if rest not in ("neutral", "negative", "positive"):
            raise ValueError(f"rest is neutral, negative or positive, got {rest!r}")
        self.positive_terms, self.negative_terms = list(positive_terms), list(negative_terms)
        self.positive_ids, self.negative_ids, self.rest = set(positive_ids), set(negative_ids), rest

    def label(self, images: ImageSet, channel: str = "text") -> Labelled:
        has_positive, has_negative = matcher(self.positive_terms), matcher(self.negative_terms)
        scores: dict[str, float] = {}
        conflicts = 0
        for image_id in images.ids:
            caption = images.caption(image_id, channel)
            plus = image_id in self.positive_ids or has_positive(caption)
            minus = image_id in self.negative_ids or has_negative(caption)
            if plus and minus:
                conflicts += 1
                scores[image_id] = 0.0
            else:
                scores[image_id] = 1.0 if plus else -1.0 if minus else {"neutral": 0.0, "negative": -1.0, "positive": 1.0}[self.rest]
        values = list(scores.values())
        return Labelled(scores, values.count(1.0), values.count(-1.0), values.count(0.0), conflicts)
