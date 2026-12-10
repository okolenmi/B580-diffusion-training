"""Tag captions from an ONNX tagger: a model that scores a fixed vocabulary of tags for an image (WD-style taggers, Kagami-24k).

The pieces are separate so each can be replaced: ``TagVocabulary`` (the tag list), ``TagPreprocessor`` (image to the model's input), ``TagScorer``
(a batch of images to a score per tag: onnxruntime on the CPU, or the same graph run by torch on the card; see ``tag_scorers``), ``TagPolicy`` (which scores become tags), and ``TaggerCaptioner`` which joins them into a ``Captioner``.
The defaults follow Kagami-24k's card: 448 px, long side resized and centred on white, values in -1..1, BGR, a probability output.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .captioning import Captioner, register_captioner
from .tag_scorers import TagScorer, make_scorer  # noqa: F401 -- TagScorer is part of this module's surface

WEIGHTS = "model_prob.onnx"
TAGS = "selected_tags.csv"


# Face tags made of punctuation: their underscore is part of the tag, not a space.
KAOMOJI = frozenset({"0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9", ">_o", "@_@", "^_^",
                     "o_o", "u_u", "x_x", "|_|", "||_||"})


def spoken(name: str) -> str:
    """A vocabulary name as caption text: underscores become spaces, except inside a kaomoji."""
    return name if name in KAOMOJI else name.replace("_", " ")


class TagVocabulary:
    """The names and categories of the model's outputs, in output order (``selected_tags.csv``: columns ``name`` and ``category``)."""

    def __init__(self, names: list[str], categories: list[int]):
        self.names, self.categories = names, np.asarray(categories, dtype=np.int64)

    @classmethod
    def load(cls, path: Path) -> TagVocabulary:
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if not rows or "name" not in rows[0]:
            raise ValueError(f"{path}: expected a csv with a 'name' column")
        return cls([r["name"] for r in rows], [int(r.get("category") or 0) for r in rows])

    def __len__(self) -> int:
        return len(self.names)


class TagPreprocessor:
    """RGB image -> float32 ``[3, size, size]``: long side to ``size`` (bicubic), centred on white, scaled to -1..1, channels reversed (BGR)."""

    def __init__(self, size: int = 448):
        self.size = size

    def __call__(self, image) -> np.ndarray:
        from PIL import Image

        scale = self.size / max(image.size)
        width, height = max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale))
        canvas = Image.new("RGB", (self.size, self.size), (255, 255, 255))
        canvas.paste(image.convert("RGB").resize((width, height), Image.BICUBIC), ((self.size - width) // 2, (self.size - height) // 2))
        pixels = np.asarray(canvas, dtype=np.float32) / 255.0
        return np.ascontiguousarray(((pixels - 0.5) / 0.5)[:, :, ::-1].transpose(2, 0, 1))


@dataclass
class TagPolicy:
    """Which scores become tags: a score above ``threshold`` (or the tag's own entry in ``strict``), in the chosen categories, minus ``exclude``."""

    threshold: float = 0.4
    strict: dict[str, float] = field(default_factory=dict)  # tag name -> its own threshold, for tags the model over-reports
    exclude: frozenset[str] = frozenset()
    categories: frozenset[int] = frozenset({0})
    max_tags: int = 0  # 0 = no limit

    def bind(self, vocabulary: TagVocabulary) -> np.ndarray:
        """The per-tag threshold vector; ``inf`` for a tag that can never be written."""
        limits = np.full(len(vocabulary), self.threshold, dtype=np.float32)
        for index, name in enumerate(vocabulary.names):
            if name in self.strict:
                limits[index] = self.strict[name]
            if name in self.exclude or vocabulary.categories[index] not in self.categories:
                limits[index] = np.inf
        return limits


def parse_names(text: str) -> frozenset[str]:
    """``"looking at viewer, solo"`` -> the names with spaces as underscores, as the vocabulary writes them."""
    return frozenset(part.strip().replace(" ", "_") for part in (text or "").split(",") if part.strip())


def parse_strict(text: str) -> dict[str, float]:
    """``"looking at viewer=0.85, solo=0.6"`` -> ``{"looking_at_viewer": 0.85, "solo": 0.6}``."""
    found: dict[str, float] = {}
    for part in (text or "").split(","):
        if part.strip():
            name, _, value = part.rpartition("=")
            if not name.strip():
                raise ValueError(f"expected 'tag=threshold', got {part.strip()!r}")
            found[name.strip().replace(" ", "_")] = float(value)
    return found


class TaggerCaptioner(Captioner):
    """Writes the tags above the policy's thresholds, most certain first, as ``a, b, c`` with spaces in place of underscores (kaomoji such as ``^_^`` keep theirs)."""

    def __init__(self, folder: str = "", threshold: float = 0.4, strict: str = "", exclude: str = "", categories: str = "0",
                 max_tags: int = 0, batch_size: int = 8, device: str = "cpu", runtime: str = "auto", release=None, **_ignored):
        folder = Path(folder).expanduser()
        for name in (WEIGHTS, TAGS):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"the tagger folder {folder} has no {name}; folder must be the folder that holds {WEIGHTS} and {TAGS}")
        self.vocabulary = TagVocabulary.load(folder / TAGS)
        self.policy = TagPolicy(float(threshold), parse_strict(strict), parse_names(exclude),
                                frozenset(int(c) for c in categories.replace(",", " ").split()), int(max_tags))
        self._limits = self.policy.bind(self.vocabulary)
        self._preprocess = TagPreprocessor()
        self._scorer, self.notes = make_scorer(folder / WEIGHTS, device, runtime)
        self._release = release
        self.batch_size = max(1, int(batch_size))
        if len(self.vocabulary) != self._scorer.tag_count:
            raise ValueError(f"{TAGS} lists {len(self.vocabulary)} tags but the model scores {self._scorer.tag_count}")

    def tags(self, scores: np.ndarray) -> list[str]:
        chosen = np.flatnonzero(scores > self._limits)
        chosen = chosen[np.argsort(-scores[chosen], kind="stable")]
        if self.policy.max_tags:
            chosen = chosen[: self.policy.max_tags]
        return [spoken(self.vocabulary.names[i]) for i in chosen]

    def caption(self, image) -> str:
        return self.caption_batch([image])[0]

    def caption_batch(self, images: list) -> list[str]:
        scores = self._scorer(np.stack([self._preprocess(image) for image in images]))
        return [", ".join(self.tags(row)) for row in scores]

    def close(self) -> None:
        if self._scorer is not None:
            self._scorer.close()
        self._scorer = None
        if self._release is not None:
            self._release(0)


register_captioner("tagger", TaggerCaptioner)
