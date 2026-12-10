"""Tag captions from an ONNX tagger: a model that scores a fixed vocabulary of tags for an image (WD-style taggers, Kagami-24k).

The pieces are separate so each can be replaced: ``TagVocabulary`` (the tag list), ``TagPreprocessor`` (image to the model's input), ``TagScorer``
(a batch of images to a score per tag: onnxruntime on the CPU, or the same graph run by torch on the card; see ``tag_scorers``), ``TagPolicy`` (which scores become tags), and ``TaggerCaptioner`` which joins them into a ``Captioner``.
The defaults follow Kagami-24k's card: 448 px, long side resized and centred on white, values in -1..1, BGR, a probability output.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .captioning import Captioner, register_captioner
from .tag_scorers import TagScorer, make_scorer  # noqa: F401 -- TagScorer is part of this module's surface

WEIGHTS = ("model_prob.onnx", "model.onnx")  # Kagami names its file the first way, the WD taggers the second
CHARACTER = 4
PREPROCESS = "preprocess.json"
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
    """RGB image -> float32 array a tagger takes. Three conventions are known.

    Kagami: long side to ``size`` (bicubic), centred on white, BGR, ``[3, size, size]`` scaled to -1..1.
    WD taggers: the same picture as ``[size, size, 3]`` (channels last) in 0..255.
    A model that ships ``preprocess.json`` (PixAI): the picture stretched to a ``size`` square, RGB, normalised as the file says.
    """

    RESAMPLE = {"nearest": 0, "bilinear": 2, "bicubic": 3}  # PIL.Image.Resampling values

    def __init__(self, size: int = 448, channels_last: bool = False, stretch: bool = False, resample: str = "bicubic",
                 mean: tuple[float, ...] = (0.5,) * 3, std: tuple[float, ...] = (0.5,) * 3):
        self.size, self.channels_last, self.stretch, self.resample = size, channels_last, stretch, resample
        self.mean, self.std = np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)

    def __call__(self, image) -> np.ndarray:
        from PIL import Image

        method = Image.Resampling(self.RESAMPLE[self.resample])
        image = image.convert("RGB")
        if self.stretch:
            canvas = image.resize((self.size, self.size), method)
        else:
            scale = self.size / max(image.size)
            width, height = max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale))
            canvas = Image.new("RGB", (self.size, self.size), (255, 255, 255))
            canvas.paste(image.resize((width, height), method), ((self.size - width) // 2, (self.size - height) // 2))
        pixels = np.asarray(canvas, dtype=np.float32)
        if self.channels_last:
            return np.ascontiguousarray(pixels[:, :, ::-1])
        if not self.stretch:
            pixels = pixels[:, :, ::-1]
        return np.ascontiguousarray(((pixels / 255.0 - self.mean) / self.std).transpose(2, 0, 1))

    @classmethod
    def for_input(cls, shape: list) -> TagPreprocessor:
        """The convention a model's input shape (batch, then 3 channels first or last, then the picture size) asks for."""
        last = len(shape) == 4 and shape[-1] == 3
        side = shape[1] if last else shape[-1]
        return cls(side if isinstance(side, int) and side > 0 else 448, channels_last=last)

    @classmethod
    def from_file(cls, path: Path) -> TagPreprocessor:
        """Read a ``preprocess.json``: a resize to a square, ``to_tensor`` and a ``normalize``. Any other stage is refused, not guessed."""
        stages = json.loads(Path(path).read_text(encoding="utf-8"))["stages"]
        known = {"resize", "to_tensor", "normalize"}
        if unknown := [st["type"] for st in stages if st["type"] not in known]:
            raise ValueError(f"{path}: the stage {unknown[0]!r} is not supported (only {', '.join(sorted(known))})")
        by_type = {st["type"]: st for st in stages}
        if set(by_type) != known or len(stages) != 3:
            raise ValueError(f"{path}: expected one resize, one to_tensor and one normalize stage")
        size = by_type["resize"]["size"]
        if not (isinstance(size, list) and len(size) == 2 and size[0] == size[1]):
            raise ValueError(f"{path}: the resize must go to a square, not {size!r}")
        method = by_type["resize"]["interpolation"]
        if method not in cls.RESAMPLE:
            raise ValueError(f"{path}: the interpolation {method!r} is not supported")
        norm = by_type["normalize"]
        return cls(int(size[0]), stretch=True, resample=method, mean=tuple(norm["mean"]), std=tuple(norm["std"]))


@dataclass
class TagPolicy:
    """Which scores become tags: a score above ``threshold`` (or the tag's own entry in ``strict``), in the chosen categories, minus ``exclude``."""

    threshold: float = 0.4
    strict: dict[str, float] = field(default_factory=dict)  # tag name -> its own threshold, for tags the model over-reports
    exclude: frozenset[str] = frozenset()
    categories: frozenset[int] = frozenset({0, CHARACTER})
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
    """Writes the tags above the policy's thresholds, characters first and then the most certain first, as ``a, b, c`` with spaces in place of underscores (kaomoji such as ``^_^`` keep theirs)."""

    def __init__(self, folder: str = "", threshold: float = 0.4, strict: str = "", exclude: str = "", categories: str = "0 4",
                 max_tags: int = 0, batch_size: int = 8, device: str = "cpu", runtime: str = "auto", release=None, **_ignored):
        folder = Path(folder).expanduser()
        weights = next((folder / name for name in WEIGHTS if (folder / name).is_file()), None)
        if weights is None or not (folder / TAGS).is_file():
            raise FileNotFoundError(f"the tagger folder {folder} must hold {' or '.join(WEIGHTS)} and {TAGS}")
        self.vocabulary = TagVocabulary.load(folder / TAGS)
        self.policy = TagPolicy(float(threshold), parse_strict(strict), parse_names(exclude),
                                frozenset(int(c) for c in categories.replace(",", " ").split()), int(max_tags))
        self._limits = self.policy.bind(self.vocabulary)
        self._scorer, self.notes = make_scorer(weights, device, runtime)
        spec = folder / PREPROCESS
        self._preprocess = TagPreprocessor.from_file(spec) if spec.is_file() else TagPreprocessor.for_input(self._scorer.input_shape)
        self._logits: bool | None = None
        self._release = release
        self.batch_size = max(1, int(batch_size))
        if len(self.vocabulary) != self._scorer.tag_count:
            raise ValueError(f"{TAGS} lists {len(self.vocabulary)} tags but the model scores {self._scorer.tag_count}")

    def tags(self, scores: np.ndarray) -> list[str]:
        chosen = np.flatnonzero(scores > self._limits)
        chosen = chosen[np.argsort(-scores[chosen], kind="stable")]
        chosen = np.concatenate([chosen[self.vocabulary.categories[chosen] == CHARACTER], chosen[self.vocabulary.categories[chosen] != CHARACTER]])
        if self.policy.max_tags:
            chosen = chosen[: self.policy.max_tags]
        return [spoken(self.vocabulary.names[i]) for i in chosen]

    def _probabilities(self, scores: np.ndarray) -> np.ndarray:
        """Scores as probabilities. A model exported without its sigmoid gives values outside 0..1 on its first batch (a probability cannot)."""
        if self._logits is None:
            self._logits = bool(scores.min() < 0.0 or scores.max() > 1.0)
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0))) if self._logits else scores

    def caption(self, image) -> str:
        return self.caption_batch([image])[0]

    def caption_batch(self, images: list) -> list[str]:
        scores = self._probabilities(self._scorer(np.stack([self._preprocess(image) for image in images])))
        return [", ".join(self.tags(row)) for row in scores]

    def close(self) -> None:
        if self._scorer is not None:
            self._scorer.close()
        self._scorer = None
        if self._release is not None:
            self._release(0)


register_captioner("tagger", TaggerCaptioner)
