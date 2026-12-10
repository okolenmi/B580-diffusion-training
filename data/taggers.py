"""Tag captions from an ONNX tagger: a model that scores a fixed vocabulary of tags for an image (WD taggers, PixAI, Camie, Kagami-24k).

The pieces are separate so each can be replaced: ``TagVocabulary`` (the tag list), ``TagPreprocessor`` (image to the model's input), ``TagScorer``
(a batch of images to a score per tag: onnxruntime on the CPU, or the same graph run by torch on the card; see ``tag_scorers``), ``TagPolicy`` (which scores become tags), and ``TaggerCaptioner`` which joins them into a ``Captioner``.
``TaggerFiles`` finds which model a folder holds; ``TagPreprocessor`` has one named constructor per input convention.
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
CAMIE_META = "*metadata.json"
# Camie writes category words; they get the numbers the csv taggers use (danbooru's, 9 for the rating as WD does; year is ours).
CAMIE_CATEGORIES = {"general": 0, "artist": 1, "copyright": 3, "character": CHARACTER, "meta": 5, "rating": 9, "year": 10}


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

    @classmethod
    def load_camie(cls, path: Path) -> TagVocabulary:
        """Camie's metadata json: ``dataset_info.tag_mapping`` holds ``idx_to_tag`` (output index -> name) and ``tag_to_category`` (name -> category word)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        mapping = data.get("dataset_info", {}).get("tag_mapping", data)
        if "idx_to_tag" not in mapping:
            raise ValueError(f"{path}: no idx_to_tag (expected dataset_info.tag_mapping.idx_to_tag)")
        order = sorted(mapping["idx_to_tag"], key=int)
        if [int(k) for k in order] != list(range(len(order))):
            raise ValueError(f"{path}: the tag indices are not 0..{len(order) - 1}")
        names = [mapping["idx_to_tag"][k] for k in order]
        words = mapping.get("tag_to_category", {})
        unknown = {words.get(n, "general") for n in names} - set(CAMIE_CATEGORIES)
        if unknown:
            raise ValueError(f"{path}: unknown categories {sorted(unknown)}")
        return cls(names, [CAMIE_CATEGORIES[words.get(n, "general")] for n in names])

    def __len__(self) -> int:
        return len(self.names)


class TagPreprocessor:
    """RGB image -> the float32 array a tagger takes. The conventions differ per model, so each is a named constructor:

    ``kagami``: long side to ``size`` (bicubic), centred on white, BGR, ``[3, size, size]`` scaled to -1..1.
    ``wd``: the same picture as ``[size, size, 3]`` (channels last) in 0..255.
    ``camie``: 512 px, lanczos, centred on (124, 116, 104), RGB, ImageNet mean and std.
    ``from_file``: a model that ships ``preprocess.json`` (PixAI): stretched to a square, RGB, normalised as the file says.
    """

    RESAMPLE = {"nearest": 0, "lanczos": 1, "bilinear": 2, "bicubic": 3}  # PIL.Image.Resampling values
    IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def __init__(self, size: int = 448, *, stretch: bool = False, pad_color: tuple[int, int, int] = (255, 255, 255), resample: str = "bicubic",
                 bgr: bool = False, channels_last: bool = False, normalize: tuple[tuple[float, ...], tuple[float, ...]] | None = None):
        """``normalize`` is (mean, std) of the 0..1 picture; None leaves the values 0..255."""
        self.size, self.stretch, self.pad_color, self.resample = size, stretch, pad_color, resample
        self.bgr, self.channels_last = bgr, channels_last
        self.normalize = None if normalize is None else (np.asarray(normalize[0], dtype=np.float32), np.asarray(normalize[1], dtype=np.float32))

    def __call__(self, image) -> np.ndarray:
        from PIL import Image

        method = Image.Resampling(self.RESAMPLE[self.resample])
        image = image.convert("RGB")
        if self.stretch:
            canvas = image.resize((self.size, self.size), method)
        else:
            scale = self.size / max(image.size)
            width, height = max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale))
            canvas = Image.new("RGB", (self.size, self.size), self.pad_color)
            canvas.paste(image.resize((width, height), method), ((self.size - width) // 2, (self.size - height) // 2))
        pixels = np.asarray(canvas, dtype=np.float32)
        if self.bgr:
            pixels = pixels[:, :, ::-1]
        if self.normalize is not None:
            pixels = (pixels / 255.0 - self.normalize[0]) / self.normalize[1]
        return np.ascontiguousarray(pixels if self.channels_last else pixels.transpose(2, 0, 1))

    @classmethod
    def kagami(cls, size: int = 448) -> TagPreprocessor:
        return cls(size, bgr=True, normalize=((0.5,) * 3, (0.5,) * 3))

    @classmethod
    def wd(cls, size: int = 448) -> TagPreprocessor:
        return cls(size, bgr=True, channels_last=True)

    @classmethod
    def camie(cls) -> TagPreprocessor:
        return cls(512, pad_color=(124, 116, 104), resample="lanczos", normalize=cls.IMAGENET)

    @classmethod
    def for_input(cls, shape: list) -> TagPreprocessor:
        """WD or Kagami, by the model's input shape (batch, then 3 channels first or last, then the picture size)."""
        last = len(shape) == 4 and shape[-1] == 3
        side = shape[1] if last else shape[-1]
        size = side if isinstance(side, int) and side > 0 else 448
        return cls.wd(size) if last else cls.kagami(size)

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
        return cls(int(size[0]), stretch=True, resample=method, normalize=(tuple(norm["mean"]), tuple(norm["std"])))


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
        for index, written in enumerate(vocabulary.names):
            name = written.replace(" ", "_")  # the lists parse_names and parse_strict make use underscores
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


@dataclass
class TaggerFiles:
    """What a tagger folder holds: the model, its tag list, how its input is prepared (None: from the model's input shape) and which
    output carries the scores. Two layouts are known: ``model_prob.onnx`` or ``model.onnx`` with ``selected_tags.csv`` (Kagami, WD,
    PixAI, with an optional ``preprocess.json``), and Camie's ``*.onnx`` with ``*metadata.json``."""

    weights: Path
    vocabulary: TagVocabulary
    preprocess: TagPreprocessor | None = None
    output: int = 0

    @classmethod
    def find(cls, folder: Path) -> TaggerFiles:
        weights = next((folder / name for name in WEIGHTS if (folder / name).is_file()), None)
        if weights is not None and (folder / TAGS).is_file():
            spec = folder / PREPROCESS
            return cls(weights, TagVocabulary.load(folder / TAGS), TagPreprocessor.from_file(spec) if spec.is_file() else None)
        meta, model = next(iter(sorted(folder.glob(CAMIE_META))), None), next(iter(sorted(folder.glob("*.onnx"))), None)
        if meta is not None and model is not None:
            return cls(model, TagVocabulary.load_camie(meta), TagPreprocessor.camie(), output=1)  # the second output is the refined one
        raise FileNotFoundError(f"the tagger folder {folder} must hold {' or '.join(WEIGHTS)} and {TAGS} (Kagami, WD, PixAI), or a .onnx and a {CAMIE_META} (Camie)")


class TaggerCaptioner(Captioner):
    """Writes the tags above the policy's thresholds, characters first and then the most certain first, as ``a, b, c`` with spaces in place of underscores (kaomoji such as ``^_^`` keep theirs)."""

    def __init__(self, folder: str = "", threshold: float = 0.4, strict: str = "", exclude: str = "", categories: str = "0 4",
                 max_tags: int = 0, batch_size: int = 8, device: str = "cpu", runtime: str = "auto", release=None, **_ignored):
        files = TaggerFiles.find(Path(folder).expanduser())
        self.vocabulary = files.vocabulary
        self.policy = TagPolicy(float(threshold), parse_strict(strict), parse_names(exclude),
                                frozenset(int(c) for c in categories.replace(",", " ").split()), int(max_tags))
        self._limits = self.policy.bind(self.vocabulary)
        self._scorer, self.notes = make_scorer(files.weights, device, runtime, files.output)
        self._preprocess = files.preprocess or TagPreprocessor.for_input(self._scorer.input_shape)
        self._logits: bool | None = None
        self._release = release
        self.batch_size = max(1, int(batch_size))
        if len(self.vocabulary) != self._scorer.tag_count:
            raise ValueError(f"the tag list has {len(self.vocabulary)} tags but the model scores {self._scorer.tag_count}")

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
