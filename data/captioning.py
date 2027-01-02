"""Captions for images that have none: a caption model run over a set, written into the library.

``Captioner`` is the one interface a caption model implements; nothing here knows which one wrote a caption.
"""

from __future__ import annotations

import re
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .images import open_rgb
from .library import ImageLibrary, ImageSet


class Captioner(ABC):
    batch_size = 1  # how many images one ``caption_batch`` call should get; a model that gains from batching raises it
    lists_tags = False  # its text is a comma-separated tag list, so a length limit drops whole tags; else whole sentences

    @abstractmethod
    def caption(self, image) -> str:
        """A caption for one RGB PIL image; empty when the model said nothing."""

    def caption_batch(self, images: list) -> list[str]:
        """One caption per image, in order. A model that runs images together overrides this and answers ``caption`` through it."""
        return [self.caption(image) for image in images]

    def close(self) -> None:
        """Release the model."""


class TransformersCaptioner(Captioner):
    """Any Hugging Face ``image-to-text`` model (BLIP, GIT, ...) run locally; transformers is imported only when used."""

    def __init__(self, model_id: str = "Salesforce/blip-image-captioning-base", device: str = "cpu", max_new_tokens: int = 40, **_ignored):
        try:
            from transformers import pipeline
        except ImportError as error:
            raise RuntimeError(f"the 'transformers' captioner needs the transformers package (pip install transformers): {error}") from error
        self._tokens = int(max_new_tokens)
        self._pipe = pipeline("image-to-text", model=model_id, device=device)

    def caption(self, image) -> str:
        out = self._pipe(image, max_new_tokens=self._tokens)
        return (out[0].get("generated_text") or "").strip() if out else ""

    def close(self) -> None:
        self._pipe = None


def shorten(text: str, room: int, tags: bool) -> str:
    """The first whole units of ``text`` that fit ``room`` characters: the tags of a tag list, else sentences. A first sentence that is too
    long on its own is cut at a comma, else at a word."""
    if len(text) <= room:
        return text
    head = text[:room + 1]
    if not tags:
        ends = [match.start() for match in re.finditer(r"(?<=[.!?])\s", head)]
        if ends:
            return head[:ends[-1]]
    comma = head.rfind(",")
    if tags or comma > 0:
        return head[:max(comma, 0)]
    return head[:max(head.rfind(" "), 0)]


def _trigger_words(prefix: str, suffix: str) -> list[str]:
    return [words.strip().rstrip(" ,") for words in (prefix, suffix)]


def text_room(max_length: int, prefix: str = "", suffix: str = "") -> int:
    """The characters left for the model's text in a caption of at most ``max_length``; ValueError when the trigger words fill it."""
    room = max_length - sum(len(words) + 2 for words in _trigger_words(prefix, suffix) if words)
    if room <= 0:
        raise ValueError(f"a maximum length of {max_length} leaves no room beside the prefix and suffix")
    return room


def clean_caption(text: str, prefix: str = "", suffix: str = "", lowercase: bool = False, max_length: int = 0, tags: bool = False) -> str:
    """Whitespace collapsed, the model's text shortened to fit ``max_length`` characters with the trigger words (0 = no limit), a trailing
    divider dropped, the text optionally lowercased, trigger words around it. Nothing from the model stays empty: a bare prefix is not a caption."""
    text = " ".join((text or "").split())
    if max_length:
        text = shorten(text, text_room(max_length, prefix, suffix), tags)
    text = text.rstrip(" .,")
    if not text:
        return ""
    if lowercase:
        text = text.lower()
    before, after = _trigger_words(prefix, suffix)
    return ", ".join(part for part in (before, text, after) if part)


@dataclass
class CaptionReport:
    total: int = 0
    captioned: int = 0
    kept: int = 0
    unreadable: int = 0
    failed: int = 0  # images the model raised on, one by one
    empty: int = 0
    cancelled: bool = False
    written: dict[str, str] = field(default_factory=dict)  # image id -> caption
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        bits = [f"{self.captioned} captioned of {self.total}"]
        bits += [f"{n} {label}" for label, n in (("kept as they were", self.kept), ("model said nothing", self.empty),
                                                  ("unreadable", self.unreadable), ("failed", self.failed)) if n]
        return "; ".join(bits + (["stopped early"] if self.cancelled else []) + ([f"first error: {self.errors[0]}"] if self.errors else []))


MODEL_FAILURES = 3  # images in a row the model may fail on before the run gives up


class CaptionPass:
    """One run of a captioner over a set: reads images, hands them to the model in batches, writes what comes back, keeps the report."""

    def __init__(self, library: ImageLibrary, images: ImageSet, captioner: Captioner, *, channel: str, prefix: str, suffix: str,
                 lowercase: bool, max_length: int, commit_every: int):
        self.library, self.images, self.captioner, self.channel = library, images, captioner, channel
        self.tidy = lambda raw: clean_caption(raw, prefix, suffix, lowercase, max_length, captioner.lists_tags)
        self.commit_every = commit_every
        self.report = CaptionReport(total=len(images))
        self.queue: list[tuple[str, Any]] = []  # images read and waiting for the model
        self._uncommitted = 0
        self._streak = 0  # model failures in a row: a model that fails on every image is broken, not the images

    def add(self, image_id: str) -> None:
        """Read one image into the queue, and run the model when a batch is full."""
        try:
            self.queue.append((image_id, open_rgb(self.images.paths[image_id])))
        except Exception as error:  # noqa: BLE001 -- one bad image must not end the run
            self._fail(image_id, error)
        if len(self.queue) >= max(1, self.captioner.batch_size):
            self.flush()

    def flush(self) -> None:
        batch, self.queue = self.queue, []
        if not batch:
            return
        try:
            texts = self.captioner.caption_batch([image for _, image in batch])
        except Exception:  # noqa: BLE001 -- a failed batch is retried image by image, so one bad image costs only itself
            for image_id, image in batch:
                try:
                    self._settle(image_id, self.captioner.caption(image))
                    self._streak = 0
                except Exception as error:  # noqa: BLE001
                    self._fail(image_id, error, model=True)
                    if self._streak >= MODEL_FAILURES:
                        raise RuntimeError(f"the captioner failed on {self._streak} images in a row, so the run stops; the first error: {self.report.errors[0]}") from error
            return
        self._streak = 0
        for (image_id, _), raw in zip(batch, texts, strict=True):
            self._settle(image_id, raw)

    def finish(self) -> CaptionReport:
        self.library.commit()
        return self.report

    def _settle(self, image_id: str, raw: str) -> None:
        text = self.tidy(raw)
        if not text:
            self.report.empty += 1
            return
        self.library.set_caption(image_id, text, self.channel, commit=False)
        self.report.written[image_id] = text
        self.report.captioned += 1
        self._uncommitted += 1
        if self._uncommitted >= self.commit_every:
            self.library.commit()
            self._uncommitted = 0

    def _fail(self, image_id: str, error: Exception, model: bool = False) -> None:
        if model:
            self.report.failed += 1
            self._streak += 1
        else:
            self.report.unreadable += 1
        if len(self.report.errors) < 10:
            frame = traceback.extract_tb(error.__traceback__)[-1] if error.__traceback__ else None
            where = f" [{Path(frame.filename).name}:{frame.lineno}]" if frame else ""
            self.report.errors.append(f"{Path(self.images.paths[image_id]).name}: {type(error).__name__}: {str(error)[:300]}{where}")


def caption_images(library: ImageLibrary, images: ImageSet, captioner: Captioner, *, channel: str = "text", overwrite: bool = False,
                   prefix: str = "", suffix: str = "", lowercase: bool = False, max_length: int = 0, limit: int | None = None,
                   should_stop: Callable[[], bool] | None = None, progress: Callable[[int, int], None] | None = None,
                   commit_every: int = 20) -> CaptionReport:
    """Caption the images of ``images`` into ``channel``. Only empty captions are written unless ``overwrite``, so a rerun
    resumes; what is done is committed as it goes, so stopping keeps it."""
    run = CaptionPass(library, images, captioner, channel=channel, prefix=prefix, suffix=suffix, lowercase=lowercase, max_length=max_length,
                      commit_every=commit_every)
    report = run.report
    try:
        for done, image_id in enumerate(images.ids, 1):
            if should_stop is not None and should_stop():
                report.cancelled = True
                break
            if limit is not None and report.captioned + len(run.queue) >= limit:
                break
            if images.caption(image_id, channel).strip() and not overwrite:
                report.kept += 1
            else:
                run.add(image_id)
            if progress:
                progress(done, len(images))
        run.flush()
    finally:
        run.finish()
    return report
