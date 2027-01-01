"""ImageLibraries port -- the image libraries (images + captions + sets) that training nodes open.

One library per dataset name. Images stay where they are on disk; a library keeps their identity (content hash),
size and captions. Answers are plain documents shaped for the Datasets page (docs/contracts/datasets.md).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ImageScope:
    """Which images an operation works on: ``ids``, or when None everything the set, search and missing-caption filter select."""

    ids: tuple[str, ...] | None = None
    set_name: str = "all"
    query: str = ""
    missing: str = ""


class ImageLibraries(ABC):
    @abstractmethod
    def summaries(self) -> list[dict]:
        """``{name, images, bytes, sets: {name: count}, captioned: {channel: count}, orientation: {portrait, square, landscape}, covers: [image id], caches: [{vae, files, bytes}]}`` per library."""

    @abstractmethod
    def create(self, name: str) -> dict:
        """A new empty library. Raises ``DatasetAlreadyExistsError`` / ``InvalidQueryError`` (unusable name)."""

    @abstractmethod
    def delete(self, name: str) -> None:
        """Remove the library and its caches (never the image files). Raises ``DatasetNotFoundError``."""

    @abstractmethod
    def page(self, name: str, *, set_name: str, query: str, missing: str, offset: int, limit: int) -> dict:
        """``{total, items: [{id, width, height, bytes, path, captions, sets, range, scores}]}`` of one set, newest first; ``missing`` is a caption channel the images must lack."""

    @abstractmethod
    def shapes(self, name: str, *, set_name: str, query: str, missing: str) -> dict:
        """``{ids, ratios}``: every image the same filters select, newest first, with width / height of each."""

    @abstractmethod
    def items(self, name: str, ids: list[str]) -> list[dict]:
        """The images of ``page`` for the given ids, in that order; ids that are gone are left out."""

    @abstractmethod
    def report(self, name: str, channel: str) -> dict:
        """Problems worth seeing before a run (size spread, empty and repeated captions, tag counts) for one caption channel."""

    @abstractmethod
    def check(self, name: str, *, deep: bool) -> list[dict]:
        """What is broken: ``[{key, area, kind, detail, count, fixes}]`` (``data/health.py``). ``deep`` compares every picture file's content. Raises ``DatasetNotFoundError``."""

    @abstractmethod
    def repair(self, name: str, action: str, *, keys: list[str] | None, folder: str, deep: bool) -> dict:
        """Apply ``action`` to the problems named (all that offer it when ``keys`` is None); ``folder`` is where "relink" searches. Returns ``{fixed, failed: [{key, why}]}``.
        Raises ``InvalidQueryError`` while an import is running."""

    @abstractmethod
    def describe_scope(self, name: str, scope: ImageScope) -> dict:
        """``{images, uncaptioned: {channel: count}}`` of the images in the scope: what an operation on them would find."""

    @abstractmethod
    def export_kohya(self, name: str, *, scope: ImageScope, channel: str, folder: str, dataset_name: str, repeats: int, resolution: int, link: bool) -> dict:
        """The images of the scope written as a kohya dataset under ``folder``: ``{folder, images, empty, config}``. Raises ``InvalidQueryError`` for a bad option or a folder in use."""

    @abstractmethod
    def image(self, name: str, image_id: str, *, thumb: int | None) -> tuple[bytes, str]:
        """The picture bytes and media type, or a thumbnail no larger than ``thumb`` pixels. Raises ``DatasetFileNotFoundError``."""

    @abstractmethod
    def edit_captions(self, name: str, *, scope: ImageScope, channel: str, mode: str, text: str, find: str) -> int:
        """Change one caption channel of the images in the scope; returns how many changed."""

    @abstractmethod
    def edit_channel(self, name: str, *, action: str, channel: str, to: str) -> dict:
        """Add, rename or delete (with its captions) a caption channel; returns ``{channels, captions_removed}``."""

    @abstractmethod
    def channels(self, names: list[str]) -> list[str]:
        """The caption channels of these datasets together (of every dataset when none is named)."""

    @abstractmethod
    def set_ranges(self, name: str, *, ids: list[str], low: float | None, high: float | None) -> int:
        """Give images a noise range (clean fraction, 0 pure noise to 1 clean), or take it away when ``low`` is None or it spans everything."""

    @abstractmethod
    def remove(self, name: str, ids: list[str], set_name: str | None) -> int:
        """Take images out of one set, or out of the library when ``set_name`` is None."""

    @abstractmethod
    def add_to_set(self, name: str, set_name: str, ids: list[str]) -> int:
        """Add images to a set (created when new); returns its size."""

    @abstractmethod
    def delete_set(self, name: str, set_name: str) -> None: ...

    @abstractmethod
    def delete_cache(self, name: str, vae: str) -> None: ...

    @abstractmethod
    def start_import(self, name: str, folder: Path, *, recursive: bool, set_name: str) -> dict:
        """Start reading a folder in the background; one at a time per library. Returns the job document."""

    @abstractmethod
    def imports(self, name: str) -> list[dict]:
        """Import jobs of this library, newest first: ``{id, state, done, total, added, known, skipped, error}``."""
