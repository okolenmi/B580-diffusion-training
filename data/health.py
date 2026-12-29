"""What is broken in a dataset and how to mend it: references to picture files, and everything derived from the pictures (thumbnails, latent caches, hex folders).

``DatasetHealth.report`` looks and changes nothing. Each ``Problem`` carries its own remedies, so a repair runs exactly what the report offered: it looks again and applies one
action to the problems it finds. Derived data is only ever deleted (the next run or page view makes it again); a picture file is never touched. No torch, so the server can run it.
"""

from __future__ import annotations

import contextlib
import shutil
import sqlite3
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from families.api.header import ModelFileError, read_header

from storage.atomic import unfinished
from storage.paths import plain_relative
from storage.record import HIDDEN, Record

from .cache_index import SHARDS, CacheIndex
from .hex_index import HexIndex
from .ids import hash_file, image_of
from .library import IMAGE_SUFFIXES, ImageLibrary
from .store import DatasetStore
from .thumbnails import Thumbnails

#: A file nothing refers to is only called left over once it is this old: a run that is going writes the file before it records it.
GRACE_SECONDS = 3600.0

Remedy = Callable[[], None]


class RepairError(Exception):
    """One problem could not be mended; the message says why."""


@dataclass(frozen=True)
class Problem(Record):
    area: str  # "images" | "thumbnails" | "latents" | "hex"
    kind: str
    subject: str = field(metadata=HIDDEN)  # unique within the area and kind
    detail: str
    remedies: Mapping[str, Remedy] = field(default_factory=dict, compare=False, repr=False, metadata=HIDDEN)
    count: int = 1

    @property
    def key(self) -> str:
        return f"{self.area}:{self.kind}:{self.subject}"

    def as_dict(self) -> dict:
        return {**super().as_dict(), "key": self.key, "fixes": sorted(self.remedies)}


@dataclass(frozen=True)
class RepairResult:
    fixed: int
    failed: list[tuple[str, str]]  # (problem key, why)


class Check(ABC):
    """One area of a dataset: finds its problems, each with the ways to mend it."""

    area: str

    def __init__(self, grace: float = GRACE_SECONDS):
        self.grace = grace

    @abstractmethod
    def find(self) -> Iterator[Problem]: ...

    def problem(self, kind: str, subject: str, detail: str, count: int = 1, **remedies: Remedy) -> Problem:
        return Problem(self.area, kind, subject, detail, remedies, count)

    def old(self, path: Path) -> bool:
        try:
            return time.time() - path.stat().st_mtime >= self.grace
        except OSError:
            return False

    def leftovers(self, folder: Path, subject: str) -> Iterator[Problem]:
        """Half-written files a killed process left in ``folder``."""
        for path in unfinished(folder):
            if self.old(path):
                yield self.problem("unfinished_file", f"{subject}{path.name}", f"{path.name} was never finished", clean=lambda p=path: p.unlink(missing_ok=True))


class FileSearch:
    """Finds, under one folder, the picture file with a given content. Only files of a wanted size are read."""

    def __init__(self, folder: str | Path | None):
        self.folder = Path(folder) if folder else None
        self._by_size: dict[int, list[Path]] | None = None
        self._ids: dict[Path, str] = {}

    def find(self, image_id: str, size: int) -> Path:
        if self.folder is None:
            raise RepairError("give a folder to search")
        if self._by_size is None:
            if not self.folder.is_dir():
                raise RepairError(f"{str(self.folder)!r} is not a folder on this machine")
            self._by_size = {}
            for path in sorted(self.folder.rglob("*")):
                if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
                    self._by_size.setdefault(path.stat().st_size, []).append(path)
        for path in self._by_size.get(size, ()):
            if path not in self._ids:
                try:
                    self._ids[path] = hash_file(path)
                except OSError:
                    continue
            if self._ids[path] == image_id:
                return path
        raise RepairError(f"no file under {self.folder} holds this picture")


class PictureFiles(Check):
    """Every image of the library must be a file that holds what it held when it was added."""

    area = "images"

    def __init__(self, library: ImageLibrary, remove: Callable[[str], None], *, deep: bool, search: FileSearch, grace: float = GRACE_SECONDS):
        super().__init__(grace)
        self.library, self.remove, self.deep, self.search = library, remove, deep, search
        self.changed: set[str] = set()  # filled by ``find``: what was made from these files since may show something else

    def find(self) -> Iterator[Problem]:
        for image_id, path, _width, _height, size in self.library.files():
            file = Path(path)
            relink = lambda i=image_id, s=size: self.library.relocate(i, self.search.find(i, s))  # noqa: E731
            remove = lambda i=image_id: self.remove(i)  # noqa: E731
            try:
                missing = not file.is_file()
                changed = not missing and (file.stat().st_size != size or (self.deep and hash_file(file) != image_id))
            except OSError as exc:  # a bad block or a dead mount: name the file and go on with the others
                yield self.problem("unreadable_file", image_id, f"{path}: {exc.strerror or exc}", relink=relink, remove=remove)
                continue
            if missing:
                yield self.problem("missing_file", image_id, path, relink=relink, remove=remove)
            elif changed:
                self.changed.add(image_id)
                yield self.problem("changed_file", image_id, path, adopt=lambda i=image_id: self.library.replace_content(i) and None,
                                   relink=relink, remove=remove)


class ThumbnailFiles(Check):
    area = "thumbnails"

    def __init__(self, thumbnails: Thumbnails, shapes: Mapping[str, tuple[int, int]], changed: Collection[str], grace: float = GRACE_SECONDS):
        super().__init__(grace)
        self.thumbnails, self.shapes, self.changed = thumbnails, shapes, changed

    def find(self) -> Iterator[Problem]:
        for image_id, side, path in self.thumbnails.files():
            if image_id not in self.shapes:
                kind, why = "orphan", "of a picture that is no longer in the dataset"
            elif image_id in self.changed:
                kind, why = "stale", "of a picture whose file was changed"
            elif not Thumbnails.shows(path, *self.shapes[image_id], side):
                kind, why = "wrong", "unreadable, or not the shape of its picture"
            else:
                continue
            yield self.problem(kind, path.name, f"{path.name}: {why}", clean=lambda p=path: p.unlink(missing_ok=True))
        yield from self.leftovers(self.thumbnails.folder, "")


class LatentCaches(Check):
    """``root/<VAE id>/``: an index and the shards it points into."""

    area = "latents"

    def __init__(self, root: Path, images: Collection[str], grace: float = GRACE_SECONDS):
        super().__init__(grace)
        self.root, self.images = root, images

    def find(self) -> Iterator[Problem]:
        for folder in sorted(p for p in self.root.glob("*") if p.is_dir()):
            yield from self._cache(folder)

    def _cache(self, folder: Path) -> Iterator[Problem]:
        name = folder.name
        try:
            with CacheIndex(folder) as index:
                entries = index.entries()
        except sqlite3.Error as exc:
            if any(folder.iterdir()):
                yield self.problem("unreadable_cache", name, f"cache {name}: its index cannot be read ({exc})", clean=lambda: shutil.rmtree(folder))
            return
        held = {shard: self._keys(folder / shard) for shard in {shard for _, _, shard in entries}}
        lost = [(sample, policy) for sample, policy, shard in entries if sample not in held[shard]]
        gone = set(lost)
        unused = [(sample, policy) for sample, policy, _ in entries if image_of(sample) not in self.images and (sample, policy) not in gone]
        if lost:
            yield self.problem("lost_latents", name, f"cache {name}: {len(lost)} latent(s) point into a missing or damaged shard", len(lost),
                               clean=lambda rows=lost: self._forget(folder, rows))
        if unused:
            yield self.problem("unused_latents", name, f"cache {name}: {len(unused)} latent(s) of pictures that are no longer in the dataset", len(unused),
                               clean=lambda rows=unused: self._forget(folder, rows))
        for shard in sorted(folder.glob(SHARDS)):
            if shard.name not in held and self.old(shard):
                yield self.problem("unused_shard", f"{name}/{shard.name}", f"cache {name}: {shard.name} holds nothing that is used",
                                   clean=lambda p=shard: p.unlink(missing_ok=True))
        yield from self.leftovers(folder, f"{name}/")

    @staticmethod
    def _keys(shard: Path) -> Collection[str]:
        try:
            return read_header(shard).entries
        except ModelFileError:
            return ()

    @staticmethod
    def _forget(folder: Path, rows: list[tuple[str, str]]) -> None:
        """Drop the entries, then the shards that held only them."""
        with CacheIndex(folder) as index:
            before = {shard for _, _, shard in index.entries()}
            index.forget(rows)
            for shard in before - {shard for _, _, shard in index.entries()}:
                (folder / shard).unlink(missing_ok=True)


class HexFolders(Check):
    """``root/<conversion spec>/``: an index and one file (and preview) per picture."""

    area = "hex"

    def __init__(self, root: Path, images: Collection[str], grace: float = GRACE_SECONDS):
        super().__init__(grace)
        self.root, self.images = root, images

    def find(self) -> Iterator[Problem]:
        for folder in sorted(p for p in self.root.glob("*") if p.is_dir()):
            yield from self._folder(folder)

    def _folder(self, folder: Path) -> Iterator[Problem]:
        name, index = folder.name, HexIndex(folder)
        if not any(folder.iterdir()):
            return
        try:
            _, pictures = index.read()
        except ValueError as exc:
            yield self.problem("unreadable_folder", name, str(exc), clean=lambda: shutil.rmtree(folder))
            return
        listed: set[Path] = set()
        for image_id, entry in sorted(pictures.items()):
            files = [p for p in (self._inside(folder, entry.get(k)) for k in ("file", "preview")) if p is not None]
            listed.update(files)
            main = self._inside(folder, entry.get("file"))
            if image_id not in self.images:
                kind, why = "unused_picture", "is no longer in the dataset"
            elif main is None or not main.is_file():
                kind, why = "lost_picture", "has no file"
            else:
                continue
            yield self.problem(kind, f"{name}/{image_id}", f"hex folder {name}: picture {image_id} {why}",
                               clean=lambda i=image_id, f=files: self._drop(index, i, f))
        for path in sorted([*folder.glob("*.safetensors"), *folder.glob("preview/*.png")]):
            if path not in listed and self.old(path):
                shown = path.relative_to(folder).as_posix()
                yield self.problem("unlisted_file", f"{name}/{shown}", f"hex folder {name}: {shown} is not in the index",
                                   clean=lambda p=path: p.unlink(missing_ok=True))
        yield from self.leftovers(folder, f"{name}/")

    @staticmethod
    def _inside(folder: Path, relative: str | None) -> Path | None:
        """The file an index entry names, or None for no name and for one that leaves the folder."""
        try:
            return folder / plain_relative(relative or "")
        except ValueError:
            return None

    @staticmethod
    def _drop(index: HexIndex, image_id: str, files: list[Path]) -> None:
        spec, pictures = index.read()
        pictures.pop(image_id, None)
        index.write(spec, pictures)
        for path in files:
            path.unlink(missing_ok=True)


class DatasetHealth:
    """The checks of one dataset. Pictures come first: what is derived from them is judged against the library as it is."""

    def __init__(self, store: DatasetStore, name: str, *, grace: float = GRACE_SECONDS):
        self.store, self.name, self.grace = store, name, grace

    def report(self, *, deep: bool = False) -> list[Problem]:
        """``deep`` reads every picture file and compares its content; without it only a missing file or a changed size is seen."""
        with contextlib.closing(self.store.library(self.name)) as library:
            return self._find(library, deep, FileSearch(None))

    def repair(self, action: str, *, keys: Collection[str] | None = None, search: str | Path | None = None, deep: bool = False) -> RepairResult:
        """Apply ``action`` to every problem that offers it, or to those named in ``keys``. ``search`` is where "relink" looks."""
        fixed, failed = 0, []
        with contextlib.closing(self.store.library(self.name)) as library:
            found = {p.key: p for p in self._find(library, deep, FileSearch(search))}
            for key in (found if keys is None else keys):
                problem = found.get(key)
                if problem is None:
                    failed.append((key, "not a problem any more"))
                elif action not in problem.remedies:
                    if keys is not None:
                        failed.append((key, f"cannot be mended by {action!r}"))
                else:
                    try:
                        problem.remedies[action]()
                        fixed += 1
                    except (RepairError, OSError, sqlite3.Error, ValueError, LookupError) as exc:
                        failed.append((key, str(exc)))
        return RepairResult(fixed, failed)

    def _find(self, library: ImageLibrary, deep: bool, search: FileSearch) -> list[Problem]:
        pictures = PictureFiles(library, lambda image_id: self.store.remove_images(self.name, [image_id]) and None, deep=deep, search=search, grace=self.grace)
        found = list(pictures.find())
        shapes = {image_id: (width, height) for image_id, _, width, height, _ in library.files()}
        for check in (ThumbnailFiles(self.store.thumbnails(self.name), shapes, pictures.changed, self.grace),
                      LatentCaches(self.store.caches(self.name), shapes, self.grace),
                      HexFolders(self.store.hexes(self.name), shapes, self.grace)):
            found += check.find()
        return found
