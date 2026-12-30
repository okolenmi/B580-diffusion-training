"""FsPictureLibrary -- PictureLibrary over the folders that Training Samples, the generation nodes and the lab write. FileVoteBook -- one JSON file."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from pathlib import Path

from storage.atomic import AtomicFile
from storage.digest import Digest
from storage.paths import inside
from storage.picture_index import PictureIndex

from ...application.ports.picture_library import PictureLibrary, VoteBook
from ...domain.comparison import Picture

MAX_DEPTH = 4  # <root>/samples/<name> and a lab's <root>/<experiment>/<arm>/images
MAX_FOLDERS = 500
_SETTINGS = ("steps", "cfg", "sampler", "scheduler", "width", "height", "eps_scale")


class FsPictureLibrary(PictureLibrary):
    def __init__(self, base: Path) -> None:
        self._base = base

    def _root(self, root: str) -> Path:
        path = Path(root).expanduser()
        return path if path.is_absolute() else self._base / path

    def folders(self, root: str) -> list[str]:
        top = self._root(root)
        found: list[str] = []
        for here, below, files in os.walk(top):
            relative = Path(here).relative_to(top)
            if len(relative.parts) >= MAX_DEPTH:
                below.clear()
            if PictureIndex.FILE in files and any("recipe" in e for e in PictureIndex(here).read()):
                found.append(relative.as_posix())
                if len(found) == MAX_FOLDERS:
                    break
        return sorted(found)

    def _folder(self, root: str, folder: str) -> Path | None:
        top = self._root(root)
        try:
            return top if folder == "." else inside(top, folder)
        except ValueError:
            return None

    def pictures(self, root: str, folder: str) -> list[Picture]:
        directory = self._folder(root, folder)
        if directory is None:
            return []
        entries = {e["file"]: e for e in PictureIndex(directory).read()}  # a picture saved again is listed again: the last one holds
        return [p for name, entry in entries.items() if (p := self._picture(directory, folder, name, entry)) is not None]

    @staticmethod
    def _picture(directory: Path, folder: str, name: str, entry: dict) -> Picture | None:
        recipe = entry.get("recipe")
        if not isinstance(recipe, dict):
            return None
        try:
            stat = inside(directory, name).stat()
            return Picture(id=Digest().add_json([str(directory), name, stat.st_size, stat.st_mtime_ns]).hex(12), folder=folder, file=name,
                           prompt=str(recipe["prompt"]), negative=str(recipe.get("negative", "")), seed=int(recipe["seed"]),
                           strength=float(recipe.get("strength", 1.0)), step=None if entry.get("step") is None else int(entry["step"]),
                           settings=tuple((k, recipe[k]) for k in _SETTINGS if k in recipe), model=str(entry.get("model") or ""))
        except (OSError, ValueError, KeyError, TypeError):  # a file that went away, or an entry that says nothing usable
            return None

    def file(self, root: str, folder: str, file: str) -> Path | None:
        directory = self._folder(root, folder)
        if directory is None or all(e["file"] != file for e in PictureIndex(directory).read()):
            return None
        try:
            target = inside(directory, file)
        except ValueError:
            return None
        return target if target.suffix.lower() == ".png" and target.is_file() else None


class FileVoteBook(VoteBook):
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, str]:
        try:
            return dict(json.loads(self._path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return {}

    def votes(self) -> Mapping[frozenset[str], str]:
        with self._lock:
            return {frozenset(key.split("|")): better for key, better in self._read().items()}

    def cast(self, pair: tuple[str, str], better: str | None) -> None:
        key = "|".join(sorted(pair))
        with self._lock:
            votes = self._read()
            if better is None:
                votes.pop(key, None)
            else:
                votes[key] = better
            self._path.parent.mkdir(parents=True, exist_ok=True)
            AtomicFile(self._path).write_json(votes, indent=1, sort_keys=True)
