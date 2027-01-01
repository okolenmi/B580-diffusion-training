"""Image libraries on disk, through ``data`` (the one code that reads and writes them).

Every call opens the library it needs and closes it again, so request threads and the import thread never
share a SQLite connection. Thumbnails are made on first request and kept beside the library.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ...application.errors import DatasetAlreadyExistsError, DatasetFileNotFoundError, DatasetNotFoundError, InvalidQueryError
from ...application.jobs import Job, Jobs
from ...application.ports.image_libraries import ImageLibraries, ImageScope
from ..graph import tree
from .workspace import WorkspacePaths

_MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}


class ImportJob(Job):
    """One import of a folder into a library."""

    def __init__(self) -> None:
        super().__init__()
        self.done = self.total = self.added = self.known = 0
        self.skipped: list[str] = []

    def details(self) -> dict:
        return {"done": self.done, "total": self.total, "added": self.added, "known": self.known, "skipped": list(self.skipped)}


class FsImageLibraries(ImageLibraries):
    def __init__(self, layout: WorkspacePaths) -> None:
        self._layout = layout
        self._jobs: Jobs[ImportJob] = Jobs()

    @property
    def _store(self):
        return tree.DatasetStore(self._layout.datasets_dir)

    def _open(self, name: str):
        try:
            return self._store.library(name)
        except LookupError as exc:
            raise DatasetNotFoundError(str(exc)) from exc
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc

    def _summary(self, name: str) -> dict:
        lib = self._open(name)
        try:
            return {"name": name, **lib.stats(), "caches": self._store.cache_report(name)}
        finally:
            lib.close()

    def summaries(self) -> list[dict]:
        return [self._summary(n) for n in self._store.names()]

    def create(self, name: str) -> dict:
        try:
            self._store.create(name)
        except FileExistsError as exc:
            raise DatasetAlreadyExistsError(str(exc)) from exc
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        return self._summary(name)

    def delete(self, name: str) -> None:
        try:
            self._store.delete(name)
        except LookupError as exc:
            raise DatasetNotFoundError(str(exc)) from exc
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc

    def page(self, name: str, *, set_name: str, query: str, missing: str, offset: int, limit: int) -> dict:
        lib = self._open(name)
        try:
            return {"total": lib.count(set_name, query=query, missing=missing),
                    "items": lib.page(set_name, query=query, missing=missing, offset=offset, limit=limit)}
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()

    def shapes(self, name: str, *, set_name: str, query: str, missing: str) -> dict:
        lib = self._open(name)
        try:
            rows = lib.shapes(set_name, query=query, missing=missing)
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()
        return {"ids": [i for i, _ in rows], "ratios": [round(r, 4) for _, r in rows]}

    def items(self, name: str, ids: list[str]) -> list[dict]:
        lib = self._open(name)
        try:
            return lib.items(ids)
        finally:
            lib.close()

    def _health(self, name: str):
        self._open(name).close()
        return tree.DatasetHealth(self._store, name)

    def check(self, name: str, *, deep: bool) -> list[dict]:
        return [problem.as_dict() for problem in self._health(name).report(deep=deep)]

    def repair(self, name: str, action: str, *, keys: list[str] | None, folder: str, deep: bool) -> dict:
        health = self._health(name)
        if self._jobs.running(name):
            raise InvalidQueryError(f"an import into {name!r} is running; repair it when that is done")
        result = health.repair(action, keys=keys, search=Path(folder).expanduser() if folder else None, deep=deep)
        return {"fixed": result.fixed, "failed": [{"key": key, "why": why} for key, why in result.failed]}

    @staticmethod
    def _select(lib, scope: ImageScope) -> list[str]:
        return lib.select(scope.ids, scope.set_name, query=scope.query, missing=scope.missing)

    def describe_scope(self, name: str, scope: ImageScope) -> dict:
        lib = self._open(name)
        try:
            chosen = self._select(lib, scope)
            return {"images": len(chosen), "uncaptioned": lib.uncaptioned(chosen)}
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()

    def export_kohya(self, name: str, *, scope: ImageScope, channel: str, folder: str, dataset_name: str, repeats: int, resolution: int, link: bool) -> dict:
        lib = self._open(name)
        try:
            images = lib.snapshot(only=self._select(lib, scope))
            if channel not in lib.channels():
                raise ValueError(f"this dataset has no caption channel {channel!r}")
            result = tree.KohyaExport(folder, name=dataset_name, repeats=repeats, channel=channel, resolution=resolution, link=link).write(images)
        except (ValueError, FileExistsError, OSError) as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()
        return {"folder": str(result.folder), "images": result.images, "empty": result.empty, "config": str(result.config)}

    def report(self, name: str, channel: str) -> dict:
        lib = self._open(name)
        try:
            return tree.library_report(lib.snapshot(), channel)
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()

    def image(self, name: str, image_id: str, *, thumb: int | None) -> tuple[bytes, str]:
        lib = self._open(name)
        try:
            path = lib.path_of(image_id)
        finally:
            lib.close()
        source = Path(path) if path else None
        if source is None or not source.is_file() or source.suffix.lower() not in _MEDIA:
            raise DatasetFileNotFoundError(f"image {image_id!r} is not readable (moved or deleted?)")
        if not thumb:
            return source.read_bytes(), _MEDIA[source.suffix.lower()]
        return self._store.thumbnails(name).get(image_id, source, thumb).read_bytes(), "image/webp"

    def edit_captions(self, name: str, *, scope: ImageScope, channel: str, mode: str, text: str, find: str) -> int:
        lib = self._open(name)
        try:
            return lib.edit_captions(self._select(lib, scope), channel, mode, text, find)
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()

    def edit_channel(self, name: str, *, action: str, channel: str, to: str) -> dict:
        lib = self._open(name)
        try:
            lost = 0
            if action == "add":
                lib.add_channel(channel)
            elif action == "rename":
                lib.rename_channel(channel, to)
            elif action == "delete":
                lost = lib.delete_channel(channel)
            else:
                raise ValueError(f"unknown channel action {action!r}; add, rename or delete")
            return {"channels": lib.channels(), "captions_removed": lost}
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()

    def channels(self, names: list[str]) -> list[str]:
        """The caption channels of the named datasets together, or of all of them when none is named. Unknown names add nothing."""
        known = self._store.names()
        found: dict[str, None] = {}
        for name in [n for n in names if n in known] if names else known:
            lib = self._open(name)
            try:
                found.update(dict.fromkeys(lib.channels()))
            finally:
                lib.close()
        return list(found)

    def set_ranges(self, name: str, *, ids: list[str], low: float | None, high: float | None) -> int:
        lib = self._open(name)
        try:
            return lib.set_ranges(ids, low, high)
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()

    def remove(self, name: str, ids: list[str], set_name: str | None) -> int:
        self._open(name).close()
        return self._store.remove_images(name, ids, set_name)

    def add_to_set(self, name: str, set_name: str, ids: list[str]) -> int:
        lib = self._open(name)
        try:
            return lib.add_to_set(set_name, ids)
        finally:
            lib.close()

    def delete_set(self, name: str, set_name: str) -> None:
        lib = self._open(name)
        try:
            lib.delete_set(set_name)
        except ValueError as exc:
            raise InvalidQueryError(str(exc)) from exc
        finally:
            lib.close()

    def delete_cache(self, name: str, vae: str) -> None:
        self._open(name).close()
        try:
            self._store.delete_cache(name, vae)
        except LookupError as exc:
            raise DatasetNotFoundError(str(exc)) from exc

    def start_import(self, name: str, folder: Path, *, recursive: bool, set_name: str) -> dict:
        self._open(name).close()
        if not folder.is_dir():
            raise InvalidQueryError(f"{str(folder)!r} is not a folder on this machine")
        work = partial(self._import, name=name, folder=folder, recursive=recursive, set_name=set_name)
        return self._jobs.start(name, ImportJob(), work, busy=f"an import into {name!r} is already running").snapshot()

    def _import(self, job: ImportJob, *, name: str, folder: Path, recursive: bool, set_name: str) -> None:
        def progress(done: int, total: int) -> None:
            job.done, job.total = done, total

        lib = self._open(name)
        try:
            result = lib.ingest(folder, set_name=set_name, recursive=recursive, progress=progress)
        finally:
            lib.close()
        job.added, job.known, job.skipped = result.added, result.known, result.skipped[:50]

    def imports(self, name: str) -> list[dict]:
        self._open(name).close()
        return [job.snapshot() for job in self._jobs.of(name)]
