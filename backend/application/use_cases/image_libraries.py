"""The Datasets page's operations over image libraries; each is a thin step over the ``ImageLibraries`` port."""

from __future__ import annotations

from pathlib import Path

from ..ports.image_libraries import ImageLibraries, ImageScope


class _UseCase:
    def __init__(self, libraries: ImageLibraries) -> None:
        self._libraries = libraries


class ListLibraries(_UseCase):
    def execute(self) -> list[dict]:
        return self._libraries.summaries()


class CreateLibrary(_UseCase):
    def execute(self, name: str) -> dict:
        return self._libraries.create(name.strip())


class DeleteLibrary(_UseCase):
    def execute(self, name: str) -> None:
        self._libraries.delete(name)


class ListImages(_UseCase):
    def execute(self, name: str, *, set_name: str, query: str, missing: str, offset: int, limit: int) -> dict:
        return self._libraries.page(name, set_name=set_name, query=query, missing=missing, offset=offset, limit=limit)


class ListImageShapes(_UseCase):
    def execute(self, name: str, *, set_name: str, query: str, missing: str) -> dict:
        return self._libraries.shapes(name, set_name=set_name, query=query, missing=missing)


class LookUpImages(_UseCase):
    def execute(self, name: str, ids: list[str]) -> list[dict]:
        return self._libraries.items(name, ids)


class DescribeScope(_UseCase):
    def execute(self, name: str, scope: ImageScope) -> dict:
        return self._libraries.describe_scope(name, scope)


class ExportKohya(_UseCase):
    def execute(self, name: str, **options) -> dict:
        return self._libraries.export_kohya(name, **options)


class LibraryReport(_UseCase):
    def execute(self, name: str, channel: str) -> dict:
        return self._libraries.report(name, channel)


class CheckLibrary(_UseCase):
    def execute(self, name: str, *, deep: bool) -> list[dict]:
        return self._libraries.check(name, deep=deep)


class RepairLibrary(_UseCase):
    def execute(self, name: str, action: str, *, keys: list[str] | None, folder: str, deep: bool) -> dict:
        return self._libraries.repair(name, action, keys=keys, folder=folder.strip(), deep=deep)


class ReadImage(_UseCase):
    def execute(self, name: str, image_id: str, thumb: int | None) -> tuple[bytes, str]:
        return self._libraries.image(name, image_id, thumb=thumb)


class EditCaptions(_UseCase):
    def execute(self, name: str, **change) -> int:
        return self._libraries.edit_captions(name, **change)


class EditChannel(_UseCase):
    def execute(self, name: str, **change) -> dict:
        return self._libraries.edit_channel(name, **change)


class ListChannels(_UseCase):
    def execute(self, datasets: list[str]) -> list[str]:
        return self._libraries.channels(datasets)


class SetNoiseRanges(_UseCase):
    def execute(self, name: str, ids: list[str], low: float | None, high: float | None) -> int:
        return self._libraries.set_ranges(name, ids=ids, low=low, high=high)


class RemoveImages(_UseCase):
    def execute(self, name: str, ids: list[str], set_name: str | None) -> int:
        return self._libraries.remove(name, ids, set_name)


class AddToSet(_UseCase):
    def execute(self, name: str, set_name: str, ids: list[str]) -> int:
        return self._libraries.add_to_set(name, set_name.strip(), ids)


class DeleteSet(_UseCase):
    def execute(self, name: str, set_name: str) -> None:
        self._libraries.delete_set(name, set_name)


class DeleteCache(_UseCase):
    def execute(self, name: str, vae: str) -> None:
        self._libraries.delete_cache(name, vae)


class StartImport(_UseCase):
    def execute(self, name: str, folder: str, *, recursive: bool, set_name: str) -> dict:
        return self._libraries.start_import(name, Path(folder.strip()).expanduser(), recursive=recursive, set_name=set_name.strip() or "all")


class ListImports(_UseCase):
    def execute(self, name: str) -> list[dict]:
        return self._libraries.imports(name)
