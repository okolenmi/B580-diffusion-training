"""The small pictures a dataset page shows, kept beside the library and made on first request. No torch."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from storage.atomic import AtomicFile

from .images import to_rgb

_NAME = re.compile(r"^(?P<id>.+)_(?P<side>\d+)\.webp$")


class Thumbnails:
    """``<folder>/<image id>_<side>.webp``: the image fitted into ``side`` pixels, never enlarged."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def path(self, image_id: str, side: int) -> Path:
        return self.folder / f"{image_id}_{side}.webp"

    def get(self, image_id: str, source: str | Path, side: int) -> Path:
        """The thumbnail's path, making it from ``source`` if it is not there. It is written whole, so a parallel request never reads half a file."""
        cached = self.path(image_id, side)
        if not cached.is_file():
            from PIL import Image

            with Image.open(source) as opened:
                picture = to_rgb(opened)
            picture.thumbnail((side, side))
            AtomicFile(cached).write_with(lambda temporary: picture.save(temporary, "WEBP", quality=80))
        return cached

    def discard(self, image_ids: Iterable[str]) -> None:
        """Delete the thumbnails of pictures that left the library."""
        gone = set(image_ids)
        for image_id, _side, path in self.files():
            if image_id in gone:
                path.unlink(missing_ok=True)

    def files(self) -> Iterator[tuple[str, int, Path]]:
        """``(image id, side, path)`` of every thumbnail there is."""
        for path in sorted(self.folder.glob("*.webp")):
            if match := _NAME.match(path.name):
                yield match["id"], int(match["side"]), path

    @staticmethod
    def shows(path: str | Path, width: int, height: int, side: int) -> bool:
        """Whether the file is a readable picture of the shape a thumbnail of a ``width`` x ``height`` image has (two pixels of rounding allowed)."""
        from PIL import Image

        try:
            with Image.open(path) as opened:
                opened.load()
                found = opened.size
        except (OSError, ValueError, SyntaxError):
            return False
        scale = min(1.0, side / max(width, height, 1))
        return abs(found[0] - width * scale) <= 2 and abs(found[1] - height * scale) <= 2
