"""Where a round of training samples goes: the person's folder, and the page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .artifacts import ArtifactFolder, Shown
from .recipe import Image, ImageStore


class RoundFiles:
    """PNGs with their recipe and the sheet go to ``folder``; JPEGs for the page (a small one and the whole picture) go to the artifacts folder, when there is one."""

    def __init__(self, folder: Path, artifacts: ArtifactFolder | None = None, owner: str = ""):
        self.folder, self.artifacts, self.owner = folder, artifacts, owner
        self._store: ImageStore | None = None

    def write(self, step: int, images: list[Image]) -> list[Shown | None]:
        """Saves the round; each picture as the page asks for it (None without a page)."""
        if self._store is None:
            self._store = ImageStore(self.folder)
        for index, image in enumerate(images):
            self._store.save(image, f"step{step:06d}_{index:02d}_seed{image.recipe.seed}")
        if self.artifacts is None:
            return [None] * len(images)
        return [self.artifacts.put_shown(self.owner, f"step{step:06d}_{index:02d}", image.pixels) for index, image in enumerate(images)]

    def write_sheet(self, sheet: Any) -> None:
        sheet.save(self.folder / "sheet.png")
