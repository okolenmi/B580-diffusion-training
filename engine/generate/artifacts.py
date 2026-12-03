"""The folder nodes leave pictures in for a page to show, one subfolder per node, the newest few kept."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .recipe import Image, ImageStore


LIVE_NAME = "live.jpg"


class ArtifactFolder:
    """Pictures a running graph shows. A name holds the recipe and a digest of everything that made the picture (model and adapters
    included), so a picture never overwrites a different one and a page that caches by address cannot show an old picture."""

    KEEP = 48
    THUMB_KEEP = 512

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def put(self, owner: str, images: list[Image]) -> list[str]:
        """Writes the images under ``owner`` (a node uid); the paths come back relative to the folder, as the page asks for them."""
        folder = self.root / owner
        store = ImageStore(folder)
        paths = [f"{owner}/{store.save(image, self.stem(image)).name}" for image in images]
        self._prune(folder, keep=max(self.KEEP, len(images)))
        return paths

    @staticmethod
    def stem(image: Image) -> str:
        made = json.dumps([asdict(image.recipe), image.meta.get("model"), image.meta.get("adapters")], sort_keys=True, default=str)
        return f"{image.recipe.stem}_{hashlib.md5(made.encode()).hexdigest()[:8]}"

    def put_thumb(self, owner: str, stem: str, pixels: Any, side: int = 512) -> str:
        """A JPEG of the picture (uint8 ``(3, H, W)``) fitted into ``side`` pixels, kept under ``owner`` as ``<stem>_<digest>.jpg``. The digest is
        of the pixels, so a page that caches by address never shows an older picture under the same stem."""
        from PIL import Image as PILImage

        folder = self.root / owner
        folder.mkdir(parents=True, exist_ok=True)
        digest = hashlib.md5(pixels.contiguous().numpy().tobytes()).hexdigest()[:8]
        picture = PILImage.fromarray(pixels.permute(1, 2, 0).numpy())
        picture.thumbnail((side, side))
        path = folder / f"{stem}_{digest}.jpg"
        picture.save(path, quality=85)
        self._prune(folder, keep=self.THUMB_KEEP, pattern="*_*.jpg")
        return f"{owner}/{path.name}"

    def put_live(self, owner: str, pixels: Any) -> str:
        """The newest look at a picture still forming (uint8 ``(3, H, W)``) as the one file ``live.jpg`` under ``owner``. It is written whole and then moved into
        place, so a page never reads half a file; if it cannot be moved (a reader holds it) this look is skipped, the next replaces it."""
        from PIL import Image as PILImage

        folder = self.root / owner
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / "live.part.jpg"
        PILImage.fromarray(pixels.permute(1, 2, 0).numpy()).save(part, quality=80)
        try:
            os.replace(part, folder / LIVE_NAME)
        except OSError:
            part.unlink(missing_ok=True)
        return f"{owner}/{LIVE_NAME}"

    @staticmethod
    def _prune(folder: Path, keep: int, pattern: str = "*.png") -> None:
        files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in files[keep:]:
            stale.unlink(missing_ok=True)
