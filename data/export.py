"""A set written out as a kohya sd-scripts dataset: images with ``.txt`` captions in a ``<repeats>_<name>`` folder, and a
dataset config that points at it."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .library import CHANNELS, ImageSet


@dataclass(frozen=True)
class ExportResult:
    folder: Path
    images: int
    empty: int  # images whose caption is empty in the chosen channel (written as empty files, as the trainer would use them)
    config: Path


class KohyaExport:
    """``channel`` is the caption written beside each image. ``link`` makes hard links where the folders share a disk
    (a copy otherwise), so a large set is not stored twice."""

    def __init__(self, folder: str | Path, *, name: str = "dataset", repeats: int = 1, channel: str = "text",
                 resolution: int = 1024, link: bool = False):
        if channel not in CHANNELS:
            raise ValueError(f"unknown caption channel {channel!r}; choose from {CHANNELS}")
        if repeats < 1 or resolution < 64:
            raise ValueError("repeats must be at least 1 and the resolution at least 64")
        if not name.strip() or any(c in name for c in "/\\"):
            raise ValueError(f"the dataset name {name!r} cannot be a folder name")
        self.folder, self.name, self.repeats = Path(folder), name.strip(), repeats
        self.channel, self.resolution, self.link = channel, resolution, link

    def write(self, images: ImageSet) -> ExportResult:
        target = self.folder / f"{self.repeats}_{self.name}"
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"{target} is not empty; choose another folder or name")
        target.mkdir(parents=True, exist_ok=True)
        used: set[str] = set()
        empty = 0
        for image_id in images.ids:
            source = Path(images.paths[image_id])
            stem = source.stem if source.stem not in used else f"{source.stem}_{image_id[:8]}"
            used.add(stem)
            self._place(source, target / f"{stem}{source.suffix.lower()}")
            caption = images.caption(image_id, self.channel).strip()
            empty += not caption
            (target / f"{stem}.txt").write_text(caption, encoding="utf-8")
        config = self.folder / "dataset.toml"
        config.write_text(self._config(target), encoding="utf-8")
        return ExportResult(target, len(images.ids), empty, config)

    def _place(self, source: Path, destination: Path) -> None:
        if self.link:
            try:
                os.link(source, destination)
                return
            except OSError:
                pass
        shutil.copy2(source, destination)

    def _config(self, target: Path) -> str:
        return (
            "[general]\n"
            'caption_extension = ".txt"\n'
            "shuffle_caption = false\n"
            "enable_bucket = true\n"
            "bucket_no_upscale = true\n\n"
            "[[datasets]]\n"
            f"resolution = {self.resolution}\n"
            "batch_size = 1\n\n"
            "[[datasets.subsets]]\n"
            f'image_dir = "{target.resolve().as_posix()}"\n'
            f"num_repeats = {self.repeats}\n")
