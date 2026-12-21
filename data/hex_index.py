"""The index of a folder of hex pictures: the one definition of its format, read by the converter and by the dataset check. No torch."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from storage.atomic import AtomicFile

FORMAT = "hex-image"
VERSION = 1


class HexIndex:
    """``<folder>/index.json``: the conversion ``spec`` and one entry per picture, keyed by image id (``file`` and ``preview`` are relative to the folder)."""

    FILE = "index.json"

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.path = self.folder / self.FILE

    def exists(self) -> bool:
        return self.path.is_file()

    def read(self) -> tuple[dict, dict[str, dict]]:
        """``(spec, images)``; ``ValueError`` when the file cannot be read or is not such an index."""
        try:
            data = json.loads(self.path.read_text(encoding="utf8"))
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"{self.path} cannot be read: {exc}") from None
        if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("version") != VERSION or not isinstance(data.get("spec"), dict):
            raise ValueError(f"{self.folder} is not a hex picture folder of version {VERSION}")
        return data["spec"], dict(data.get("images", {}))

    def write(self, spec: Mapping, images: Mapping[str, Mapping]) -> None:
        document = {"format": FORMAT, "version": VERSION, "spec": dict(spec), "images": {k: dict(v) for k, v in sorted(images.items())}}
        AtomicFile(self.path).write_json(document, indent=2, sort_keys=True)
