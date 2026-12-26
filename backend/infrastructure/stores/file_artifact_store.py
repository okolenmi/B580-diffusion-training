"""FileArtifactStore -- ArtifactStore over one folder; only the picture files nodes write are served."""

from __future__ import annotations

from pathlib import Path

from storage.paths import inside

from ...application.ports.artifact_store import ArtifactStore

_SERVED = {".png", ".jpg"}


class FileArtifactStore(ArtifactStore):
    def __init__(self, root: Path) -> None:
        self._root = root

    def resolve(self, path: str) -> Path | None:
        try:
            target = inside(self._root, path)
        except ValueError:
            return None
        return target if target.suffix.lower() in _SERVED and target.is_file() else None
