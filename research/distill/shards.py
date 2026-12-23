"""A folder of numbered shards that is written whole or not at all, and remembers what it was made with.

Every shard is a safetensors file (tensors plus a JSON record) replaced atomically, so a power cut loses the shard being written and nothing else; the
manifest holds the settings that decide the contents (``fingerprint``), so a run that continues a folder with other settings is refused instead of mixing data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch import Tensor

from storage.atomic import AtomicFile, unfinished
from storage.tensors import TensorFile

FORMAT = "distill-shards"


class FolderMismatch(ValueError):
    """The folder was made with other settings than the ones asked for."""


class ShardStore:
    """``kind`` says what the shards hold (``trajectories``, ``hex-views``); ``fingerprint`` is plain JSON data that must be the same every time the folder is opened."""

    def __init__(self, directory: str | Path, kind: str, fingerprint: dict[str, Any]):
        self.directory, self.kind, self.fingerprint = Path(directory), kind, json.loads(json.dumps(fingerprint))
        self.info: dict[str, Any] = {}

    @classmethod
    def existing(cls, directory: str | Path, kind: str) -> ShardStore:
        """A folder made earlier, opened with the settings it names (for a pass that reads it)."""
        manifest = Path(directory) / "manifest.json"
        if not manifest.is_file():
            raise FolderMismatch(f"{directory} is not a folder of {kind} (no manifest.json)")
        return cls(directory, kind, json.loads(manifest.read_text())["fingerprint"]).open()

    @property
    def manifest(self) -> Path:
        return self.directory / "manifest.json"

    def open(self, info: dict[str, Any] | None = None) -> ShardStore:
        """Create the folder, or check that an existing one matches. ``info`` is merged into the manifest's free notes (counts, scales)."""
        self.directory.mkdir(parents=True, exist_ok=True)
        for leftover in unfinished(self.directory):
            leftover.unlink()
        if self.manifest.exists():
            saved = json.loads(self.manifest.read_text())
            if saved.get("format") != FORMAT or saved.get("kind") != self.kind:
                raise FolderMismatch(f"{self.directory} holds {saved.get('kind')!r}, not {self.kind!r}")
            if saved["fingerprint"] != self.fingerprint:
                different = sorted(k for k in set(saved["fingerprint"]) | set(self.fingerprint) if saved["fingerprint"].get(k) != self.fingerprint.get(k))
                raise FolderMismatch(f"{self.directory} was made with other settings ({', '.join(different)}); continue it with the same ones or use another folder")
            self.info = saved.get("info", {})
        self.info.update(info or {})
        AtomicFile(self.manifest).write_json({"format": FORMAT, "kind": self.kind, "fingerprint": self.fingerprint, "info": self.info}, indent=1)
        return self

    def path(self, index: int) -> Path:
        return self.directory / f"shard-{index:06d}.safetensors"

    def done(self) -> set[int]:
        return {int(p.stem.split("-")[1]) for p in self.directory.glob("shard-*.safetensors")}

    def write(self, index: int, tensors: dict[str, Tensor], record: dict[str, Any]) -> None:
        TensorFile.write(self.path(index), tensors, {"record": json.dumps(record)})

    def read(self, index: int) -> tuple[dict[str, Tensor], dict[str, Any]]:
        path = self.path(index)
        return TensorFile.read(path), json.loads(TensorFile.metadata(path).get("record", "{}"))
