"""Things a run produces that are kept in a file: one safe format and one place that writes and reads it.

A ``Savable`` gives tensors and plain JSON-able settings. The file is safetensors (no pickle, so reading one cannot run code), written under a clean name, atomically,
with a SHA-256 beside it unless that is switched off. Reading checks the kind, the hash when there is one, the sizes and that the settings are plain data.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

MAX_METADATA_BYTES = 1 << 20
MAX_FILE_BYTES = 64 << 30
_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class SaveError(ValueError):
    """A file that must not be written or read, with the reason."""


class Savable(ABC):
    """What a node may hand to the Save node. ``KIND`` names the class in the file; ``from_parts`` rebuilds it."""

    KIND: ClassVar[str]
    KINDS: ClassVar[dict[str, type[Savable]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        kind = cls.__dict__.get("KIND")
        if kind is not None:
            if kind in Savable.KINDS and Savable.KINDS[kind].__qualname__ != cls.__qualname__:
                raise TypeError(f"the kind {kind!r} is already taken by {Savable.KINDS[kind].__qualname__}")
            Savable.KINDS[kind] = cls

    @abstractmethod
    def parts(self) -> tuple[dict[str, Tensor], dict[str, Any]]:
        """(tensors by name, settings): settings are numbers, strings, booleans, None, lists and dicts of those."""

    @classmethod
    @abstractmethod
    def from_parts(cls, tensors: dict[str, Tensor], settings: dict[str, Any]) -> Savable: ...

    def label(self) -> str:
        """Added to the file name (the step, say); plain text."""
        return ""


def _plain(value: Any, depth: int = 0) -> bool:
    if depth > 16:
        return False
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(v, depth + 1) for v in value)
    return isinstance(value, dict) and all(isinstance(k, str) and _plain(v, depth + 1) for k, v in value.items())


def clean_name(text: str) -> str:
    """A file name part: letters, digits and ``._-`` only, no leading dot."""
    return re.sub(r"\.{2,}", ".", _NAME.sub("_", text)).strip("._") or "file"


def write(item: Savable, directory: str | Path, name: str, overwrite: bool = False, labelled: bool = True, hashed: bool = True) -> Path:
    """Write ``item`` as ``<directory>/<name>[_<label>].safetensors`` and, when ``hashed``, ``.sha256`` next to it; refuses an unclean setup rather than repairing it quietly."""
    if not hasattr(item, "KIND"):
        raise SaveError(f"{type(item).__name__} has no KIND: it cannot be saved")
    tensors, settings = item.parts()
    if not _plain(settings):
        raise SaveError("settings must be plain data (numbers, strings, booleans, None, lists, dicts)")
    try:
        metadata = json.dumps({"kind": item.KIND, "settings": settings}, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise SaveError(f"settings cannot be written as plain data: {error}") from error
    if len(metadata) > MAX_METADATA_BYTES:
        raise SaveError(f"settings take {len(metadata)} bytes; the limit is {MAX_METADATA_BYTES}")
    folder = Path(directory)
    if folder.exists() and not folder.is_dir():
        raise SaveError(f"{folder} is not a directory")
    folder.mkdir(parents=True, exist_ok=True)
    label = clean_name(item.label()) if labelled and item.label() else ""
    target = folder / f"{clean_name(name)}{'_' + label if label else ''}.safetensors"
    if target.is_symlink():
        raise SaveError(f"{target} is a link; it is not written through")
    if target.exists() and not overwrite:
        raise SaveError(f"{target} exists; set overwrite to replace it")
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        save_file({k: v.detach().contiguous().cpu() for k, v in tensors.items()}, str(temporary), metadata={"claude_saved": metadata})
        digest = _digest(temporary) if hashed else None
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    sidecar = target.with_name(target.name + ".sha256")
    if digest is None:
        sidecar.unlink(missing_ok=True)  # one left by an earlier write would fail the hash check of this file
    else:
        sidecar.write_text(f"{digest}  {target.name}\n", encoding="utf8")
    return target


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def peek_kind(path: str | Path) -> str | None:
    """The kind a file holds, from its header alone (no hash check, no tensors): None when the file is not one of ours
    or cannot be read. For telling the editor what a Load node will produce without loading it."""
    path = Path(path)
    try:
        if path.suffix != ".safetensors" or not path.is_file():
            return None
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            raw = (handle.metadata() or {}).get("claude_saved")
        if raw is None or len(raw) > MAX_METADATA_BYTES:
            return None
        kind = json.loads(raw).get("kind")
        return kind if isinstance(kind, str) else None
    except Exception:  # noqa: BLE001 -- an editing-time peek: any unreadable file is simply of an unknown kind
        return None


def read(path: str | Path, expect: type[Savable] | None = None) -> Savable:
    """Read a file ``write`` made: the kind must be a known one (and ``expect`` when given), the hash must match when a ``.sha256`` is beside it."""
    path = Path(path)
    if path.suffix != ".safetensors" or not path.is_file():
        raise SaveError(f"{path} is not a .safetensors file")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise SaveError(f"{path} is larger than {MAX_FILE_BYTES >> 30} GB")
    sidecar = path.with_name(path.name + ".sha256")
    if sidecar.is_file() and sidecar.read_text(encoding="utf8").split()[0] != _digest(path):
        raise SaveError(f"{path} does not match its .sha256: it was changed after it was written")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        raw = (handle.metadata() or {}).get("claude_saved")
        if raw is None or len(raw) > MAX_METADATA_BYTES:
            raise SaveError(f"{path} was not written by this program (no settings block)")
        header = json.loads(raw)
        kind = header.get("kind")
        cls = Savable.KINDS.get(kind)
        if cls is None or (expect is not None and not issubclass(cls, expect)):
            raise SaveError(f"{path} holds {kind!r}; " + (f"{expect.__name__} was expected" if expect else "that kind is unknown here"))
        if not isinstance(header.get("settings"), dict) or not _plain(header["settings"]):
            raise SaveError(f"{path} has settings that are not plain data")
        tensors = {k: handle.get_tensor(k) for k in handle.keys()}  # noqa: SIM118 (safe_open is not iterable; keys() is its listing)
    return cls.from_parts(tensors, header["settings"])
