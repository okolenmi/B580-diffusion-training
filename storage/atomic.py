"""Files that readers see either whole or not at all."""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

_SEQUENCE = itertools.count()
_SUFFIX = ".tmp"


class AtomicFile:
    """One target file, written through a temporary sibling and moved into place.

    The content goes to ``<name>.<pid>.<n>.tmp`` in the target's folder and ``os.replace`` puts it under the final name, so a crash or a full disk leaves the earlier
    file (or none) and never half a file. The temporary name starts with the target's name and ends in ``.tmp``: a reader that looks for the target's name or its
    extension does not take it for a result, and a folder cleaner that matches the name prefix still removes a stale one. With ``durable`` the file and its folder
    are also flushed to disk, so a power cut cannot leave a new name without its content.
    """

    def __init__(self, path: str | os.PathLike, *, durable: bool = False) -> None:
        self.path = Path(path)
        self.durable = durable

    def write_with(self, writer: Callable[[Path], None]) -> Path:
        """``writer`` fills the temporary file it is given (it may read it back, for example to digest it); the file is moved into place when it returns."""
        temporary = self._temporary()
        try:
            writer(temporary)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return self._publish(temporary)

    def open(self) -> PendingFile:
        """For content that arrives piece by piece."""
        return PendingFile(self)

    def _temporary(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self.path.with_name(f"{self.path.name}.{os.getpid()}.{next(_SEQUENCE)}{_SUFFIX}")

    def _publish(self, temporary: Path) -> Path:
        try:
            if self.durable:
                _flush_file(temporary)
            os.replace(temporary, self.path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        if self.durable:
            _flush_folder(self.path.parent)
        return self.path

    def write_bytes(self, data: bytes) -> Path:
        return self.write_with(lambda temporary: temporary.write_bytes(data))

    def write_text(self, text: str, encoding: str = "utf-8") -> Path:
        return self.write_with(lambda temporary: temporary.write_text(text, encoding=encoding))

    def write_json(self, value: Any, **dumps: Any) -> Path:
        """``dumps`` goes to ``json.dumps`` (``indent``, ``sort_keys``, ``separators``, ``allow_nan``)."""
        return self.write_text(json.dumps(value, **dumps))


class PendingFile:
    """An ``AtomicFile`` being written: nothing appears under the target's name until ``commit``; ``discard`` leaves nothing behind.

    Used as a context manager it discards what was not committed.
    """

    def __init__(self, target: AtomicFile) -> None:
        self.path = target.path
        self.size = 0
        self._target = target
        self._temporary = target._temporary()
        self._handle = open(self._temporary, "xb")  # noqa: SIM115 -- open until commit or discard

    def write(self, data: bytes) -> None:
        self._handle.write(data)
        self.size += len(data)

    def commit(self) -> Path:
        if self._handle.closed:
            raise ValueError(f"{self.path.name}: already committed or discarded")
        try:
            self._handle.close()
        except BaseException:
            self.discard()
            raise
        return self._target._publish(self._temporary)

    def discard(self) -> None:
        """Safe to call at any time, also after ``commit``."""
        try:
            self._handle.close()
        except OSError:
            pass  # the file is going away anyway
        self._temporary.unlink(missing_ok=True)

    def __enter__(self) -> PendingFile:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.discard()


def unfinished(folder: str | os.PathLike) -> list[Path]:
    """The temporaries a killed process left in ``folder``."""
    return sorted(Path(folder).glob("*" + _SUFFIX))


def _flush_file(path: Path) -> None:
    with open(path, "rb+") as handle:
        os.fsync(handle.fileno())


def _flush_folder(folder: Path) -> None:
    try:
        descriptor = os.open(folder, os.O_RDONLY)
    except OSError:
        return  # not every platform lets a folder be opened; the file itself was flushed
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
