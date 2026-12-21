"""One way to fingerprint bytes, text, JSON documents and files."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from typing import Any

BLOCK_BYTES = 1 << 20


class Digest:
    """A sha256 fingerprint that is built up piece by piece.

    The one place that decides how a value becomes bytes, so equal values give equal fingerprints wherever they are made. JSON is written with sorted keys;
    ``compact`` drops the spaces after the separators (the form the published apps' graphs are hashed in) and ``default`` converts what JSON cannot hold.
    Every ``add`` returns the digest itself, so a fingerprint reads as one chain: ``Digest().add_json(spec).add_file(path).hex(16)``.
    """

    def __init__(self) -> None:
        self._hash = hashlib.sha256()

    def add(self, data: bytes) -> Digest:
        self._hash.update(data)
        return self

    def add_text(self, text: str, encoding: str = "utf-8") -> Digest:
        return self.add(text.encode(encoding))

    def add_json(self, value: Any, *, compact: bool = False, default: Callable[[Any], Any] | None = None) -> Digest:
        separators = (",", ":") if compact else None
        return self.add_text(json.dumps(value, sort_keys=True, separators=separators, default=default))

    def add_file(self, path: str | os.PathLike) -> Digest:
        with open(path, "rb") as handle:
            while block := handle.read(BLOCK_BYTES):
                self._hash.update(block)
        return self

    def hex(self, length: int | None = None) -> str:
        """The hexadecimal digest, cut to its first ``length`` characters when given."""
        return self._hash.hexdigest()[:length]

    def raw(self) -> bytes:
        return self._hash.digest()
