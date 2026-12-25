"""UploadAsset -- stream raw bytes to a path inside a kind.

Thin by design: every filesystem rule (sandbox, extension allowlist, overwrite refusal, size cap) belongs to the port's adapter, which is where the
disk is. What lives here is turning a client-supplied kind/path pair into a validated request.

The route reads a request stream on the event loop and must write off it, so it drives the writer ``begin`` returns itself; ``execute`` is for a
caller that already holds the chunks.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..ports.asset_store import AssetStore, AssetUploadWriter
from ..requests import AssetRequest


class UploadAsset:
    def __init__(self, *, assets: AssetStore) -> None:
        self._assets = assets

    def begin(self, kind: str, relative_path: str, *,
              overwrite: bool = False) -> AssetUploadWriter:
        """Validate and open the write. Nothing is written until `write`.

        Every check runs before any byte is written, so a refused upload
        leaves no directory, no file and no partial (docs 07, quality
        rule 3).
        """
        request = AssetRequest.of(kind, relative_path, path_required=True)
        return self._assets.begin_upload(request.kind, request.relative_path, overwrite=overwrite)

    def execute(self, kind: str, relative_path: str,
                chunks: Iterable[bytes], *, overwrite: bool = False) -> str:
        """Stream `chunks` and return the final absolute path."""
        with self.begin(kind, relative_path, overwrite=overwrite) as upload:
            for chunk in chunks:
                upload.write(chunk)
            return upload.finish()


__all__ = ["UploadAsset"]
