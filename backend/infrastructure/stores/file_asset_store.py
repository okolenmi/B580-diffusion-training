"""FileSystemAssetStore -- model files under the resolved base dirs.

Every relative path a client sends is untrusted: it becomes a filesystem path only through ``storage.paths.inside``, since the
API is meant to be reachable from another machine.

``inspect`` reads headers only (no torch in the server) and returns a fixed per-kind contract, never a raw header dump.

Uploads are checked before any write (``.safetensors`` names only, an existing target refused unless overwriting was asked),
capped *while writing*, and streamed into an ``AtomicFile``, so a refused, oversized or interrupted upload leaves nothing under
the target's name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from storage.atomic import AtomicFile, PendingFile
from storage.paths import inside

from ...application.errors import (
    AssetExistsError,
    AssetTooLargeError,
    InvalidQueryError,
)
from ...application.ports.asset_store import (
    MAX_UPLOAD_BYTES,
    UPLOAD_SUFFIXES,
    AssetBrowse,
    AssetCatalog,
    AssetOption,
    AssetStore,
    AssetUploadWriter,
)
from ..graph import tree
from .workspace import WorkspacePaths

KINDS = ("checkpoint", "lora")


class FileSystemAssetStore(AssetStore):
    def __init__(self, layout: WorkspacePaths) -> None:
        self._layout = layout
        # contract default; overridable (tests, future settings)
        self.max_upload_bytes = MAX_UPLOAD_BYTES

    # -- capabilities ---------------------------------------------------

    def catalog(self, kind: str) -> AssetCatalog:
        base = self._base(kind)
        files = self._list_model_files(base)
        return AssetCatalog(
            kind=kind,
            base_dir=str(base),
            options=tuple(AssetOption(value=name, label=name) for name in files),
            upload_supported=True,
            browse_supported=True,
        )

    def browse(self, kind: str, path: str = "") -> AssetBrowse:
        base = self._base(kind).resolve()
        target = self._safe_resolve(kind, path) if path else base
        if not target.exists():
            return AssetBrowse(kind=kind, path=path, folders=(), files=())
        if not target.is_dir():
            raise InvalidQueryError(f"not a directory: {path!r}")

        folders: list[str] = []
        files: list[str] = []
        for child in sorted(target.iterdir()):
            if child.name.startswith("."):
                continue
            if child.is_dir():
                if child.name == "resume" and target == base:
                    continue  # auto-managed working files, same exclusion as listing
                folders.append(child.name)
            elif child.suffix == ".safetensors":
                files.append(child.name)
        return AssetBrowse(
            kind=kind, path=path, folders=tuple(folders), files=tuple(files)
        )

    def make_folder(self, kind: str, relative_path: str) -> str:
        resolved = self._safe_resolve(kind, relative_path)
        resolved.mkdir(parents=True, exist_ok=True)
        return str(resolved)

    def begin_upload(self, kind: str, relative_path: str, *,
                     overwrite: bool = False) -> AssetUploadWriter:
        # validate everything BEFORE touching the filesystem: a rejected
        # upload must leave no directory, no file, no partial (docs 07,
        # quality rule 3)
        resolved = self._safe_resolve(kind, relative_path)
        if resolved.suffix.lower() not in UPLOAD_SUFFIXES:
            raise InvalidQueryError(
                f"uploads must end in {', '.join(UPLOAD_SUFFIXES)}: {relative_path!r}"
            )
        # Refuse to clobber an existing checkpoint unless asked (N-14).
        # Checked here, before the temporary file is created, so a refusal leaves
        # nothing at all behind -- including no directory.
        if resolved.exists() and not overwrite:
            raise AssetExistsError(
                f"{relative_path!r} already exists; pass overwrite=true to "
                f"replace it"
            )
        try:
            pending = AtomicFile(resolved, durable=True).open()
        except OSError as exc:
            raise InvalidQueryError(f"cannot write {relative_path!r}: {exc}") from exc
        return _CappedUpload(pending, self.max_upload_bytes)

    def inspect(self, kind: str, relative_path: str) -> dict[str, Any]:
        self._base(kind)  # kind whitelist (checkpoint/lora only)
        resolved = self._safe_resolve(kind, relative_path)
        if not resolved.exists():
            raise InvalidQueryError(f"no such file: {relative_path!r}")
        if not resolved.is_file():
            raise InvalidQueryError(f"not a file: {relative_path!r}")
        try:
            header = tree.read_header(resolved)
        except tree.ModelFileError as exc:
            raise InvalidQueryError(f"{relative_path!r} cannot be read as a model file ({exc})") from exc
        answer: dict[str, Any] = {"kind": kind, "path": relative_path}
        if kind == "lora":
            adapter = tree.summarize_adapter(header)
            return answer | {"dtype": adapter.dtype, "rank": adapter.rank, "key_count": adapter.layers}
        found = tree.detect(header, tree.matchers())
        parts = {part.role: {"dtype": part.dtype, "key_count": part.key_count} for part in found.parts}
        return answer | {"family": found.family_id, "summary": found.summary(), "components": parts}

    # -- internals ------------------------------------------------------

    def _base(self, kind: str) -> Path:
        if kind == "checkpoint":
            return self._layout.checkpoints_dir
        if kind == "lora":
            return self._layout.loras_dir
        raise InvalidQueryError(
            f"unknown asset kind {kind!r}; expected one of {list(KINDS)}"
        )

    def _safe_resolve(self, kind: str, relative: str) -> Path:
        """Untrusted relative path -> absolute target inside the base dir."""
        base = self._base(kind)
        if relative != relative.strip():
            raise InvalidQueryError("path must not have surrounding whitespace")
        try:
            return inside(base, relative)
        except ValueError as exc:
            raise InvalidQueryError(f"invalid relative path for {kind}: {exc}") from exc

    @staticmethod
    def _list_model_files(base: Path) -> list[str]:
        """All .safetensors under ``base`` as relative paths, excluding the
        resume/ working subfolder and anything dot-prefixed (the same
        visibility rule ``browse`` applies). Empty list (not an error)
        when the directory doesn't exist yet."""
        if not base.is_dir():
            return []
        results: list[str] = []
        for path in sorted(base.rglob("*.safetensors")):
            try:
                rel = path.relative_to(base)
            except ValueError:
                continue
            if rel.parts and rel.parts[0] == "resume":
                continue
            if any(part.startswith(".") for part in rel.parts):
                continue  # same dotfile rule as browse: hidden stays hidden
            results.append(str(rel))
        return results


class _CappedUpload(AssetUploadWriter):
    """One upload in progress. The cap is on the running total, not a declared length: a chunked request has none to trust."""

    def __init__(self, pending: PendingFile, max_bytes: int) -> None:
        self._pending = pending
        self._max_bytes = max_bytes

    def write(self, chunk: bytes) -> None:
        # Checked before writing, so the bytes over the cap never reach the disk.
        if self._pending.size + len(chunk) > self._max_bytes:
            self.abort()
            raise AssetTooLargeError(f"{self._pending.path.name!r} exceeds the {self._max_bytes}-byte cap")
        self._pending.write(chunk)

    def finish(self) -> str:
        return str(self._pending.commit())

    def abort(self) -> None:
        self._pending.discard()
