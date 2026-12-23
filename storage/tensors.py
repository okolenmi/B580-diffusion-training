"""Tensor files (safetensors) written atomically. Needs torch and safetensors, so it is a layer of its own beside the pure ``storage``."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from .atomic import AtomicFile
from .digest import Digest


def host_copy(tensor: Tensor) -> Tensor:
    """An independent, contiguous copy on the host: what a snapshot or a file keeps."""
    return tensor.detach().to("cpu", copy=True).contiguous()


@dataclass(frozen=True)
class Written:
    """What a write left behind: the file, its size, and its sha256 when one was asked for."""

    path: Path
    size: int
    sha256: str | None


class TensorFile:
    """Reads and writes one safetensors file. A write goes through ``AtomicFile``, so a crash never leaves half a tensor file under the final name."""

    @staticmethod
    def write(path: str | os.PathLike, tensors: Mapping[str, Tensor], metadata: Mapping[str, str] | None = None, *,
              durable: bool = False, digest: bool = False) -> Written:
        """Tensors are detached, made contiguous and moved to the host first. ``digest`` fingerprints the file as written, before it is moved into place."""
        fingerprint: list[str] = []

        def fill(temporary: Path) -> None:
            host = {name: tensor.detach().contiguous().cpu() for name, tensor in tensors.items()}
            save_file(host, str(temporary), metadata=dict(metadata) if metadata else None)
            if digest:
                fingerprint.append(Digest().add_file(temporary).hex())

        written = AtomicFile(path, durable=durable).write_with(fill)
        return Written(written, written.stat().st_size, fingerprint[0] if fingerprint else None)

    @staticmethod
    def read(path: str | os.PathLike, prefix: str = "", *, exclude: Iterable[str] = (), dtype: torch.dtype | None = None,
             device: str | torch.device = "cpu") -> dict[str, Tensor]:
        """The tensors whose key starts with ``prefix``, named without it (all of them by default).

        ``exclude`` lists sub-prefixes, relative to ``prefix``, to leave out. Floating tensors are cast to ``dtype`` when given. Only the tensors asked for are read from disk.
        """
        skip = tuple(exclude)
        out: dict[str, Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():  # noqa: SIM118 (safe_open is not iterable; keys() is its listing)
                name = key[len(prefix):]
                if not key.startswith(prefix) or any(name.startswith(s) for s in skip):
                    continue
                tensor = handle.get_tensor(key)
                if dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(dtype)
                out[name] = tensor if str(device) == "cpu" else tensor.to(device)
        return out

    @staticmethod
    def metadata(path: str | os.PathLike) -> dict[str, str]:
        """The header's free-form text entries (empty when there are none)."""
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return dict(handle.metadata() or {})
