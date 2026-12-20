"""Hex pictures as stored data: a picture converted once to the brick lattice, a preview, and a handle
for every later experiment (the Hex VAE, a denoiser, a viewer).

A file holds ``(C, 2, R, J)`` uint8 cells of one picture. The working size is a pixel budget, not a
fixed side: the shorter side is capped by ``base`` (1024 px by default) and the longer side by
``max_aspect`` times it (2 by default), so a 2:1 picture may hold about 2 MP of hex cells while a
square one holds about 1 MP. Small pictures are never enlarged; their cell count is simply lower.
The exact cell count and the conversion loss are recorded per picture and in the folder's index.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from data.library import ImageSet

from .lattice import PEAK_EFFICIENCY_DENSITY, SQRT3_2, HexCells
from .resampling import hex_to_square, radial_lowpass, square_to_hex

FORMAT = "hex-image"
VERSION = 1
PAD_LEVELS = 4  # stored sides are multiples of 16, so a VAE with up to four halvings can train on them
UNIT = 1 << PAD_LEVELS


@dataclass(frozen=True)
class ConvertSpec:
    """What a hex picture folder was made with.

    ``base`` caps the shorter side in pixels; ``max_aspect`` caps the longer side as a multiple of it,
    so a 2:1 picture keeps about twice the cells of a square one. ``refine`` is the number of
    back-projection passes that make the stored cells agree with the square picture (3 is enough at
    every density; more only feeds the conversion's own ringing back into the cells).
    """

    density: float = PEAK_EFFICIENCY_DENSITY
    base: int = 1024
    max_aspect: float = 2.0
    refine: int = 3

    def __post_init__(self) -> None:
        if self.density <= 0:
            raise ValueError("density must be positive")
        if self.base < UNIT or self.base % UNIT:
            raise ValueError(f"base must be a positive multiple of {UNIT}")
        if self.max_aspect < 1.0:
            raise ValueError("max_aspect must be at least 1")
        if self.refine < 0:
            raise ValueError("refine must be zero or more")

    @property
    def key(self) -> str:
        return f"d{self.density:g}-b{self.base}-a{self.max_aspect:g}-r{self.refine}-v{VERSION}"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConvertSpec:
        return cls(density=float(data["density"]), base=int(data["base"]), max_aspect=float(data["max_aspect"]),
                   refine=int(data.get("refine", 3)))


def working_size(width: int, height: int, spec: ConvertSpec) -> tuple[int, int, float]:
    """(working width, working height, scale). No picture is enlarged; a small one keeps its pixels.

    The shorter side is capped at ``base`` and the longer at ``max_aspect * base``. At density 1 a
    1024 x 1024 picture keeps about 1.07 M cells (the padding to 16 makes it slightly more), a 2:1
    picture about 2.15 M; at density sqrt(3)/2 those counts are 87 % of these.
    """
    short, long = min(width, height), max(width, height)
    scale = min(1.0, spec.base / max(short, 1), spec.max_aspect * spec.base / max(long, 1))
    return max(1, round(width * scale)), max(1, round(height * scale)), scale


def lattice_for(width: int, height: int, spec: ConvertSpec) -> HexCells:
    """The smallest padded cell patch covering a ``width`` x ``height`` picture."""
    spacing = math.sqrt(2.0 / (math.sqrt(3.0) * spec.density))
    pitch = spacing * SQRT3_2
    rows = math.ceil((height + pitch) / (2.0 * pitch))
    columns = math.ceil((width + 0.5 * spacing) / spacing)
    rows, columns = -(-rows // UNIT) * UNIT, -(-columns // UNIT) * UNIT
    return HexCells(rows, columns, density=spec.density, levels=PAD_LEVELS)


def _psnr(a: Tensor, b: Tensor) -> float:
    error = (a.float() - b.float()).pow(2).mean()
    return float(10.0 * torch.log10(4.0 / error.clamp_min(1e-12)))


def convert(square: Tensor, spec: ConvertSpec, device: str | torch.device = "cpu") -> tuple[Tensor, dict[str, float]]:
    """``(B, C, H, W)`` pictures in [-1, 1] -> uint8 brick fields and the conversion's numbers.

    The returned fields are on the device. ``psnr`` compares the round trip with the source before
    storage; ``psnr_stored`` repeats it after the uint8 quantisation, so the two losses are separate,
    and ``preview`` is the stored field decoded (what a reader of the folder sees).
    """
    square = square.to(device)
    height, width = square.shape[-2:]
    lattice = lattice_for(width, height, spec)
    positions = lattice.positions(0)
    # Below density sqrt(3) the lattice's band is a disc inside the pixels' square band: the removed
    # corners are the conversion's honest loss. Back-projection then makes the stored cells agree
    # with that filtered picture instead of only interpolating it once.
    target = radial_lowpass(square, lattice.cutoff) if not lattice.square_band else square
    field = square_to_hex(target, positions, cutoff=lattice.cutoff)
    for _ in range(spec.refine):
        field = field + square_to_hex(target - hex_to_square(field, positions, width, height, width, height, lattice.cutoff),
                                      positions, cutoff=lattice.cutoff)
    back = hex_to_square(field, positions, width, height, width, height, lattice.cutoff)
    stored = ((field.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    restored = stored.float() / 127.5 - 1.0
    stored_back = hex_to_square(restored, positions, width, height, width, height, lattice.cutoff)
    mse = (back - square).pow(2).mean()
    std = square.float().std().clamp_min(1e-6)
    return stored, {
        "psnr": _psnr(back, square),
        "psnr_stored": _psnr(stored_back, square),
        "relative_rms": float(mse.sqrt() / std),
        "preview": stored_back.float().cpu(),
        "cells": float(lattice.count()),
        "rows": float(lattice.rows),
        "columns": float(lattice.columns),
    }


def decode(field: Tensor, info: Mapping[str, Any], *, stored: bool = True) -> Tensor:
    """A stored uint8 field -> float picture in [-1, 1]."""
    field = field.float()
    return field / 127.5 - 1.0 if stored else field


def preview(field: Tensor, info: Mapping[str, Any], *, stored: bool = True) -> Tensor:
    """A hex field -> the 2D picture it represents, at the picture's working size."""
    value = decode(field, info, stored=stored)
    lattice = HexCells(int(info["rows"]), int(info["columns"]), density=float(info["density"]), levels=PAD_LEVELS)
    width, height = int(info["pixel_width"]), int(info["pixel_height"])
    return hex_to_square(value[None], lattice.positions(0), width, height, width, height, cutoff=lattice.cutoff)[0]


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    os.replace(tmp, path)


def _atomic_safetensors(path: Path, tensor: Tensor, metadata: dict) -> None:
    from safetensors.torch import save_file

    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file({"hex": tensor.contiguous()}, str(tmp), metadata={"info": json.dumps(metadata, sort_keys=True)})
    os.replace(tmp, path)


def _png(path: Path, pixels: Tensor) -> None:
    from PIL import Image

    array = ((pixels.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, optimize=True)


@dataclass(frozen=True)
class HexInfo:
    id: str
    source: str
    source_width: int
    source_height: int
    pixel_width: int
    pixel_height: int
    density: float
    rows: int
    columns: int
    cells: int
    scale: float
    psnr: float
    psnr_stored: float
    relative_rms: float
    file: str
    preview: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HexInfo:
        return cls(**{f: data[f] for f in cls.__dataclass_fields__ if f in data})

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BuildStats:
    converted: int
    reused: int
    skipped: list[tuple[str, str]]
    cells: int
    seconds: float


class HexStore:
    """A folder of hex pictures made with one ``ConvertSpec``; ``index.json`` is the folder's truth."""

    def __init__(self, root: str | Path, spec: ConvertSpec | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        if self.index_path.is_file():
            data = json.loads(self.index_path.read_text(encoding="utf8"))
            if data.get("format") != FORMAT or int(data.get("version", 0)) != VERSION:
                raise ValueError(f"{self.root} is not a hex picture folder (format {data.get('format')!r}, version {data.get('version')!r})")
            self.spec = ConvertSpec.from_dict(data["spec"])
            if spec is not None and spec != self.spec:
                raise ValueError(f"{self.root} was made with {self.spec}, not {spec}")
            self.images = {k: HexInfo.from_dict(v) for k, v in data.get("images", {}).items()}
        else:
            self.spec = spec or ConvertSpec()
            self.images = {}
            self._write_index()

    def _write_index(self) -> None:
        _atomic_json(self.index_path, {"format": FORMAT, "version": VERSION, "spec": asdict(self.spec),
                                      "images": {k: v.to_dict() for k, v in sorted(self.images.items())}})

    def exists(self, image_id: str) -> bool:
        info = self.images.get(image_id)
        return info is not None and (self.root / info.file).is_file()

    def build(self, images: ImageSet, *, device: str | torch.device = "cpu", overwrite: bool = False,
              make_preview: bool = True, progress: Callable[[int, int], None] | None = None,
              should_stop: Callable[[], bool] | None = None) -> BuildStats:
        """Convert every missing picture; an unreadable one is skipped and named, as in the picture crops."""
        import time

        from PIL import Image

        from data.images import to_rgb

        converted = reused = cells = 0
        skipped: list[tuple[str, str]] = []
        started = time.time()
        for n, image_id in enumerate(images.ids, 1):
            if should_stop is not None and should_stop():
                break
            path = images.paths[image_id]
            if not overwrite and self.exists(image_id):
                reused += 1
                cells += self.images[image_id].cells
                if progress:
                    progress(n, len(images))
                continue
            try:
                with Image.open(path) as opened:
                    picture = to_rgb(opened)
                width, height = picture.size
                width2, height2, scale = working_size(width, height, self.spec)
                resized = picture.resize((width2, height2), Image.Resampling.LANCZOS)
                array = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
                square = torch.from_numpy(array).permute(2, 0, 1)[None]
                field, numbers = convert(square, self.spec, device)
                info = HexInfo(
                    id=image_id, source=str(path), source_width=width, source_height=height,
                    pixel_width=width2, pixel_height=height2, density=self.spec.density,
                    rows=int(numbers["rows"]), columns=int(numbers["columns"]), cells=int(numbers["cells"]),
                    scale=scale, psnr=numbers["psnr"], psnr_stored=numbers["psnr_stored"],
                    relative_rms=numbers["relative_rms"], file=f"{image_id}.safetensors",
                    preview=f"preview/{image_id}.png")
                _atomic_safetensors(self.root / info.file, field[0].cpu(), info.to_dict())
                if make_preview:
                    _png(self.root / info.preview, numbers["preview"][0])
                self.images[image_id] = info
                converted += 1
                cells += info.cells
            except Exception as error:  # noqa: BLE001 - one unreadable or corrupt picture must not end a folder
                skipped.append((path, f"{type(error).__name__}: {error}"))
            if n % 4 == 0:
                self._write_index()
            if progress:
                progress(n, len(images))
        self._write_index()
        return BuildStats(converted, reused, skipped, cells, time.time() - started)

    def view(self, images: ImageSet, *, skip_missing: bool = False) -> HexSet:
        present = {i: self.images[i] for i in images.ids if self.exists(i)}
        missing = [i for i in images.ids if i not in present]
        if missing and not skip_missing:
            raise LookupError(f"{len(missing)} image(s) have no hex picture in {self.root} (first: {missing[0]}); build the folder first")
        if not present:
            raise LookupError(f"no image of this set has a hex picture in {self.root}")
        return HexSet(self.root, images, self.spec, present)


@dataclass(frozen=True)
class HexSet:
    """A handle to the hex pictures of some images. Immutable; tensor reads go to the folder."""

    root: Path
    images: ImageSet
    spec: ConvertSpec
    entries: Mapping[str, HexInfo]

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self.entries)

    @property
    def density(self) -> float:
        return self.spec.density

    @property
    def psnr(self) -> dict[str, float]:
        values = [e.psnr for e in self.entries.values()]
        stored = [e.psnr_stored for e in self.entries.values()]
        return {"mean": sum(values) / len(values), "min": min(values), "stored_mean": sum(stored) / len(stored),
                "stored_min": min(stored)}

    @property
    def cells(self) -> int:
        return sum(e.cells for e in self.entries.values())

    def info(self, image_id: str) -> HexInfo:
        return self.entries[image_id]

    def path(self, image_id: str) -> Path:
        return self.root / self.entries[image_id].file

    def preview_path(self, image_id: str) -> Path:
        return self.root / self.entries[image_id].preview

    def load(self, image_id: str, device: str | torch.device = "cpu") -> Tensor:
        from safetensors import safe_open

        with safe_open(str(self.path(image_id)), framework="pt") as handle:
            return handle.get_tensor("hex").to(device)

    def preview(self, image_id: str, device: str | torch.device = "cpu") -> Tensor:
        field = self.load(image_id, device).float() / 127.5 - 1.0
        return preview(field, self.entries[image_id].to_dict(), stored=False)

    def subset(self, ids: Sequence[str]) -> HexSet:
        return HexSet(self.root, self.images, self.spec, {i: self.entries[i] for i in ids})


def crop_shape(columns: int, density: float, levels: int) -> tuple[int, int]:
    """Rows and columns of a patch whose pixel extent is about square. ``columns`` is the long side in cells.

    The columns are rounded to the patch unit first, and the rows follow from the rounded columns, so
    asking again with the answer gives the same patch.
    """
    unit = 1 << levels
    columns = max(unit, round(columns / unit) * unit)
    rows = max(unit, round(round(columns / (2.0 * SQRT3_2)) / unit) * unit)
    return rows, columns


def cell_patch(rows: int, columns: int, levels: int) -> tuple[int, int]:
    """``(rows, columns)`` in cells, rounded to the patch unit a network with ``levels`` halvings needs."""
    unit = 1 << levels
    return max(unit, round(rows / unit) * unit), max(unit, round(columns / unit) * unit)


def square_size(rows: int, columns: int, density: float, levels: int) -> tuple[int, int]:
    """(width, height) of the square picture a hex patch stands for, rounded up so a square network can halve it."""
    unit = 1 << levels
    width, height = HexCells(rows, columns, density=density, levels=levels).pixel_size
    return -(-width // unit) * unit, -(-height // unit) * unit


def mirror(region: Tensor, rows: int, columns: int, flip_rows: bool = False, flip_columns: bool = False) -> Tensor:
    """The ``rows`` x ``columns`` patch of ``region`` (``(C, 2, rows + 1, columns + 1)``), mirrored exactly on the lattice.

    Mirroring maps each parity array onto itself except for a one-cell shift of the odd one, so the odd array
    is read one cell further and its mirror is the flip of the whole extra-wide strip.
    """
    even, odd = region[:, 0], region[:, 1]
    for dim, size, flip in ((1, rows, flip_rows), (2, columns, flip_columns)):
        even = even.narrow(dim, 0, size)
        odd = odd.narrow(dim, 0, size + 1)
        if flip:
            even, odd = even.flip(dim), odd.flip(dim)
        odd = odd.narrow(dim, 0, size)
    return torch.stack((even, odd), dim=1)


class HexCrops:
    """``__call__(batch)`` draws crops of stored hex pictures; ``fixed(n)`` always returns the same ones.

    Stored uint8 fields are read once into an LRU cache; a picture that cannot be read is skipped and remembered.
    Crop positions are uniform over the positions that fit, and ``flip`` mirrors a crop at random in each direction
    (exact on the lattice, see :func:`mirror`). In ``square`` mode the same cell crop is put through the lattice -> 2D converter, so a square VAE
    twin sees exactly the information the hexagonal one sees.
    """

    def __init__(self, images: HexSet, columns: int = 256, seed: int = 0, *, ids: Sequence[str] | None = None,
                 mode: str = "hex", budget_mb: int = 1536, levels: int = PAD_LEVELS, rows: int | None = None,
                 flip: bool = False, shapes: Sequence[tuple[int, int]] | None = None):
        if mode not in ("hex", "square"):
            raise ValueError(f"mode must be 'hex' or 'square', got {mode!r}")
        self.images, self.mode, self.seed, self.levels, self.flip = images, mode, seed, levels, flip
        self.ids = tuple(ids) if ids is not None else images.ids
        if not self.ids:
            raise ValueError("no hex pictures to draw crops from")
        self.rows, self.columns = crop_shape(columns, images.density, levels) if rows is None else cell_patch(rows, columns, levels)
        self.shapes = tuple(cell_patch(r, c, levels) for r, c in shapes) if shapes else ((self.rows, self.columns),)
        if len(self.shapes) > 1 and (self.rows, self.columns) not in self.shapes:
            raise ValueError("the sizes to draw must include the patch size (rows and columns), which the held-out crops use")
        self.budget = budget_mb << 20
        self.generator = np.random.default_rng(seed)
        self.cache: OrderedDict[str, Tensor] = OrderedDict()
        self.unreadable: list[str] = []
        self._held = 0
        self._lock = threading.Lock()

    def _field(self, image_id: str) -> Tensor:
        with self._lock:
            if image_id in self.cache:
                self.cache.move_to_end(image_id)
                return self.cache[image_id]
        try:
            field = self.images.load(image_id)
        except Exception as error:  # noqa: BLE001 - a corrupt file is skipped like an unreadable picture
            raise OSError(f"cannot read hex picture {image_id}: {error}") from error
        with self._lock:
            if image_id not in self.cache:
                self.cache[image_id] = field
                self._held += field.numel() * field.element_size()
            while self._held > self.budget and len(self.cache) > 1:
                evicted = self.cache.popitem(last=False)[1]
                self._held -= evicted.numel() * evicted.element_size()
        return field

    def _crop(self, image_id: str, top: int, left: int, flips: tuple[bool, bool] = (False, False), shape: tuple[int, int] | None = None) -> Tensor:
        """The patch of ``shape`` (default ``rows`` x ``columns``) at ``(top, left)`` as floats; one more row and column are read for a mirror.

        A picture smaller than the patch repeats its last row and column.
        """
        rows, columns = shape or (self.rows, self.columns)
        field = self._field(image_id)
        rows_at = (top + torch.arange(rows + 1)).clamp_(max=field.shape[2] - 1)
        columns_at = (left + torch.arange(columns + 1)).clamp_(max=field.shape[3] - 1)
        region = field[:, :, rows_at][:, :, :, columns_at].float() / 127.5 - 1.0
        return mirror(region, rows, columns, *flips)

    def _square(self, field: Tensor) -> Tensor:
        from .resampling import hex_to_square

        rows, columns = field.shape[-2:]
        lattice = HexCells(rows, columns, density=self.images.density, levels=self.levels)
        width, height = square_size(rows, columns, self.images.density, self.levels)
        source_width, source_height = lattice.pixel_size
        return hex_to_square(field.float()[None], lattice.positions(0), width, height, source_width, source_height, lattice.cutoff)[0]

    def __call__(self, batch: int) -> Tensor:
        """``batch`` crops of one size: the patch size, or when several ``shapes`` are given one of them drawn at random for the whole batch."""
        rows, columns = self.shapes[int(self.generator.integers(0, len(self.shapes)))] if len(self.shapes) > 1 else self.shapes[0]
        parts = []
        for _ in range(len(self.ids) + 8 * batch):
            if len(parts) == batch:
                break
            image_id = self.ids[int(self.generator.integers(0, len(self.ids)))]
            info = self.images.info(image_id)
            top = int(self.generator.integers(0, max(1, info.rows - rows)))
            left = int(self.generator.integers(0, max(1, info.columns - columns)))
            flips = tuple(bool(self.generator.integers(0, 2)) and self.flip for _ in range(2))
            try:
                field = self._crop(image_id, top, left, flips, (rows, columns))
            except OSError:
                if image_id not in self.unreadable:
                    self.unreadable.append(image_id)
                continue
            parts.append(self._square(field) if self.mode == "square" else field)
        if len(parts) < batch:
            raise OSError(f"cannot draw {batch} hex crops: {len(self.unreadable)} of {len(self.ids)} pictures are unreadable")
        return torch.stack(parts)

    def fixed(self, count: int) -> Tensor:
        parts = []
        for k in range(count):
            image_id = self.ids[k % len(self.ids)]
            info = self.images.info(image_id)
            top = max(0, (info.rows - self.rows) // 2)
            left = max(0, (info.columns - self.columns) // 2)
            field = self._crop(image_id, top, left)
            parts.append(self._square(field) if self.mode == "square" else field)
        return torch.stack(parts)
