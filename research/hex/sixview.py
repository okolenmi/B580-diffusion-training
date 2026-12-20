"""A square picture as six hex latents and back: the picture read through each of the six 60-degree turns by a trained Hex VAE.

The picture is mirrored outward until a field of hex cells holds every turn of the picture-sized window with true content, converted to the lattice once
(as the stored hex pictures are), turned six ways by ``Rotations`` and encoded as one batch. The six latents are those of the VAE's frame-averaged
training: a turn of the latent about its centre cell is the latent of the turned picture, because the window's sides are multiples of 16 cells.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .heximage import ConvertSpec, convert, decode, lattice_for
from .lattice import SQRT3_2
from .rotations import Rotations
from .spec import GridSpec, VAESpec
from .vae import HexVAEModel

_SLACK = 4  # pixels beyond the circumscribed circle, so rounding in cells never leaves a corner empty


def mirrored(pictures: Tensor, left: int, top: int, right: int, bottom: int) -> Tensor:
    """``pictures`` extended by mirroring, also by more than their own size (the border is reflected again)."""
    for before, after, axis in ((left, right, 3), (top, bottom, 2)):
        while before or after:
            size = pictures.shape[axis]
            b, a = min(before, size - 1), min(after, size - 1)
            pad = (b, a, 0, 0) if axis == 3 else (0, 0, b, a)
            pictures, before, after = F.pad(pictures, pad, mode="reflect"), before - b, after - a
    return pictures


class SixViews:
    """Encoder and decoder of the six views of ``height`` x ``width`` pictures for one Hex VAE. ``chunk`` frames go through the network at once."""

    def __init__(self, model: HexVAEModel, height: int, width: int, device: torch.device | str, autocast: torch.dtype | None = None, chunk: int = 6):
        saved = GridSpec.from_dict(model.extra["grid"])
        if saved.kind != "hex":
            raise ValueError(f"six views need a hex VAE, this one is on a {saved.kind} grid")
        if saved.levels > 4:
            raise ValueError(f"the window sides are multiples of 16 cells: a VAE halving {saved.levels} times needs a larger multiple")
        self.device, self.autocast, self.chunk, self.size = torch.device(device), autocast, chunk, (height, width)
        spec = ConvertSpec(density=saved.density)
        patch = lattice_for(width, height, spec)
        turns = self._enclose(patch)
        big_rows, big_columns = turns.big_shape
        # The picture sits in the middle of a padded picture that converts to exactly the big field (the conversion covers a size with one cell to spare).
        padded_w, padded_h = int((big_columns - 0.5) * patch.spacing), int((2 * big_rows - 1) * patch.spacing * SQRT3_2)
        left, top = (padded_w - width) // 2, (padded_h - height) // 2
        self.pad, self.turns, self.patch = (left, top, padded_w - width - left, padded_h - height - top), turns, patch
        self.convert_spec = ConvertSpec(density=saved.density, base=-(-max(padded_h, padded_w) // 16) * 16, max_aspect=1.0)
        if lattice_for(padded_w, padded_h, self.convert_spec).shape != turns.big_shape:
            raise ValueError(f"a {padded_w}x{padded_h} padded picture does not convert to the {turns.big_shape} cells the turns were made for")
        grid = GridSpec("hex", rows=patch.rows, columns=patch.columns, density=saved.density, levels=saved.levels, tight=True).build()
        self.grid = grid
        self.net = VAESpec.from_dict(model.extra["vae"]).build(grid)
        self.net.load_state_dict(model.state)
        self.net.to(self.device).eval()
        self.latent_scale = float(model.extra.get("latent_scale", 1.0))
        self._offset = (round(left - ((big_columns - patch.columns) // 2) * patch.spacing), round(top - 2 * ((big_rows - patch.rows) // 2) * patch.spacing * SQRT3_2))

    def _enclose(self, patch) -> Rotations:
        """The smallest big field (sides in steps of 16 cells) from which all six turns of the window are cut with true content."""
        height, width = self.size
        pitch = patch.spacing * SQRT3_2
        radius = 0.5 * math.hypot(width, height) + _SLACK
        rows = max(patch.rows, -(-math.ceil(radius / pitch) // 16) * 16)
        columns = max(patch.columns, -(-math.ceil(2 * radius / patch.spacing) // 16) * 16)
        for _ in range(8):
            turns = Rotations((patch.rows, patch.columns), (rows, columns), self.device)
            if turns.complete:
                return turns
            rows, columns = rows + 16, columns + 16
        raise ValueError(f"no field made every turn of a {width}x{height} picture whole")

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """``(6, channels, 2, rows, columns)`` of one picture's views."""
        return (6, *self.grid.noise_shape(1, self.net.latent, self.grid.levels)[1:])

    def frames(self, pictures: Tensor) -> Tensor:
        """``(B,3,H,W)`` in [-1, 1] -> ``(6B,3,2,R,J)`` hex fields, turn-major (the stored fields' quantisation included)."""
        padded = mirrored(pictures.to(self.device).float(), *self.pad)
        stored, _ = convert(padded, self.convert_spec, self.device)
        return self.turns.frames(decode(stored, {}))

    @torch.no_grad()
    def encode(self, pictures: Tensor) -> Tensor:
        """``(B,3,H,W)`` -> the posterior means ``(B,6,C,2,r,j)`` of the six turns, as the encoder gives them (not multiplied by ``latent_scale``)."""
        frames = self.frames(pictures)
        out = []
        for part in frames.split(self.chunk):
            with torch.autocast(self.device.type, dtype=self.autocast, enabled=self.autocast is not None):
                out.append(self.net.encode(part)[0].float())
        means = torch.cat(out)
        return means.reshape(6, len(pictures), *means.shape[1:]).transpose(0, 1)

    @torch.no_grad()
    def decode(self, latents: Tensor) -> Tensor:
        """``(B,6,C,2,r,j)`` -> the pictures ``(B,3,H,W)``: six decodes, counter-turned and averaged over the cells each reaches, then read back onto pixels."""
        batch = latents.shape[0]
        flat = latents.to(self.device).transpose(0, 1).reshape(6 * batch, *latents.shape[2:])
        out = []
        for part in flat.split(self.chunk):
            with torch.autocast(self.device.type, dtype=self.autocast, enabled=self.autocast is not None):
                out.append(self.net.decode(part).float())
        return self.picture(self.turns.average(torch.cat(out), batch))

    def picture(self, field: Tensor) -> Tensor:
        """A window's hex field ``(B,3,2,R,J)`` as pixels of the picture's size."""
        square = self.grid.to_square(field)
        (height, width), (left, top) = self.size, self._offset
        return square[..., top:top + height, left:left + width]
