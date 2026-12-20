"""The six 60-degree turns of a brick-lattice field about its centre cell: windows of a field read through each turn, and the way back.

A turn maps lattice cells onto lattice cells, so it is a gather by precomputed indices, exact and without resampling. ``Rotations`` is
shared by the frame-averaging trainer (which averages the six passes' reconstructions) and the distillation data (which keeps the six
passes' latents).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def axial(parity: int, i: int, j: int) -> tuple[int, int]:
    r = 2 * i if parity == 0 else 2 * i - 1
    return j - (r + (r & 1)) // 2, r


def _split(q: Tensor, r: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Axial ``(q, r)`` -> (parity, row, column) of the brick arrays."""
    parity = r & 1
    row = torch.where(parity == 0, torch.div(r, 2, rounding_mode="floor"), torch.div(r + 1, 2, rounding_mode="floor"))
    return parity, row, q + torch.div(r + parity, 2, rounding_mode="floor")


def pull_maps(patch_shape: tuple[int, int], big_shape: tuple[int, int], g: int, device) -> Tensor:
    """Flat source indices rotating dest patch cells by +60g degrees, reading from a bigger field.

    Patch and big field share their centre even cell; a dest cell outside the big field's rotated footprint reads the appended zero cell (index ``2*Rb*Jb``).
    """
    Rp, Jp = patch_shape
    Rb, Jb = big_shape
    qc, rc = axial(0, Rb // 2, Jb // 2)
    qp, rp = axial(0, Rp // 2, Jp // 2)
    parity = torch.arange(2, device=device).view(2, 1, 1)
    i = torch.arange(Rp, device=device).view(1, Rp, 1)
    j = torch.arange(Jp, device=device).view(1, 1, Jp)
    r = torch.where(parity == 0, 2 * i, 2 * i - 1).expand(2, Rp, Jp)
    q = j - torch.div(r + (r & 1), 2, rounding_mode="floor")
    x, z = q - qp, r - rp
    y = -x - z
    for _ in range((-g) % 6):
        x, y, z = -z, -x, -y
    sp, si, sj = _split(x + qc, z + rc)
    inside = (si >= 0) & (si < Rb) & (sj >= 0) & (sj < Jb)
    return torch.where(inside, (sp * Rb + si) * Jb + sj, torch.full_like(si, 2 * Rb * Jb)).reshape(-1)


def pull(x: Tensor, index: Tensor) -> Tensor:
    """``x (B,C,2,R,J)`` gathered by flat pull indices (last index reads an appended zero cell)."""
    shape = x.shape
    flat = F.pad(x.reshape(*shape[:2], -1), (0, 1))
    return flat.index_select(-1, index).reshape(*shape)


class Rotations:
    """``patch_shape`` windows of a ``big_shape`` field, one per turn g = 0..5 (+60g degrees about the shared centre), and the counter-turn that averages
    their outputs back into one patch. Cells a counter-turned frame does not reach (patch corners) are averaged over the frames that do (``coverage``)."""

    def __init__(self, patch_shape: tuple[int, int], big_shape: tuple[int, int], device):
        if (big_shape[0] - patch_shape[0]) % 2 or (big_shape[1] - patch_shape[1]) % 2:
            raise ValueError(f"the centre cell of a {patch_shape} patch is the centre cell of a {big_shape} field only when each side differs by an even number of cells")
        self.patch_shape, self.big_shape = patch_shape, big_shape
        self.forward = torch.stack([pull_maps(patch_shape, big_shape, g, device) for g in range(6)])
        self.back = torch.stack([pull_maps(patch_shape, patch_shape, (-g) % 6, device) for g in range(6)])
        Rp, Jp = patch_shape
        self.coverage = sum((m < 2 * Rp * Jp).float().reshape(2, Rp, Jp) for m in self.back)

    @property
    def complete(self) -> bool:
        """Whether every cell of every frame has true content in the big field (no frame reads the empty cell)."""
        return bool((self.forward < 2 * self.big_shape[0] * self.big_shape[1]).all())

    def centre(self, big: Tensor) -> Tensor:
        """The unturned window of a big field (what ``frames`` shows as turn 0)."""
        Rp, Jp = self.patch_shape
        Rb, Jb = self.big_shape
        return big[..., (Rb - Rp) // 2:(Rb - Rp) // 2 + Rp, (Jb - Jp) // 2:(Jb - Jp) // 2 + Jp]

    def frames(self, big: Tensor) -> Tensor:
        """``(B,C,2,Rb,Jb)`` -> ``(6B,C,2,Rp,Jp)``, turn-major: rows ``g*B .. (g+1)*B`` are turn g."""
        B = big.shape[0]
        flat = F.pad(big.reshape(B, big.shape[1], -1), (0, 1))
        return torch.cat([flat.index_select(-1, self.forward[g]).reshape(B, big.shape[1], 2, *self.patch_shape) for g in range(6)], dim=0)

    def average(self, frames_out: Tensor, batch: int) -> Tensor:
        """Counter-turn six frames' outputs (any channel count, ordered as ``frames`` gives them) and average them by coverage."""
        parts = frames_out.reshape(6, batch, *frames_out.shape[1:])
        out = None
        for g in range(6):
            back = pull(parts[g], self.back[g])
            out = back if out is None else out + back
        return out / self.coverage
