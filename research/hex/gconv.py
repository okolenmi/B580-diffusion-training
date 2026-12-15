"""p6 group convolutions for the hex VAE: feature fields carry the six 60-degree rotations explicitly.

A group field is ``(B, C, 6, 2, R, J)``: for each rotation ``g`` the slice ``F[:, :, g]`` is a field in the
frame rotated by ``g``. A kernel is seven tap matrices, one per axial neighbour offset (self plus the six
ring offsets, in rotation order); a group convolution mixes slices with kernels rotated to match::

    out[g] = sum_r  Conv_{K_r rotated by g} (F[g - r])

so rotating the input rotates every slice and the output slices permute accordingly (equivariance, up to
the patch borders). ``Lifting`` makes a group field from a plain field (the ``r``-sum over one input), and
``Projection`` sums rotated kernels over slices back to a plain field. Parameters are tied across rotations:
a group conv with ``c`` channels per slice has ``6 rel x 7 taps x c_in x c_out`` weights against a plain
conv's ``7 x C_in x C_out`` -- at ``c = C / sqrt(6)`` the parameter count matches a plain network, at about
6x the arithmetic (each rotated kernel runs as one dense ``Conv2d`` over interleaved parity channels, see
``grid._dense_hex_weight``).

Downs, ups and norms act per slice (shared across rotations); the norm groups are one per channel across
its six rotations, so its statistics are rotation invariant. Frame averaging
(``scripts/bench_frame_averaging.py``) is the cheap approximation of this; this module is the exact
intermediate mixing built to test whether it beats the approximation.

**Verdict (2026-12-15): measured worse and impractical, not adopted.** At 1,200 steps and ~equal
parameters the group net reached 17.06 dB held-out against the plain trunk's 20.70 dB (the sqrt(2)
init fix changed nothing material: 15.59 vs 15.87 dB at step 750). Its step time is ~12x the plain
net's even eager, and activation memory -- group fields plus the rolled/grouped copies saved for
backward -- grew from ~8 GB past 10 GB within 1,200 steps at these small widths, which rules out
bigger networks on this card. Frame averaging (``frame.FrameTrainer``) measured likewise worse
under the fixed one-latent protocol (19.07 vs plain24's 22.84 dB single-pass; see
``scripts/bench_frame_averaging.py``) and is off by default in the trainer. This
module stays as the verified record; do not wire it into the node without a formulation that beats
both numbers in a training comparison.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .frame import _axial, _from_axial, _rot_axial
from .grid import Grid

# Axial neighbour offsets in rotation order: self, then the ring by successive +60 degree steps.
_ring = [(1, 0)]
for _ in range(5):
    _ring.append(_rot_axial(*_ring[-1], 1))
OFFSETS = [(0, 0)] + _ring
_INDEX = {o: k for k, o in enumerate(OFFSETS)}


def _rotated_taps(taps: Tensor, g: int) -> Tensor:
    """``taps (7, Cout, Cin)`` in OFFSETS order, rotated by +60g degrees: tap at offset o gets the weight of Rot_{-g}(o)."""
    perm = [_INDEX[_rot_axial(q, r, (-g) % 6)] for (q, r) in OFFSETS]
    return taps[perm]


_DENSE_INDEX: dict = {}


def _dense_index(cout: int, cin: int, down: bool, device) -> Tensor:
    """Flat tap index per dense-weight entry (interleaved layout), -1 where structurally zero. Cached."""
    key = (cout, cin, down, str(device))
    if key not in _DENSE_INDEX:
        kh, kw = (3, 4) if down else (3, 3)
        idx = torch.full((2, cout, 2, cin, kh, kw), -1, dtype=torch.long)
        co = torch.arange(cout)[:, None]
        ci = torch.arange(cin)[None, :]
        for k, (dq, dr) in enumerate(OFFSETS):
            for p in range(2):
                if down:
                    m = n = 8
                    fi, fj = (2 * m, 2 * n) if p == 0 else (2 * m - 1, 2 * n - 1)
                    q0, r0 = _axial(0, fi, fj)
                    p2, i2, j2 = _from_axial(q0 + dq, r0 + dr)
                    idx[p, :, p2, :, i2 - 2 * m + 1, j2 - 2 * n + 2] = k * cout * cin + co * cin + ci
                else:
                    q0, r0 = _axial(p, 8, 8)
                    p2, i2, j2 = _from_axial(q0 + dq, r0 + dr)
                    idx[p, :, p2, :, i2 - 8 + 1, j2 - 8 + 1] = k * cout * cin + co * cin + ci
        _DENSE_INDEX[key] = idx.permute(1, 0, 3, 2, 4, 5).reshape(-1).to(device)
    return _DENSE_INDEX[key]


def _assemble(taps: Tensor, down: bool = False) -> Tensor:
    """Batched dense weights from taps by one gather (index into the flattened taps, zero-padded)."""
    N, _, Cout, Cin = taps.shape
    kh, kw = (3, 4) if down else (3, 3)
    flat = F.pad(taps.reshape(N, -1), (0, 1))
    idx = _dense_index(Cout, Cin, down, taps.device)
    full = torch.where(idx[None, :] >= 0, idx[None, :], torch.full_like(idx[None, :], flat.shape[1] - 1))
    return flat.gather(1, full.expand(N, -1)).reshape(N, 2 * Cout, 2 * Cin, kh, kw)


def _dense_from_taps(taps: Tensor) -> Tensor:
    """Batched dense weights: ``taps (N, 7, Cout, Cin)`` -> ``(N, 2Cout, 2Cin, 3, 3)`` interleaved-parity weights."""
    return _assemble(taps)


def _conv_plain(x: Tensor, taps: Tensor, bias: Tensor | None) -> Tensor:
    """Plain field (B, Cin, 2, R, J) through one kernel whose taps are ``(7, Cout, Cin)``."""
    return _conv_weight(x, _dense_from_taps(taps[None])[0], _interleaved(bias) if bias is not None else None)


def _conv_weight(x: Tensor, W: Tensor, bias: Tensor | None) -> Tensor:
    B, C, P, R, J = x.shape
    out = F.conv2d(x.reshape(B, 2 * C, R, J), W, bias, padding=1)
    return out.reshape(B, -1, P, R, J)


def _grouped_conv(slices: list[Tensor], W: Tensor, bias: Tensor | None = None, stride: int = 1, padding: int = 0) -> Tensor:
    """One grouped convolution for ``len(slices)`` kernels: ``W (N, 2Cout, 2Cin, kh, kw)``, slices ``(B, 2Cin, R, J)``.

    Returns ``(B, N, 2Cout, Hout, Wout)``. One launch instead of N (the loop form is host-bound: thousands
    of small conv calls per step).
    """
    x = torch.cat(slices, dim=1)
    N, CO2, CI2, kh, kw = W.shape
    out = F.conv2d(x, W.reshape(N * CO2, CI2, kh, kw), bias, stride=stride, padding=padding, groups=N)
    return out.reshape(x.shape[0], N, CO2, *out.shape[2:])


def _rotated_weights(taps: Tensor) -> Tensor:
    """Dense weights for all six rotations of one kernel: ``taps (7, Cout, Cin)`` -> ``(6, 2Cout, 2Cin, 3, 3)``."""
    perm = torch.tensor([[_INDEX[_rot_axial(q, r, (-g) % 6)] for (q, r) in OFFSETS] for g in range(6)], device=taps.device)
    return _dense_from_taps(taps[perm])


def _interleaved(bias: Tensor) -> Tensor:
    return torch.stack((bias, bias), dim=1).reshape(-1)


def _init_taps(taps: Tensor) -> None:
    """Kaiming-uniform over the flattened (Cout, fan-in) view, then scaled to the plain conv's output variance.

    A group conv sums 6 relative rotations x 7 taps x Cin terms per output; kaiming over that fan-in gives
    output variance 1/3, where the plain centre+cross conv gives 2/3 (two independent kaiming draws summed).
    The sqrt(2) restores parity -- without it activations shrink layer over layer and training lags badly.
    """
    nn.init.kaiming_uniform_(taps.reshape(taps.shape[-2], -1), a=5 ** 0.5)
    with torch.no_grad():
        taps.mul_(2 ** 0.5)


class Lifting(nn.Module):
    """Plain field -> group field: one shared kernel, rotated by each of the six rotations."""

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.taps = nn.Parameter(torch.empty(7, cout, cin))
        self.bias = nn.Parameter(torch.zeros(cout))
        _init_taps(self.taps)
        self.register_buffer("mask", mask[None, None, None], persistent=False)
        self.masked = bool((mask != 1).any())

    def forward(self, x: Tensor) -> Tensor:
        B, C, P, R, J = x.shape
        W = _rotated_weights(self.taps)
        out = _grouped_conv([x.reshape(B, 2 * C, R, J)] * 6, W, _interleaved(self.bias).repeat(6), padding=1)
        out = out.reshape(B, 6, -1, P, R, J).permute(0, 2, 1, 3, 4, 5)
        return out * self.mask.to(x.dtype) if self.masked else out


class GroupConv(nn.Module):
    """Group convolution: relative kernels ``(6, 7, Cout, Cin)``, one per relative rotation."""

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.taps = nn.Parameter(torch.empty(6, 7, cout, cin))
        self.bias = nn.Parameter(torch.zeros(cout))
        _init_taps(self.taps)
        perm = torch.tensor([[r * 7 + _INDEX[_rot_axial(q, r_, (-g) % 6)] for (q, r_) in OFFSETS]
                             for g in range(6) for r in range(6)])
        self.register_buffer("_perm", perm, persistent=False)
        self.register_buffer("mask", mask[None, None, None], persistent=False)
        self.masked = bool((mask != 1).any())

    def forward(self, x: Tensor) -> Tensor:
        # one batched assembly for all 36 (g, r) kernels; then per relative rotation r, one grouped
        # convolution over the six output frames (inputs are x rolled by r, no per-pair slice copies)
        taps36 = self.taps.reshape(42, *self.taps.shape[2:])[self._perm]
        W = _dense_from_taps(taps36)
        B, Cin, _, P, R, J = x.shape
        Cout = self.taps.shape[2]
        acc = None
        for r in range(6):
            inp = torch.roll(x, shifts=r, dims=2).permute(0, 2, 1, 3, 4, 5).reshape(B, 6 * 2 * Cin, R, J)
            out_r = F.conv2d(inp, W[r::6].reshape(6 * 2 * Cout, 2 * Cin, 3, 3), None, padding=1, groups=6)
            out_r = out_r.reshape(B, 6, Cout, P, R, J).permute(0, 2, 1, 3, 4, 5)
            acc = out_r if acc is None else acc + out_r
        out = acc + self.bias.view(1, -1, 1, 1, 1, 1)
        return out * self.mask.to(x.dtype) if self.masked else out


def _dense_down_from_taps(taps: Tensor) -> Tensor:
    """Batched dense strided weights: ``taps (N, 7, Cout, Cin)`` -> ``(N, 2Cout, 2Cin, 3, 4)``.

    Used with stride 2 and input padded (2, 1, 1, 1) (left, right, top, bottom): an output reads input
    rows ``2m + kh - 1`` and columns ``2n + kw - 2``. Kernel positions are derived per offset and output
    parity through axial coordinates of the coarse output cells (even ``E[2m,2n]``, odd ``E[2m-1,2n-1]``
    in fine-array terms).
    """
    return _assemble(taps, down=True)


class GroupDown(nn.Module):
    """Strided downsampling of a group field: per-slice ``HexDown`` with the kernel rotated to the slice's frame.

    A plain shared ``HexDown`` per slice would not be equivariant: slice ``g``'s taps must rotate with ``g``
    (the unrotated kernel reads each slice in the wrong frame). Parameters are one shared tap set, exactly
    ``HexDown``'s count.
    """

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.taps = nn.Parameter(torch.empty(7, cout, cin))
        self.bias = nn.Parameter(torch.zeros(cout))
        _init_taps(self.taps)
        self.register_buffer("mask", mask[None, None, None], persistent=False)
        self.masked = bool((mask != 1).any())

    def forward(self, x: Tensor) -> Tensor:
        B, C, G, P, R, J = x.shape
        W = _dense_down_from_taps(torch.stack([_rotated_taps(self.taps, g) for g in range(6)]))
        slices = [F.pad(x[:, :, g].reshape(B, 2 * C, R, J), (2, 1, 1, 1)) for g in range(6)]
        out = _grouped_conv(slices, W, _interleaved(self.bias).repeat(6), stride=2)
        out = out.reshape(B, 6, -1, P, R // 2, J // 2).permute(0, 2, 1, 3, 4, 5)
        return out * self.mask.to(x.dtype) if self.masked else out


class RotatedConv(nn.Module):
    """Per-slice convolution with the kernel rotated to each slice's frame (shared taps, no slice mixing).

    The decoder's up-convolutions: mixing across rotations is the blocks' job; this keeps the plain
    convolution's parameter count while staying equivariant.
    """

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.taps = nn.Parameter(torch.empty(7, cout, cin))
        self.bias = nn.Parameter(torch.zeros(cout))
        _init_taps(self.taps)
        self.register_buffer("mask", mask[None, None], persistent=False)
        self.masked = bool((mask != 1).any())

    def forward(self, F: Tensor) -> Tensor:
        B, C, G, P, R, J = F.shape
        W = _rotated_weights(self.taps)
        slices = [F[:, :, g].reshape(B, 2 * C, R, J) for g in range(6)]
        out = _grouped_conv(slices, W, _interleaved(self.bias).repeat(6), padding=1)
        out = out.reshape(B, 6, -1, P, R, J).permute(0, 2, 1, 3, 4, 5)
        return out * self.mask.to(F.dtype) if self.masked else out


class GroupPointwise(nn.Module):
    """1x1 group convolution: out[g] = sum_r W_r @ F[g-r], W (6, Cout, Cin)."""

    def __init__(self, cin: int, cout: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(6, cout, cin))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None
        nn.init.kaiming_uniform_(self.weight.reshape(cout, -1), a=5 ** 0.5)

    def forward(self, F: Tensor) -> Tensor:
        out = None
        for r in range(6):
            contrib = torch.einsum("oi,bih...->boh...", self.weight[r], torch.roll(F, shifts=r, dims=2))
            out = contrib if out is None else out + contrib
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1, 1, 1)
        return out


class Projection(nn.Module):
    """Group field -> plain field: sum over slices of one shared kernel rotated to each slice's frame."""

    def __init__(self, cin: int, cout: int, mask: Tensor):
        super().__init__()
        self.taps = nn.Parameter(torch.empty(7, cout, cin))
        self.bias = nn.Parameter(torch.zeros(cout))
        _init_taps(self.taps)
        self.register_buffer("mask", mask[None, None], persistent=False)
        self.masked = bool((mask != 1).any())

    def forward(self, F: Tensor) -> Tensor:
        B, C, G, P, R, J = F.shape
        W = _rotated_weights(self.taps)
        slices = [F[:, :, g].reshape(B, 2 * C, R, J) for g in range(6)]
        out = _grouped_conv(slices, W, padding=1)  # (B, g, 2Cout, R, J)
        out = (out.sum(1) + _interleaved(self.bias).view(1, -1, 1, 1)).reshape(B, -1, P, R, J)
        return out * self.mask.to(F.dtype) if self.masked else out


class _AnchorNorm(nn.Module):
    """GroupNorm over a group field with affine tied across rotations (one weight/bias per channel).

    Statistics are per channel over its six rotations and all cells (masked when the grid has margin
    cells), so they are rotation invariant; the tied affine is what keeps the norm equivariant -- an
    independent weight per (channel, rotation) would break it after the first optimizer step.
    """

    def __init__(self, grid: Grid, channels: int, level: int, eps: float = 1e-5):
        super().__init__()
        self.channels, self.eps = channels, eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        mask = grid.mask(level)
        self.masked = mask is not None and bool((mask != 1).any())
        if self.masked:
            self.register_buffer("mask", mask.reshape(1, 1, 1, -1).float(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        B, C, G = x.shape[:3]
        if not self.masked:
            v = x.reshape(B, C * G, -1)
            w = self.weight.repeat_interleave(G)
            b = self.bias.repeat_interleave(G)
            return F.group_norm(v, C, w, b, self.eps).reshape(x.shape)
        v = x.float().reshape(B, C, G, -1)
        n = self.mask.sum() * G
        mean = (v * self.mask).sum((2, 3), keepdim=True) / n
        centered = (v - mean) * self.mask
        var = centered.pow(2).sum((2, 3), keepdim=True) / n
        out = (v - mean) * torch.rsqrt(var + self.eps)
        shape = (1, C, 1, 1, 1, 1)
        return (out * self.weight.view(shape) + self.bias.view(shape)).to(x.dtype) * self.mask.reshape(1, 1, 1, -1).to(x.dtype)


def _group_norm(grid: Grid, channels: int, level: int) -> nn.Module:
    return _AnchorNorm(grid, channels, level)


class _Block(nn.Module):
    """Residual block on group fields, mirroring ``vae.Block`` with group convolutions."""

    def __init__(self, grid: Grid, cin: int, cout: int, level: int):
        super().__init__()
        self.norm1 = _group_norm(grid, cin, level)
        self.conv1 = GroupConv(cin, cout, grid.mask(level))
        self.norm2 = _group_norm(grid, cout, level)
        self.conv2 = GroupConv(cout, cout, grid.mask(level))
        self.skip = GroupPointwise(cin, cout) if cin != cout else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        return self.skip(x) + h


class GConvVAE(nn.Module):
    """A ``GridVAE`` twin whose layers are p6 group convolutions. ``widths`` are channels *per rotation*.

    Hex grids only (the norm and the tap geometry assume the hex lattice). Parameter count at widths
    ``(13, 26, 52, 52)`` is near the plain ``(32, 64, 128, 128)`` network's; see the module docstring.
    """

    def __init__(self, grid: Grid, widths: tuple[int, ...] = (13, 26, 52, 52), blocks: int = 1,
                 latent: int = 4, channels: int = 3):
        super().__init__()
        self.grid, self.latent = grid, latent
        last = grid.levels
        self.stem = Lifting(channels, widths[0], grid.mask(0))
        self.enc, self.downs = nn.ModuleList(), nn.ModuleList()
        cin = widths[0]
        for level, width in enumerate(widths):
            for _ in range(blocks):
                self.enc.append(_Block(grid, cin, width, level))
                cin = width
            if level < last:
                self.downs.append(GroupDown(cin, cin, grid.mask(level + 1)))
        self.mid_in = nn.Sequential(_Block(grid, cin, cin, last), _Block(grid, cin, cin, last))
        self.moments_norm = _group_norm(grid, cin, last)
        self.moments = GroupPointwise(cin, 2 * latent)
        self.expand = GroupPointwise(latent, cin)
        self.mid_out = nn.Sequential(_Block(grid, cin, cin, last), _Block(grid, cin, cin, last))
        self.dec, self.ups = nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(len(widths))):
            for _ in range(blocks + 1):
                self.dec.append(_Block(grid, cin, widths[level], level))
                cin = widths[level]
            if level > 0:
                self.ups.append(nn.ModuleList([grid.up(level - 1), RotatedConv(cin, cin, grid.mask(level - 1))]))
        self.out_norm = _group_norm(grid, cin, 0)
        self.out = Projection(cin, channels, grid.mask(0))
        self.blocks = blocks

    def _per_slice(self, module: nn.Module, x: Tensor) -> Tensor:
        # (B, C, 6, 2, R, J) -> (B*6, C, 2, R, J), apply, and back (dims 0 and 2 are not adjacent)
        B, C, G, P, R, J = x.shape
        y = module(x.permute(0, 2, 1, 3, 4, 5).reshape(-1, C, P, R, J))
        return y.reshape(B, G, C, P, *y.shape[3:]).permute(0, 2, 1, 3, 4, 5)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h, k = self.stem(x), 0
        for level in range(self.grid.levels + 1):
            for _ in range(self.blocks):
                h = self.enc[k](h)
                k += 1
            if level < self.grid.levels:
                h = self.downs[level](h)
        moments = self.moments(F.silu(self.moments_norm(self.mid_in(h))))
        mean, logvar = moments.chunk(2, dim=1)
        return mean, logvar.clamp(-30.0, 20.0)

    def decode(self, z: Tensor) -> Tensor:
        h, k = self.mid_out(self.expand(z)), 0
        for level in reversed(range(self.grid.levels + 1)):
            for _ in range(self.blocks + 1):
                h = self.dec[k](h)
                k += 1
            if level > 0:
                up, conv = self.ups[self.grid.levels - level]
                h = conv(self._per_slice(up, h))
        return self.out(F.silu(self.out_norm(h)))

    def sample(self, mean: Tensor, logvar: Tensor) -> Tensor:
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        mask = self.grid.mask(self.grid.levels)
        return z if mask is None else z * mask.to(z)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean, logvar = self.encode(x)
        return self.decode(self.sample(mean, logvar)), mean, logvar
