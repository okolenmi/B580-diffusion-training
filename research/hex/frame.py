"""Frame averaging for the hex VAE trainer: one shared trunk over all six 60-degree rotations of a crop.

**Verdict (2026-12-15): measured worse on both readings, not the trainer default.** At 2,000 steps
and equal trunk samples (``scripts/bench_frame_averaging.py``, fixed protocol): one-latent PSNR
19.07 dB against a plain batch-24 trunk's 22.84 dB, and the six-rotation average itself 23.16 dB
against 23.38 dB for the same ensemble on the plain net. Training on the pixel average lets the
six branches cancel each other's errors, so individual passes degrade after ~750 steps while the
average keeps improving. The six-from-one-code readings (``decsix``/``latsix`` in the bench) are likewise
last (17.60/17.90 dB), with a half-latent-row centre-offset caveat recorded in the bench docstring. At
20,000 steps (~9,890s, model saved in ``output/saved/``) ``six`` reaches 28.60 dB (past 27 at step 7,000,
``single`` flat 19.08); plain fine-tuning from those weights recovers single to 24.16 in 250 steps and
24.96 in 2,000, still 1.24 dB behind an equal-time plain24 run's 26.20 single (bench docstring has the
curve). Kept as the verified research record, like ``gconv``; the node port
``frame_average`` defaults off. The trainer draws a crop twice the patch size, rotates the whole
crop by each +60g degrees (axial pull-maps about the crop centre, so every centre-patch cell has a true
source in every frame), runs the shared trunk on the six centre patches as one batch, counter-rotates
the reconstructions and averages them with coverage weights (patch corners are covered by fewer frames).
Evaluation mirrors training branch by branch. Rotating the patch itself instead (replicate-filled
wedges) measured 2.9 dB *worse* than plain, which is why the source crop is doubled.

``VAETrainer`` is subclassed only in how a batch is turned into reconstructions and loss; optimiser,
EMA, scales and export are the base trainer's, and saved models are plain grids' state dicts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .vae import VAETrainer, masked_mean


def _axial(p: int, i: int, j: int) -> tuple[int, int]:
    r = 2 * i if p == 0 else 2 * i - 1
    return j - (r + (r & 1)) // 2, r


def _from_axial(q: int, r: int) -> tuple[int, int, int]:
    p = r & 1
    i = r // 2 if p == 0 else (r + 1) // 2
    return p, i, q + (r + (r & 1)) // 2


def _rot_axial(q: int, r: int, g: int) -> tuple[int, int]:
    x, z = q, r
    y = -x - z
    for _ in range(g % 6):
        x, y, z = -z, -x, -y
    return x, z


def _pull_maps(patch_shape: tuple[int, int], big_shape: tuple[int, int], g: int, device) -> Tensor:
    """Flat source indices rotating dest patch cells by +60g degrees, reading from a bigger crop.

    Patch and big crop share their centre even cell; a dest cell outside the big crop's rotated footprint
    reads the appended zero cell (index ``2*Rb*Jb``).
    """
    Rp, Jp = patch_shape
    Rb, Jb = big_shape
    qc, rc = _axial(0, Rb // 2, Jb // 2)
    qp, rp = _axial(0, Rp // 2, Jp // 2)
    out = []
    for p in range(2):
        for i in range(Rp):
            for j in range(Jp):
                q, r = _axial(p, i, j)
                sq, sr = _rot_axial(q - qp, r - rp, (-g) % 6)
                sp, si, sj = _from_axial(sq + qc, sr + rc)
                out.append((sp * Rb + si) * Jb + sj if 0 <= si < Rb and 0 <= sj < Jb else 2 * Rb * Jb)
    return torch.tensor(out, device=device)


def _pull(x: Tensor, index: Tensor) -> Tensor:
    """``x (B,C,2,R,J)`` gathered by flat pull indices (last index reads an appended zero cell)."""
    shape = x.shape
    flat = F.pad(x.reshape(*shape[:2], -1), (0, 1))
    return flat.index_select(-1, index).reshape(*shape)


class FrameTrainer(VAETrainer):
    """``VAETrainer`` whose source returns crops of ``big_shape`` and whose loss is on the frame-averaged
    reconstruction of the centre ``patch_shape`` (see module docstring)."""

    def __init__(self, model, source, config, device, autocast=None, compile: bool = False, resumed: int = 0, scales=None,
                 *, patch_shape: tuple[int, int]):
        super().__init__(model, source, config, device, autocast, compile=compile, resumed=resumed, scales=scales)
        self.patch_shape = patch_shape
        self.big_shape = (2 * patch_shape[0], 2 * patch_shape[1])
        self.fwd_maps = torch.stack([_pull_maps(patch_shape, self.big_shape, g, self.device) for g in range(6)])
        self.inv_maps = torch.stack([_pull_maps(patch_shape, patch_shape, (-g) % 6, self.device) for g in range(6)])
        Rp, Jp = patch_shape
        self.coverage = sum((m < 2 * Rp * Jp).float().reshape(2, Rp, Jp) for m in self.inv_maps)

    def _centre(self, big: Tensor) -> Tensor:
        Rp, Jp = self.patch_shape
        Rb, Jb = self.big_shape
        return big[..., (Rb - Rp) // 2:(Rb - Rp) // 2 + Rp, (Jb - Jp) // 2:(Jb - Jp) // 2 + Jp]

    def _frames(self, big: Tensor) -> Tensor:
        B = big.shape[0]
        flat = F.pad(big.reshape(B, big.shape[1], -1), (0, 1))
        return torch.cat([flat.index_select(-1, self.fwd_maps[g]).reshape(B, big.shape[1], 2, *self.patch_shape)
                          for g in range(6)], dim=0)

    def _average(self, frames_out: Tensor, batch: int) -> Tensor:
        """Counter-rotate six frame outputs (any channel count) and coverage-average them."""
        parts = frames_out.reshape(6, batch, *frames_out.shape[1:])
        out = None
        for g in range(6):
            back = _pull(parts[g], self.inv_maps[g])
            out = back if out is None else out + back
        return out / self.coverage

    def _forward_backward(self, network, big: Tensor) -> dict[str, Tensor]:
        with torch.autocast(self.device.type, dtype=self.autocast, enabled=self.autocast is not None):
            recon_f, mean, logvar = network(self._frames(big))
        recon = self._average(recon_f, big.shape[0])
        target = self._centre(big)
        l1 = masked_mean((recon.float() - target.float()).abs(), self.grid.mask(0))
        kl = masked_mean(0.5 * (mean.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()), self.grid.mask(self.grid.levels))
        loss = l1 + self.config.kl * kl
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        return {"loss": loss.detach(), "l1": l1.detach(), "kl": kl.detach()}

    @torch.no_grad()
    def _reconstruct_field(self, big: Tensor) -> Tensor:
        frames = self._frames(big.to(self.device))
        mean_f, _ = self.average.encode(frames)
        b = big.shape[0]
        rec_f = self.average.decode(mean_f)
        return self._average(rec_f, b)

    @torch.no_grad()
    def evaluate(self, big: Tensor) -> dict[str, float]:
        recon = self._reconstruct_field(big)
        floor = self.grid.to_square(self._centre(big.to(self.device)))
        trip = self.grid.to_square(recon)
        psnr = lambda a, b: float(10 * torch.log10(4.0 / (a.float() - b.float()).pow(2).mean().clamp_min(1e-12)))  # noqa: E731
        # One pass over the unrotated patch: one latent, which is all a denoiser gets. "psnr" above averages six latent codes.
        mean, _ = self.average.encode(self._centre(big.to(self.device)))
        single = self.grid.to_square(self.average.decode(mean))
        return {"psnr": psnr(trip, floor), "psnr_single": psnr(single, floor), "latent_samples": self._cells(self.grid.levels)}

    @torch.no_grad()
    def latent_scale(self, big: Tensor) -> float:
        """1 / std of the *single-pass* latent means of the centre patch: downstream latents are encoded in
        one pass, so the saved scale must describe those, not the average of six rotated latent means
        (whose std is shrunk by the averaging)."""
        mean, _ = self.average.encode(self._centre(big.to(self.device)))
        mask = self.grid.mask(self.grid.levels)
        values = mean.float() if mask is None else mean.float()[mask.expand_as(mean).bool()]
        return float(1.0 / values.std().clamp_min(1e-6))

    @torch.no_grad()
    def reconstruct(self, big: Tensor) -> Tensor:
        """Single-pass reconstruction of the centre patch: what the saved model delivers downstream.
        (``_reconstruct_field``'s six-pass average is the training objective, not a deliverable.)"""
        mean, _ = self.average.encode(self._centre(big.to(self.device)))
        return self.grid.to_square(self.average.decode(mean)).float().cpu()

    @torch.no_grad()
    def reconstruct_six(self, big: Tensor) -> Tensor:
        """The six-pass average of the centre patch: the picture the reported ``psnr`` scores (six latent codes, not a deliverable)."""
        return self.grid.to_square(self._reconstruct_field(big)).float().cpu()

    @torch.no_grad()
    def converted(self, big: Tensor) -> Tensor:
        return self.grid.to_square(self._centre(big.to(self.device))).float().cpu()
