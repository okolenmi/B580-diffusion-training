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
from torch import Tensor

from .rotations import Rotations
from .vae_trainer import VAETrainer


class FrameTrainer(VAETrainer):
    """``VAETrainer`` whose source returns crops of ``big_shape`` and whose loss is on the frame-averaged
    reconstruction of the centre ``patch_shape`` (see module docstring)."""

    def __init__(self, model, source, config, device, precision=None, compile: bool = False, resumed: int = 0, scales=None, siblings=None,
                 *, patch_shape: tuple[int, int]):
        super().__init__(model, source, config, device, precision, compile=compile, resumed=resumed, scales=scales, siblings=siblings)
        self.patch_shape = patch_shape
        self.big_shape = (2 * patch_shape[0], 2 * patch_shape[1])
        self.turns = Rotations(patch_shape, self.big_shape, self.device)
        self._turned = {patch_shape: self.turns}

    def _patch_of(self, big: Tensor) -> tuple[int, int]:
        return (big.shape[-2] // 2, big.shape[-1] // 2)

    def _rotations(self, patch: tuple[int, int]) -> Rotations:
        if patch not in self._turned:
            self._turned[patch] = Rotations(patch, (2 * patch[0], 2 * patch[1]), self.device)
        return self._turned[patch]

    def _forward_backward(self, network, big: Tensor, grid) -> dict[str, Tensor]:
        turns = self._rotations(self._patch_of(big))
        with self._autocast():
            recon_f, mean, logvar = network(turns.frames(big))
        return self._backward(turns.average(recon_f, big.shape[0]), turns.centre(big), mean, logvar, grid)

    def _view(self, big: Tensor) -> Tensor:
        """The unrotated centre patch: one pass, one latent, which is all a denoiser gets (so the saved latent scale describes those, not the average of
        six rotated latent means, whose std the averaging shrinks)."""
        return self.turns.centre(big)

    def _scored(self, big: Tensor) -> Tensor:
        """The six-pass average, the training objective: ``psnr`` averages six latent codes."""
        mean, _ = self.average.encode(self.turns.frames(big.to(self.device)))
        return self.turns.average(self.average.decode(mean), big.shape[0])

    @torch.no_grad()
    def evaluate(self, big: Tensor) -> dict[str, float]:
        floor = self.grid.to_square(self._view(big.to(self.device)))
        return {**super().evaluate(big), **self._scores(super()._scored(big), floor, "psnr_single")}

    @torch.no_grad()
    def reconstruct_six(self, big: Tensor) -> Tensor:
        """The six-pass average of the centre patch: the picture the reported ``psnr`` scores (not a deliverable)."""
        return self.grid.to_square(self._scored(big)).float().cpu()
