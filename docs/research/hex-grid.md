# Hexagonal grids for the network

Status: planned, 2026-12-12. Idea by the owner. Built so far: `research/hexgrid.py` (lattice, axial storage, masked convolution) and
`tests/check_research.py`. Nothing here has been run on real latents or a real model.

## The idea

A square grid has two kinds of neighbours (side, distance 1; diagonal, distance 1.41), so a 3x3 convolution mixes unequal distances and diagonal structure is
awkward. A hexagonal lattice has six neighbours at one distance. The hope is a network whose local connections are cleaner, and so learns the same with
fewer parameters or learns more with the same ones. The test is a hexagonal network against a square twin under the same budget, not a belief that it must win.

## What is known (read, not measured by us)

- **Hoogeboom et al., [HexaConv](https://arxiv.org/abs/1803.02108)** (ICLR 2018): hexagonal sampling is more efficient for signals band-limited to a
  circle; small round 7-tap hexagonal filters beat square 3x3 ones at the same parameter count (the paper's claim). The lattice is stored in **axial
  coordinates**, which makes it isomorphic to Z^2: an ordinary convolution runs on it with two kernel corners masked, feature maps and filters
  re-masked after every convolution and update so the padding stays zero. Square images are resampled to the lattice with **bilinear interpolation**
  (for CIFAR-10 they say the loss is acceptable). Results (error, CIFAR-10): square 11.50, axial square 11.25, p6 axial 9.98, p6m axial 8.64, but the
  larger gains come from the rotation-symmetry groups, not from the lattice alone; on AID square 19.3 vs p6 axial 8.7 (the baseline there is not like for like). Only these
  two small classification benchmarks were tested; costs the paper names: padding in axial storage, masking overhead, an offset layout that needs a custom kernel.
- Not found in a quick look: a diffusion model or U-Net on a hexagonal lattice. Search before building further.
- The 3D lattice with 12 equal neighbours is the face-centred cubic (close-packed) one, cells rhombic dodecahedra. The body-centred one (truncated
  octahedra) has 8 near and 6 farther neighbours, so it does not have the property. (Geometry, not literature.)

## What the build already shows (synthetic signals, `tests/check_research.py`)

- The six taps of the masked kernel are one spacing from the centre; a square grid's eight are at two distances. One impulse through the hexagonal
  convolution reaches exactly seven cells.
- Equal sample density: a lattice over a 64 x 64 grid has 4,012 samples for the 3,969 pixel-centre area.
- **The conversion loses detail.** Relative RMS error of square -> hex -> square (bilinear both ways), measured on a 64 x 64 stand-in: smooth field 0.023
  (bicubic 0.012), fine stripes near the pixel limit 0.59, white noise 0.64. Noise is the worst case, and **diffusion noise is white noise**.
- **Axial storage wastes cells**: the strip that holds a square picture is 63 % inside (128 x 128 latent: 16,235 samples in 25,893 cells), so a naive
  implementation spends about 1.6x the compute and memory per sample before the 7/9 saving of the kernel. The offset layout avoids it and needs a
  custom kernel (HexaConv's own remark). This cost is real and unsolved here.

## What changes for a U-Net

- Convolutions: hexagonal masked 3x3. Down-sampling: taking every second `q` and `r` of a lattice is again a hexagonal lattice at twice the spacing
  (4 times fewer samples), so stride 2 works. Up-sampling the same way.
- Attention has no position code in SDXL's U-Net (position comes from the convolutions), so it works on any token set; the cells outside the picture
  must be masked out of the keys.
- Latents come from SDXL's VAE on a square grid; the student's input is the lattice sampling of them and its output is read back to the square grid, so a
  hexagonal student can sit in an ordinary sampler. That makes the conversion part of the model, and its loss a floor on what the student can do.

## The central problem: noise

A diffusion model removes white noise. White noise does not survive resampling (0.64 error above), and the student must work with noise that was put
into the square latent. Two clean ways, to be decided by measurement:

- **A. Native hexagonal diffusion.** Noise is drawn on the lattice; the student denoises in the hexagonal domain only; the teacher is asked about the
  resampled noisy input `R(x_t)`, whose noise is smoother than the teacher was trained on. Distil the **clean-image prediction** (smooth, survives
  conversion) rather than the noise prediction.
- **B. Wrapped student.** Noise stays square; the student is `R(S(H(x_t)))`. The output (noise-like) has to pass through `R`, which cannot reproduce
  white noise, so the sampler's step is wrong at the high-frequency end by construction. Expected to be worse at high noise.

Stage 1 below measures whether A is viable at all.

## Plan, in stages (each stage is a decision point)

1. **Conversion floor on real data** (no training). On real cached latents: error of `R(H(x0))`; and the teacher's behaviour on resampled noise: the
   teacher's clean-image prediction from `R(H(x0) + sigma * hex noise)` against its prediction from the genuine square noisy latent and against the true
   `x0`, over timesteps. If the teacher cannot read resampled-noise inputs, A is dead before any student exists; if the error at low `t` is above what a
   student could make up, the lattice is too lossy. Needs: the SDXL UNet frozen, the latent cache, the lattice. Cheap.
2. **Twin students, same budget** (the comparison that answers the question). A small U-Net (hundreds of millions of parameters at most, well below SDXL's
   2.6 billion), once with square convolutions and once with hexagonal ones, same width and depth, trained with the same distillation loss on the same
   data and steps; compare the loss curves and the pictures at equal steps and equal parameters. Hexagonal also has 7/9 of the taps, so a second pair
   with equal compute is needed to say which advantage it is. The teacher stays a frozen SDXL UNet in bf16 (about 5 GB) next to the student, or its
   outputs on fixed (image, timestep, noise) tuples are cached to disk (about 130 kB per latent-sized output) so that it need not be loaded at all.
3. **Initialisation from the teacher** (only if 2 shows the hexagonal twin is not worse): keep the 7 neighbour taps of each teacher 3x3 kernel and drop
   the two corners, against random initialisation, at equal steps. The geometry of a square-trained kernel on a lattice is only approximately right;
   whether it helps is a hypothesis.
4. **Scale or stop.** Decide from 2 and 3 whether a larger run is worth it.

### Distillation, concretely (to be built after stage 1)

- A **teacher slot** next to the trainer: a frozen denoiser queried each step under `no_grad` with the same noisy input and timestep, or an offline
  cache of its outputs; the student, its optimizer and the loss belong to the research code, not the product trainer.
- Loss: clean-image prediction of the student against the teacher's (in the student's domain, `H` of the teacher's output), plus, as a second term, the ordinary
  loss against the real latent (the teacher can be wrong; the data is not). Optional later: matching of intermediate block outputs at each resolution.
- Timesteps drawn like normal training; the twin students get identical draws, noise and data order (`runtime.deterministic`), so a difference is the
  architecture and not luck. The noise floor (TESTING 46) says how far apart two identical runs are.
- Memory on 12 GB: teacher 5 GB + student, activations and optimizer; with checkpointing it fits a student of a few hundred million parameters at
  latent resolution 64 (512 px); at 128 (1024 px) cache the teacher.

## 3D and depth

Not before stage 2 has an answer. Recorded so it is not lost:

- In a close-packed 3D lattice a unit has 12 equal neighbours (6 in its layer, 3 above, 3 below). Treating **depth as a lattice axis** means layer `l`
  receives from layers `l-1` and `l+1`, so a unit can be corrected by what lies after it: the information flows both ways.
- Cost: two-way flow cannot be done in one forward sweep; it needs several sweeps until the activations settle (or a fixed number of them), so the
  compute per pass grows by that factor, and training through the sweeps (backpropagation through the iterations, or an implicit/fixed-point gradient)
  has to be chosen. Related lines to read before building (named from memory, not checked): deep equilibrium models, predictive-coding networks
  with errors passed up and down, neural cellular automata, recurrent U-Nets.
- A first small test would be on a toy task far below SDXL: a few layers on a small dataset, against the same layers with one-way flow and the same
  compute (extra sweeps given to the one-way network as extra depth), so the gain is not just more computation.

## Risks and what would stop the line

- The conversion loss at the pixel limit, and white noise being the worst case (above). If stage 1 shows the teacher cannot read resampled noise, stop A.
- The axial overhead (63 % valid) may cost more than 7/9 of the taps saves; without a custom kernel the speed comparison favours the square twin.
- A hexagonal student of a few hundred million parameters may be limited by its size, not its lattice; the twin comparison is meant to separate these.
- Gains reported in the literature come from small classification tasks with rotation-symmetric architectures; none is for denoising.
