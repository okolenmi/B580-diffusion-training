# Hexagonal grids for the network

Status: trainer built, 2026-12-12. Idea by the owner. Built: `research/hex/` (lattice and conversion, grid layers, U-Net, rectified flow, trainer), the graph
node **Hex Trainer** (`nodes/research/hex_trainer.py`, Research mode) and `tests/check_hex.py`. Run only on synthetic fields and tiny models on a CPU; nothing
has been run on real latents, the real VAE or text encoders, or the card.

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
- Not found in a quick look: a diffusion model or U-Net on a hexagonal lattice.
- The 3D lattice with 12 equal neighbours is the face-centred cubic (close-packed) one, cells rhombic dodecahedra. The body-centred one (truncated
  octahedra) has 8 near and 6 farther neighbours, so it does not have the property. (Geometry, not literature.)

## What is built, and how the conversion's downsides are closed

**Layout.** Two dense arrays, even rows `E` and odd rows `Õ` (shifted half a spacing), stacked as `(B, C, 2, I, J)`. No cell is wasted (an axial strip
holding a square picture is only 63 % inside). A coarser lattice (spacing 2a) is a subset of the finer one, so down-sampling is a strided pick.

**Layers** (`research/hex/grid.py`). `HexConv` is a 1x3 convolution inside each row parity plus a 2x2 cross term between parities (shared weights): 7 taps
instead of 9. `HexDown` evaluates only at the cells that survive (4 small strided convolutions). `HexUp` is a gather table (copy coincident points, mean of the two
ends for edge midpoints; exact for linear fields). `MaskedGroupNorm` takes statistics over the cells inside the picture only, attention masks margin cells as keys,
and the loss is masked, so the margin cannot leak into anything. Every layer is checked against a brute-force position-based reference.
`SquareGrid` implements the same interface, so the **twin** is the same U-Net on the other grid.

**Conversion.** Square latents to the lattice use a radial jinc-Lanczos kernel (a 1-D sinc is wrong in 2-D) and iterative back-projection (`refine`); at density
1.75 and above the lattice holds the pixels' whole square band (separable kernel). Conversion happens **once per clean latent** (at load) and once at the end of
sampling. **Noise is drawn on the lattice itself and never resampled**; this removes the biggest downside (white noise does not survive interpolation: 0.64 error
with the first bilinear lattice). The student is a rectified-flow velocity model, so it never needs the teacher's noise either.

Measured round trip square -> hex -> square (relative RMS, 64 x 64 synthetic fields; real VAE latents not measured):

| density (samples per pixel) | 1/f field | white noise | constants |
|---|---|---|---|
| 1.0 | 0.126 | 0.37 | exact (1e-6) |
| 1.3 | 0.119 | 0.35 | exact |
| 1.75 | 0.017 | 0.053 | exact |

So at density 1 the conversion floor is real for fine detail; at 1.75 it is small, at 1.75x the samples (about 1.36x the compute of the square twin after the 7/9 taps).
The node reports the floor on your own latents before it trains, and warns above 5 %.

## Optimizations that fit this design

Built: dense brick layout (no padding waste); 7/9 of the multiplications of a 3x3; strided convolution evaluated only at the cells that are kept; 2-tap gather
up-sampling; exact masked norm and attention; conversion once on clean data (the data lives on the lattice in memory); bf16 autocast; EMA weights for sampling and
the saved file. Possible next: a fused custom kernel for `HexConv` (it is now two framework convolutions plus an add), a learned conversion codec with extra channels
(a trained encoder to the lattice, not built), and caching a teacher's outputs on the lattice.

## Memory

The first run on the card ran out of memory (a 7.9 GiB request at density 1, 24.7 GiB at 1.75; the ratio matches a score matrix of self-attention over about 5,800
tokens at level 1 growing with the square of the density; that is an inference from the numbers, not a measurement). Levers now in the code, all tested for equal
results on a CPU, none measured on the card: attention gathers the keys from the cells inside the picture (no mask, so the fused kernel is not ruled out) and runs the
queries in blocks whose scores stay under 256 MB, recomputed in the backward pass; residual blocks with their attention are checkpointed (`checkpointing`, on by default);
batch default 4. The status line shows the peak memory. Attention at a lattice level costs `(density * cells / 4^level)^2`: for a large latent leave level 1 out
(`attention_levels` 2) before reducing anything else.

## The VAE is the real boundary (owner's point, 2026-12-12)

SDXL's VAE is a square-grid autoencoder: its latents are samples of a square field, so converting them to a lattice (what the trainer does now) is a stopgap that
loses detail (table above) and tests the denoiser only. A complete hexagonal system has a **hexagonal VAE**: the encoder maps pixels to a lattice of latent cells and
the decoder back, with the resampling learned instead of interpolated. The pixels stay square, so the switch happens inside the VAE: square convolutions down to a
coarse level, one learned strided layer evaluated at the lattice's positions (a square kernel read at the hexagonal cell centres; no interpolation), hexagonal layers
at the latent end; the decoder mirrors it. The student denoiser then lives in a latent space made for it, and the conversion floor is the VAE's reconstruction error,
which training minimises. Two ways, to be decided before building:

- **Distil the SDXL VAE.** Targets for free: the lattice latent regressed on `H(SDXL latent)` (so the denoiser's data keeps its distribution) and the pixels on the
  SDXL decoder's output or the originals; no adversarial or perceptual network needed, because the frozen SDXL encoder/decoder provide the feature targets.
  Smaller VAE (a third of SDXL's 84 M parameters is plausible, an estimate) on 256-512 px crops fits 12 GB.
- **Train from scratch** on the dataset (pixel loss, a perceptual term, a small KL). More freedom for extra latent channels (the lossless-lattice idea), but sharp
  decoders usually need a perceptual or adversarial loss and many hours; unknown here how far a few hours on this card get.

Either way the first measurement is the same: reconstruction PSNR/LPIPS of the SDXL VAE against the hexagonal VAE at equal latent size (samples x channels), same pictures.
Not built; the Hex Trainer above is the denoiser half only.

## What the trainer is and is not

Plain rectified-flow training on cached latents (logit-normal time, optional shift, caption dropout for guidance, AdamW with warmup, EMA), text from the SDXL
encoders through the Conditioner. **It is not distillation**: the stage-1 teacher measurement and a teacher loss are not built. A small student trained from scratch on
a small dataset will show the lattice's effect on loss and pictures; it will not be a usable SDXL replacement.

## The central problem: noise

A diffusion model removes white noise. White noise does not survive resampling (0.64 error above), and the student must work with noise that was put
into the square latent. Two clean ways, to be decided by measurement:

- **A. Native hexagonal diffusion.** Noise is drawn on the lattice; the student denoises in the hexagonal domain only; the teacher is asked about the
  resampled noisy input `R(x_t)`, whose noise is smoother than the teacher was trained on. Distil the **clean-image prediction** (smooth, survives
  conversion) rather than the noise prediction.
- **B. Wrapped student.** Noise stays square; the student is `R(S(H(x_t)))`. The output (noise-like) has to pass through `R`, which cannot reproduce
  white noise, so the sampler's step is wrong at the high-frequency end by construction. Expected to be worse at high noise.

Choice A is what is built. Whether the teacher can read resampled noise (needed only for distillation) is stage 1 below.

## Plan, in stages (each stage is a decision point)

1. **Conversion floor on real data** (no training). On real cached latents: error of `R(H(x0))`; and the teacher's behaviour on resampled noise: the
   teacher's clean-image prediction from `R(H(x0) + sigma * hex noise)` against its prediction from the genuine square noisy latent and against the true
   `x0`, over timesteps. If the teacher cannot read resampled-noise inputs, A is dead before any student exists; if the error at low `t` is above what a
   student could make up, the lattice is too lossy. Needs: the SDXL UNet frozen, the latent cache, the lattice. Cheap.
2. **Twin students, same budget** (built without the teacher loss: the Hex Trainer node with `grid` hex or square; the comparison that answers the question). A small U-Net (hundreds of millions of parameters at most, well below SDXL's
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
- The brick layout wastes nothing, but `HexConv` is two framework convolutions plus an add and is untimed; the speed comparison against the square twin may favour the twin until a fused kernel exists.
- A hexagonal student of a few hundred million parameters may be limited by its size, not its lattice; the twin comparison is meant to separate these.
- Gains reported in the literature come from small classification tasks with rotation-symmetric architectures; none is for denoising.
