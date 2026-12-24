# Hexagonal grids for the network

Status: trainer built 2026-12-12; stored hex pictures and their converter/preview nodes built 2026-12-14. Built: `research/hex/` (lattice and conversion, grid layers, U-Net, rectified flow, VAE,
stored hex pictures), the graph nodes **Hex Trainer** (`nodes/research/hex_trainer.py`), **Hex VAE Trainer/Builder/Expander/Freeze**, **Hex Image Converter** and
**Hex Image Preview** (`nodes/research/`, Research mode) and `tests/check_hex.py`. Run only on synthetic fields and tiny models on a CPU, plus the VAE trainer timed on the card on
synthetic crops; nothing has been run on real latents, the real VAE or text encoders.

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

**Stored hex pictures** (`research/hex/heximage.py`, `resampling.py`; nodes **Hex Image Converter** and **Hex Image Preview**). A picture is converted **once** into
the brick layout and kept as data: `<dataset>/hex/<density>-<base>-<aspect>-<refine>/index.json`, one `.safetensors` per picture (`(C, 2, rows, columns)` uint8) and a
preview PNG. The working size is a pixel budget, not a fixed side: the shorter side is capped at `base` (1024 px by default) and the longer at `max_aspect * base`
(2 by default), so a square 1024px picture holds about 0.95 M cells at the default density √3/2≈0.87 (1.07 M at density 1) and a 2:1 picture twice that; smaller
pictures are never enlarged. The exact cell count and the conversion loss against the source are recorded per picture, before and after uint8 storage (`psnr`, `psnr_stored`, `relative_rms`), and in the folder's
index. The converter is separable (rows then columns, edge-repeat), unlike the old point-table resampler that built an N x M distance table per target, so a 1024px
picture converts in about 1.5 s on a CPU with three back-projection passes (4.0 s for 2048x1024). Three passes is enough at every density; more only feeds
interpolation noise back into the cells. Preview quality is rough by design: it decodes the stored cells with no network.

Conversion quality on 64x64 synthetic fields, relative RMS against the source, three back-projection passes (a field in [-1, 1] like a real picture):

| density | 1/f field | white noise in [-1, 1] | stored (uint8) PSNR, 1/f |
|---|---|---|---|
| 0.866 | 0.178 | 0.40 | 33.4 dB |
| 1.0 | 0.142 | 0.39 | 35.3 dB |
| 1.3 | 0.123 | 0.34 | 36.5 dB |
| 1.75 | 0.016 | 0.048 | 53.7 dB |

White noise is the worst case: cells sample the band-limited field *between* pixels and some values fall outside the source's range, so the uint8 clamp costs more
there than on pictures. On the 80px synthetic gradients used by the checks the stored loss is 48 dB (44 dB worst picture) against the source. Nothing here was measured
on a folder of real photos yet.

## Optimizations that fit this design

Built: dense brick layout (no padding waste); 7/9 of the multiplications of a 3x3; strided convolution evaluated only at the cells that are kept; 2-tap gather
up-sampling; exact masked norm and attention; conversion once on clean data (the data lives on the lattice in memory); bf16 autocast; EMA weights for sampling and
the saved file. Measured on the card (batch 4, bf16, widths 32 64 128 128, 136x240 patch) a training step is 75 ms on the lattice against 63 ms on the square twin.
`HexConv` is one dense `Conv2d` over the two parity arrays stacked as interleaved channels (12 taps of arithmetic
where the stencil has 7), its weight masked to the stencil's taps — 1.3-2.1x faster forward+backward than the split
centre+cross form at the VAE's shapes (`scripts/bench_hexconv_forms.py`); saved files with the old split parameters
remap on load, and the Expander converts them the same way. `HexDown` stays split: its odd centre taps sit one column
left of the even ones (a 3x4 dense kernel can express that, but measured slower). Tight patches (mask all ones) skip
every mask multiply and use the fused GroupNorm, and up-sampling is sublattice arithmetic (copy or mean of two coarse
cells per sublattice, border ring from the gather table whose tie-breaks are float artefacts); together that took the
step from 201 ms to 75 ms (the pointwise `Conv3d` already beats a matmul here, and batching the paired cross
convolutions into one call measured neutral, so neither is in). A fused Triton `HexConv` was built and verified in
xpu-kernels and measured slower than even the split eager form at these shapes (2.5-5x), so it is not registered there —
see `xpu-kernels/docs/experiments.md` 5e. Possible next: a SYCL kernel over blocked layouts, a learned conversion codec
with extra channels (a trained encoder to the lattice, not built), and caching a teacher's outputs on the lattice.

## Memory

The first run on the card ran out of memory (a 7.9 GiB request at density 1, 24.7 GiB at 1.75; the ratio matches a score matrix of self-attention over about 5,800
tokens at level 1 growing with the square of the density; that is an inference from the numbers, not a measurement). Levers now in the code, all tested for equal
results on a CPU, none measured on the card: attention gathers the keys from the cells inside the picture (no mask, so the fused kernel is not ruled out) and runs the
queries in blocks whose scores stay under 256 MB, recomputed in the backward pass; residual blocks with their attention are checkpointed (`checkpointing`, on by default);
batch default 4. The status line shows the peak memory. Attention at a lattice level costs `(density * cells / 4^level)^2`: for a large latent leave level 1 out
(`attention_levels` 2) before reducing anything else.

## The VAE (owner's design, 2026-12-12)

SDXL's VAE is a square-grid autoencoder: its latents are samples of a square field, so converting them to a lattice (what the Hex Trainer does) is a stopgap that
loses detail (table above) and tests the denoiser only. The complete system, as the owner put it: **picture -> hexagonal picture -> hexagonal VAE encode -> decode ->
loss on the difference of hexagonal pictures.** The conversion happens once, at the pixels, where it is mild (pictures are close to the 1/f fields of the table: 0.126
relative RMS at density 1, 0.017 at 1.75, and the loss never sees even that, since the target is the hexagonal picture itself); everything after it is native.

*The hexagonal picture format* is the two-array brick layout of this page (even rows and odd rows shifted half a spacing, `(B, C, 2, I, J)`), at the pixel scale. It is
the "offset coordinates" family of hexagonal image storage; other published formats (axial, cube, Generalized Balanced Ternary, HECS) were named from memory only and not
compared. The brick layout was chosen because it wastes no cells, maps the row neighbours to a plain convolution and makes a coarser lattice a strided subset.

Built (`research/hex/vae.py`, `vae_trainer.py`, `heximage.py`, node **Hex VAE Trainer**): encoder and decoder of residual blocks with the strided hexagonal down- and gather up-sampling
of the denoiser, masked norms, three halvings (8 x 8 fewer cells), a `latent` of any number of channels, L1 on the lattice plus a small KL, no perceptual or adversarial term (so
expect softer pictures than SDXL's VAE; whether that matters for the comparison is open). The `square` twin is the same network on the ordinary grid, fed the same stored cell crop
decoded to its square picture size. The node trains on crops of **stored hex pictures** (Hex Image Converter), never converting a file per step, mirroring each crop at random in both directions (a mirror is exact on the brick lattice: each parity array maps onto itself, the odd one shifted by a cell, which `mirror` reads from one extra row and column; crop positions are uniform over where a whole patch fits, so picture edges are not oversampled), holds out about one picture in ten
(chosen by a hash of the file name, so the same pictures stay out as the dataset grows), and reports on them in picture terms: PSNR of the network's reconstruction against the stored
picture, while the converter's recorded `psnr_stored` says what the stored picture costs against the original, so the lattice and the network are separate numbers. Reconstructions
show the stored picture left | the network's right; it returns the weights for **Save**. Checked: tiny networks on a CPU with synthetic pictures (the loss falls on both grids,
the held-out count is the latent's size, the files round-trip). Not run on real pictures to a useful result yet; no perceptual or adversarial term.

**What `density` means.** It is a setting of the stored hex pictures (Hex Image Converter), not of the network: the Builder makes the architecture and the folder decides the
sampling. The spacing is `sqrt(2 / (sqrt3 * density))` pixels, so level 0 holds about `density * H * W` cells: it is hexagonal samples per picture pixel (area, not side).
The converter's default is √3/2 ≈ 0.866, the peak-efficiency point: there the band's inscribed circle is exactly the pixels' 0.5 cycles/px, so at the same cell count it covers
1/0.866 ≈ 1.15x the area (the trainer's crop is given in cells; its default patch is 136x240 cells = 65,280, the patch 272px of picture gives at this density and 256px gives at density 1.0). Below 1.73 a hexagonal lattice's band is a circle inside
the pixels' square band, so the conversion cuts the picture's diagonal frequencies; from 1.73 the band holds the whole square band, the kernel becomes separable and the floor
falls to 0.017. On the old table resampler the 64x64 1/f floor was 0.126 at density 1.0; the separable converter used for stored pictures gives 0.142 there and 0.016 at 1.75
(table above), trading about a tenth of the small-field fidelity for being usable on a whole photo. The latent is that divided by 8x8 (three halvings:
`density * H * W / 64` cells), so 1.75 leaves 1.75x more latent samples than 1.0, and costs roughly 1.75x in time and memory. The VAE loss is taken on the stored hexagonal
picture itself, so the converter's floor is a diagnostic of what the lattice costs, not part of the training loss.

**Speed on the card** (Arc B580, 256px crops, batch 4, widths 32 64 128 128, bf16 autocast, synthetic crops rather than decoded pictures; block checkpointing off):

| grid | step | peak memory | of which the conversion |
|---|---|---|---|
| square twin | 53 ms | 1.3 GiB | - |
| hex, density 1.0 | 253 ms | 2.5 GiB | 46 ms |
| hex, density 1.75 | 630 ms | 4.3 GiB | 287 ms |

`compile` (a port) hands the network to `torch.compile`: the hex step at density 1 falls to **156 ms** (peak 1.36 GiB), but the first step waits for the compiler
(about 2 minutes cold here) and a different batch size compiles again. With checkpointing turned on as well it is 188 ms and 0.95 GiB: the recomputation is cheap
inside a fused graph, so compiling makes the memory lever nearly free (without compile, checkpointing costs 43 ms; with it, 32 ms). If the backend cannot run the
graph the step falls back to eager and the status line says so. Saved weights are unaffected (the compiled wrapper is not the exported module).

**Real pictures against synthetic crops (the old square-crop path, kept for its numbers).** The first real run (181 pictures, batch 4, hex density 1.0, no compile)
reported 1.13 it/s, about 885 ms a step, where the synthetic timing above is 253 ms. The difference was decoding on the training thread: the picture cache held 48 pictures of
181, so most draws decoded and resized a file (a JPEG of 1800x1200 cost 74 ms a batch against 22 ms cached on a 2-core CPU here; a large photo costs far more). That path is
gone in the stored-picture trainer: decoding and conversion happen once in **Hex Image Converter** (about 1.5 s per 1024px picture on a CPU), and a step reads stored cells, so a
photo's decode no longer lands in the step. The cache was sized in bytes (1.5 GB by default) and the crops were drawn on a worker thread a few batches ahead (`CropsAhead`),
which the stored-picture path keeps for its cell crops. Measured on 160 synthetic 3000x2000 JPEGs: the synchronous draw cost a median 570 ms a batch of 8, the warm cache 4 ms;
a full compiled batch-8 step is 299 ms (3.35 it/s) once the cache fills, about 503 ms (1.99 it/s) while it fills. A real 5000-step run at batch 8 with `compile` finished at
about 3.1 it/s.

The model is small (1.5M parameters), so a step is mostly launch overhead rather than arithmetic: the 4.8x of the hex run over the twin is far more than the 7/9 of
the multiplications or 1.75x of the cells would explain, and that overhead is what `compile` recovers. `checkpointing` was the node's default and costs ~15 % more
step time at these sizes, so it is now off by default (the denoiser node keeps its own default separately, since there attention dominates memory); it is the lever
to turn on when the card runs short.

*Not built:* a hexagonal **latent cache** and a denoiser trainer that reads it (stored hex pictures exist, but the Hex Trainer still reads SDXL's square latents); a distilled
VAE that targets SDXL's latent; a perceptual loss. The first measurement to make with the VAE node: held-out PSNR of the hexagonal VAE against its square twin at the same latent
size (samples x channels; at density 1 and 3 halvings the hexagonal latent has about as many samples as the square one), same pictures, same steps.

## Where a hexagonal advantage could be, and how to tell (2026-12-15)

The twin runs (20 000 steps each) came out close. What is known, and what is only reasoning:

**Read.** HexaConv's own table (error %, CIFAR-10, about 337 k parameters, std over 10 runs): Z² 11.50, Z² axial 11.25 ±0.24, p4 10.08, p6 axial 9.98, p4m 8.96 ±0.46, p6m axial
8.64 ±0.34. The lattice alone moves the result by 0.1-0.3 points, inside the error bars; nearly all of the gain is the rotation group, and square p4m already takes most of it. The paper says it does not
isolate the lattice. Sampling theory: a circularly band-limited 2-D signal needs 13.4 % fewer samples on a hexagonal lattice than on a square one (Wikipedia, Hexagonal sampling); the same
page cites Petersen and Middleton for the optimal lattice not being hexagonal in general. So for upright photographs and a plain convolutional network a near-tie is what the literature predicts, not a failure
of the implementation. Where the gap could open is below. The ceiling of the sampling argument in 2-D is 13.4 %, and it only holds for isotropic content: the source pictures are square-sampled, so the
square band includes corners (up to radius 0.71 cycles/px) that a lattice of density 0.866 cannot hold; the conversion floor above (0.178 relative RMS at 0.866 against 0.142 at 1.0) is that loss.

**Not used yet, each with the test that would show it** (none of this is measured):

1. *Fewer cells.* Hexagonal at density 0.866 against square at 1.0, same widths: 13.4 % fewer cells and latent samples. It costs little only if the pictures carry little energy beyond radius 0.5;
   `scripts/image_spectrum.py <folder>` measures that share (and the axis/diagonal ratio) on your own pictures at the training size, on a CPU, in seconds. White noise gives 21 %, an isotropic 1/f field 2.4 %.
2. *Parameters.* Seven taps are 22 % fewer convolution weights than nine. The dense GPU form spends 12 taps of arithmetic, so compute is not saved, parameters are. Compare at equal parameter count, and sweep the
   width (three or four sizes for each grid): at one width both grids can sit on the same plateau of an L1 loss, and a lattice effect, if there is one, shows at the small-capacity end.
3. *Orientation.* Six-fold against four-fold symmetry: a square grid represents 45 degree structure worse than axis-aligned structure. Judged on the reconstruction of held-out pictures **rotated** by 0-90 degrees
   (the same high-quality resampling for both), a hexagonal advantage would be a flatter curve of PSNR against angle, not necessarily a higher mean — measured below, no flatter curve. Rotation *sharing* is a
   different lever: frame averaging (one shared trunk applied to all six 60-degree rotations of each crop, reconstructions counter-rotated and averaged). The first bench's **+0.41 dB** (frame 23.25 against plain batch 24 at 22.84) was a fair comparison at equal *training* compute (24 trunk samples a step on both sides),
   but it compared different deliverables: the frame arm's output is the average of six encode/decode passes (six latent codes per picture), the plain arm's is one pass and one latent, and a denoiser needs one latent.
   The fixed harness (`scripts/bench_frame_averaging.py`) reports single-pass and six-rotation PSNR for every arm plus an `aug24` arm (the same rotated patches, each scored against its own target). Run on the
   card 2026-12-15 (2,000 steps/arm, equal trunk samples for the 24-wide arms): one-latent PSNR plain24 22.84, aug24 21.95, plain (batch 4) 21.54, frame 19.07 dB; six-rotation average plain24 23.38, frame
   23.16, aug24 22.37, plain 21.92 dB. So pixel averaging is worse on both readings — its one-latent quality peaks near step 750 then declines while the average climbs (the branches learn to cancel each other's
   errors, which only the average sees), and a plain batch-24 net with the same test-time ensemble beats its ensemble too; plain rotation augmentation also trails plain at equal trunk samples. Frame averaging is
   therefore off by default in the trainer; the surviving rotation lever is none, consistent with the p6 result below. The generation-realizable six-from-one-code readings (``decsix``: rotate the code, six
   decodes averaged; ``latsix``: six encodes averaged into one code) also put frame last in both (17.60/17.90 dB against plain24's 18.67/18.81), though both are depressed for every arm by a half-latent-row
   centre offset in code-space rotation at these crop sides (exact when the crop sides are multiples of 16: `--rows 128`; checked in `tests/check_hex.py`, latent rotation; not yet re-measured) — so picture-space ``six`` needs the picture at encode time, which generation does not have. Long runs at 20,000 steps (9,853–9,891 s each, models in
   `output/saved/`): frame `six` 28.60 dB (past 27 at step 7,000; `single` flat 19.08), plain24 `single` 26.20 / `six` 26.94 with the single curve flattening (+0.04–0.06 dB per 1,000 steps at the end) — the
   ~26 plateau holds in bench conditions too, and plain24's six stays under 27. Fine-tuning the frame weights with plain training recovers single fast (19.08 → 24.16 in 250 steps → 24.96 at 2,000), but at
   equal total time that still trails plain24's 26.20 by 1.24 dB: the features transfer, the pretraining compute is better spent plain for a one-latent deliverable. A true p6 group convolution mixes orientations at every layer, which frame averaging does not;
   whether that adds more is untested, and the build is correspondingly bigger.
4. *Group convolutions (p6, p6m).* The literature's real gain, with six (twelve) rotated copies of each filter. Upright photographs have no rotation symmetry to share weights over, so expect it to help aerial,
   microscopy or texture sets, not portraits. Built and measured 2026-12-15 (`archive/research/gconv.py`, layer-equivariance verified): at ~equal parameters and 1,200 steps the p6 net reached 17.06 dB held-out
   against the plain trunk's 20.70 dB, at ~12x the step time and activation memory growing past 10 GB within 1,200 steps at small widths — an init-variance fix changed nothing material (15.59 vs 15.87 dB at
   step 750), so it is not adopted; frame averaging (item 3) measured likewise worse at equal compute on both the one-latent and the ensemble reading, and is off by default in the trainer.
5. *A three-to-one hierarchy.* A lattice of spacing sqrt(3) a, rotated 30 degrees, is a coarser hexagonal lattice with area ratio 3 instead of 4: latent sizes 3^k rather than 4^k and an alternating
   orientation per level. The brick layout cannot express it as a strided subset. Speculation; no literature read.
6. *Dimension.* The gain grows with the number of dimensions. In 3-D (the depth idea above, or video) the body-centred cubic lattice is the optimal sampling lattice, about 29 % fewer samples than a cubic one
   (recalled, not checked; the search surfaced only the title "Optimal regular volume sampling"). The 12-neighbour close-packed lattice named earlier is the face-centred one, which has equal neighbours but is the
   *dual* of that sampling lattice, so for sampling it is the body-centred one that matters. The strongest argument for non-square lattices in this project may be the 3-D one, not the picture.

**Measured on this dataset (2026-12-15).** `scripts/image_spectrum.py` on all 201 pictures at the 1024px working size: corner
share **0.16 %** of power beyond radius 0.5 (white noise 21.4 %, isotropic 1/f 2.4 %) and axis/diagonal **1.41** — the pictures
are close to isotropic at the training size, so density 0.866's circle loses almost nothing here (the stored conversion alone
measures 42.8 dB on held-out pictures), and there is only a mild oblique effect for the square axes to exploit. Orientation, with
the two fresh 20 000-step models on 8 held-out pictures rotated 0-90 degrees (`scripts/rotation_psnr.py`): both curves are flat
within about 0.4 dB and the gap is constant (hex 25.8-26.2 dB, square 26.6-27.0, gap -0.7 to -0.85 dB) — no flatter hex curve, at
these capacities and with bicubic rotation smoothing the high frequencies itself. So of the candidates above, the parameter and
latent-size accounting (items 1-2) remains the live one: our twin runs gave the square net 3.7M parameters and 1190 latent samples
against the hex net's 2.9M and 1020, so an equal-budget width sweep is the test that could still separate the lattices.

What the rotation numbers do and do not say. `scripts/rotation_psnr.py` scores both nets against the same target (the stored hex picture converted to squares with the same `hex_to_square` call
for both), so the constant -0.7 to -0.85 dB is network quality in a shared domain, not the conversion floor of the hex pipeline; the level (26 dB) is lower than the training
PSNR (about 36 dB) because the pictures are shrunk to 512 px first, which puts more detail per pixel than the trainer sees. A gap of that size is within what the budget difference alone could
cost (14 % fewer latent samples, 22 % fewer parameters); that is a guess from how reconstruction quality usually falls with latent size, not a measurement. The cleaner experiment for the latent side is a
sweep over the **latent channel count**, which is one setting: square at 3, 4, 6 channels and hex at 3, 4, 6, then PSNR against latent *values* (cells x channels) for both grids. Equal quality
at fewer values, i.e. the hex curve shifted left by about 14 %, is the lattice's advantage in the form it can actually be spent; a curve on top of the square one means the 0.866 lattice is not a free
saving. The parameter side needs the width sweep as before. Hex at density 1.0 has about the square net's latent sample count (1178 against 1190), which makes it the equal-latent twin.

**Latent sweep, measured (`scripts/latent_sweep.py`, 5,000 steps per config).** Hex: 3060 values 22.76 dB, 4080: 23.44, 6120: 23.55.
Square: 3570: 23.39, 4760: 23.66, 7140: 23.65. At matched latent values square is ahead by 0.1-0.3 dB (single seed, within noise) —
the curves lie on top of each other with no ~14 % left shift of the hex curve, so at these budgets density 0.866 is just a
smaller latent, not a free gain. Both saturate beyond ~4500 values (hex +0.11 dB from 4 to 6 channels, square +0.00), so latent
size is not the bottleneck here; widths and training length are. The width side (equal parameters, swept widths) remains untested.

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

### Distillation data (built 2026-12-20; the student is not)

What the student learns is the teacher's own sampling map, one step at a time, in the hex views of its states. Nothing the student does feeds back into the data.

1. **Teacher Trajectories.** Stock SDXL, with guidance, sampled with Euler (the one sampler whose next state is a function of the current one; DPM++ 2M carries history and is refused). Prompts are captions, seeds are `seed + k`, so the diversity is in what is drawn. Every state of every path is kept as the sampler's latent, float16: 21 states of 4x64x64 at 512 px and 20 steps are 0.7 MB a trajectory. Shards of 32 trajectories are written whole; a stop or a power cut loses the shard in progress, and the same node with the same settings carries on.
2. **Hex Views.** Each state is decoded by SDXL's own VAE, and the picture is read through the Hex VAE six times (the six 60-degree turns, as the frame-averaged training did). The picture is mirrored outward until each turn of the window has true content (no grey wedges), converted to the lattice once, cut into six windows by exact lattice turns and encoded as one batch. The six latent means are kept unturned and unaveraged, so how a student takes them (one view, the six counter-turned and averaged, or each view with its own target) is decided in the trainer. A turn of a latent about its centre cell is the latent of the turned picture's lattice points because the window's sides are multiples of 16 cells, so a student can turn its own state natively. The split is deliberate: the Hex VAE is still training, the teacher pass is the long one, and this pass reads files.
3. **Sizes** (512 px, density sqrt(3)/2, 20 steps; measured from the shapes, not from a run): the window is 272x448 cells per parity, a latent view 4x2x34x56 values, 30 kB in bfloat16; six views of 21 states are 3.8 MB a trajectory, about 19 GB for 5,000. (Earlier in the session this was said to be about 9 GB: that used half the cell count.) Time is not measured: the teacher pass is 20 steps of two UNet calls per trajectory; the hex pass is 21 decodes, 21 conversions of the 368x640-cell big field and 126 encoder passes over 243k cells each, which is several times the cells of a training patch. Starting the pass also builds the VAE's up-sampling tables for that window, about a minute on a CPU at 512 px (the cost of the existing grid code, paid once per run).

Open choices, all in the nodes and none decided by a measurement: `network` or `state` scaling of the decoded state (the raw state of a noisy step has a standard deviation up to 14.6 and the picture decoder was never made for that; with `network` scaling a step's decode is the picture of unit-sized noise at every sigma, which also means the hex view of the first state is that of a decoded unit noise), the mirrored margin (the alternative, zero-filled wedges, puts content the Hex VAE never saw at the window's corners), and where the student takes its sigma from. The picture on Hex Views (decoded states above, their six-view reconstruction below) is the first thing to look at with a trained VAE: it shows how much of a noisy state survives the round trip, and the data is only as good as that.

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
