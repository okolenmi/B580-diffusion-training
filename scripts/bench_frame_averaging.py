"""Plain hex VAE vs frame-averaged (6 rotations, shared trunk) at equal params/steps.

Measured 2026-12-15 with the fixed protocol below (2,000 steps per arm, same init/schedule/EMA):
single-pass (one latent) -- plain24 22.84, aug24 21.95, plain 21.54, frame 19.07 dB;
six-rotation average -- plain24 23.38, frame 23.16, aug24 22.37, plain 21.92 dB.
Pixel-space frame averaging is worse on both readings: its one-latent quality peaks near step 750
and then declines while the average climbs (branches learn to cancel each other's errors, which
only the average sees), and a plain batch-24 net given the same test-time ensemble beats its
ensemble too. Rotation augmentation alone (aug24) also trails plain at equal trunk samples.
The first version of this bench compared frame's six-latent average (23.25) with plain24's single
pass (22.84): equal training compute, but different deliverables (six latents against one).
See docs/research/hex-grid.md, "Where a hexagonal advantage could be", orientation item.

Six-from-one-code readings, added 2026-12-16 after the objection that frame's ``six`` (23.16) beats
plain24's ``single`` (22.84) at equal training speed (1,268s vs 1,269s to 2,000 steps -- the speed
claim is right): ``decsix`` (one code, code rotated in latent space, six decodes averaged) and
``latsix`` (six encodes averaged in latent space into one code, one decode) put frame last in both
(decsix: plain24 18.67, aug24 18.14, plain 17.94, frame 17.60; latsix: plain24 18.81, aug24 18.19,
plain 18.00, frame 17.90 dB). Both are depressed ~4 dB for every arm by a known geometric distortion:
at level 3 the picture centre falls between latent rows 8 and 9, so a code-space rotation about the
latent centre cell rotates about a point half a latent row off the picture centre and every branch
returns systematically translated (even aug24, trained on rotated pictures, loses ~3.7 dB). Treat
decsix/latsix as distorted lower bounds; the verdict rests on the exact readings -- frame last on
``single`` and behind plain24 on the exact picture-space ``six`` -- whose ordering the distorted
readings agree with.

Long runs (2026-12-16, ``--steps 20000``, 9,891s frame vs 9,853s plain24 -- equal by time, steps,
trunk samples and schedule; both EMA models saved in ``output/saved/``): frame ``six`` 28.60 dB
(crossed 27 at step 7,000; ``single`` flat at 19.08 throughout), plain24 ``single`` 26.20 / ``six``
26.94 (single flattening at +0.04..0.06 dB per 1,000 steps -- the ~26 plateau holds in bench
conditions too, and plain24's six also stays under 27). Fine-tuning the frame EMA weights with the
plain arm (batch 4, 2,000 steps, ~200s, ``--init``): single jumps 19.08 -> 24.16 in 250 steps ->
24.96 at 2,000, so the features transfer and specialization is fast; but at equal total time
(frame 20k + fine-tune vs plain24 20k) the fine-tuned single trails plain24 by 1.24 dB. By the
``six`` reading frame wins the long run (28.60 vs 26.94); by the one-latent reading plain24 wins
(26.20 vs 19.08, or 24.96 fine-tuned).


The frame arm's reconstruction is the average of six *independent* encode/decode passes, i.e. six latent codes per picture: evaluated that way it is not a VAE with one latent.
So every arm reports ``single`` (one pass, one latent: what a denoiser would be trained on), ``six`` (six rotated passes averaged, the same test-time
ensemble the frame arm gets), and the two six-from-one-code readings ``decsix``/``latsix`` (see the caveat above). Arms: ``plain`` batch 4, ``plain24`` batch 24, ``aug24`` (the frame arm's 24 rotated patches, but each scored against its own rotated
target: rotation augmentation without the averaged output), ``frame``. Reading: single(frame) above single(plain24) and single(aug24) means rotation sharing helps one latent; six(plain24) near six(frame)
means the gain was the ensemble; aug24 above plain24 means plain augmentation already gets it.

Usage: ``python scripts/bench_frame_averaging.py [--steps N] [--rows N] [--lr X] [--mix A:B] [--block N] [--grow W W W W [--freeze F]] [plain plain24 aug24 frame cycle equiv]`` (needs the card and ``datasets/my_set``).
A long run (``--steps 20000``) prints the held-out curve every 1,000 steps for all readings.

``cycle`` alternates plain24 and frame steps in blocks of 50 (same trunk samples a step, so equal time to either): does the frame phase's
averaging gain survive when the plain phase keeps each single pass honest? Read ``single`` against plain24 and ``six`` against frame.

``equiv`` is plain24 plus an equivariance term (EQ-VAE's idea on the hexagonal lattice, where 60-degree rotations of a code are exact): each step it also decodes the code
rotated by 60g degrees (g cycles 1..5) and scores it against the picture rotated the same way. Read ``decsix`` (the one-code six-picture reading) and ``single`` against plain24;
time a step is about a decode longer.

Same data order, init, schedule (AdamW 1e-4, warmup 100, cosine to 0.2), EMA and held-out eval for both
arms. Frame arm: each crop is pulled from a 2x bigger source crop in all six 60-degree rotations, the
shared trunk reconstructs each, reconstructions are counter-rotated and averaged (masked by coverage).
"""

import argparse
import copy
from dataclasses import dataclass
import math
import sqlite3
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, ".")
from data.library import ImageSet
from engine.savable import read
from research.hex.expand import VAEExpander
from research.hex.heximage import HexCrops, HexStore
from research.hex.lattice import HexCells
from research.hex.grid import HexGrid
from research.hex.pictures import split_held_out
from research.hex.spec import VAESpec
from research.hex.vae import HexVAEModel, masked_mean

DEV = "xpu"
ROWS, COLS = 136, 240
BROWS, BCOLS = 272, 480
STEPS = 2000  # default; ``--steps N`` stretches the run (the cosine schedule follows it)
BATCH = 4
EQ_WEIGHT = 1.0  # ``equiv`` arm: weight of the rotated-code reconstruction term against the plain one
CYCLE_BLOCK = 50  # steps per phase of the ``cycle`` arm; short against the ~750 steps after which a frame-trained single pass starts to decline


def axial(p, i, j):
    r = 2 * i if p == 0 else 2 * i - 1
    return j - (r + (r & 1)) // 2, r


def from_axial(q, r):
    p = r & 1
    i = r // 2 if p == 0 else (r + 1) // 2
    return p, i, r, q + (r + (r & 1)) // 2


def rot_axial(q, r, g):
    x, z = q, r
    y = -x - z
    for _ in range(g % 6):
        x, y, z = -z, -x, -y
    return x, z


def pull_map(patch_shape, big_shape, g):
    """Flat source indices into (2,BR,BC) (last = appended zero cell) rotating dest patch by +60g degrees."""
    Rp, Jp = patch_shape
    Rb, Jb = big_shape
    qc, rc = axial(0, Rb // 2, Jb // 2)
    qp, rp = axial(0, Rp // 2, Jp // 2)
    out = []
    for p in range(2):
        for i in range(Rp):
            for j in range(Jp):
                q, r = axial(p, i, j)
                sq, sr = rot_axial(q - qp, r - rp, (-g) % 6)
                sp, si, _, sj = from_axial(sq + qc, sr + rc)
                out.append((sp * Rb + si) * Jb + sj if 0 <= si < Rb and 0 <= sj < Jb else 2 * Rb * Jb)
    return torch.tensor(out, device=DEV)


def gather_frames(big, maps):
    """big (B,C,2,BR,BC) -> rotated centre patches (6*B,C,2,ROWS,COLS)."""
    B, C, P, Rb, Jb = big.shape
    flat = torch.cat((big.reshape(B, C, -1), big.new_zeros(B, C, 1)), dim=2)
    parts = [flat.index_select(2, m).reshape(B, C, P, ROWS, COLS) for m in maps]
    return torch.cat(parts, dim=0)


def padded(field):
    """Replicate-pad a (C,2,R,J) field up to the big crop size when the picture is smaller."""
    _, _, fr, fj = field.shape
    if fr < BROWS or fj < BCOLS:
        field = F.pad(field, (0, max(0, BCOLS - fj), 0, max(0, BROWS - fr)), mode="replicate")
    return field


def back_rotated(rec, inv_map):
    """Counter-rotate a (B,C,2,ROWS,COLS) reconstruction with ``inv_map`` (cells without a source stay zero)."""
    B, C = rec.shape[:2]
    flat = torch.cat((rec.reshape(B, C, -1), rec.new_zeros(B, C, 1)), dim=2)
    return flat.index_select(2, inv_map).reshape(B, C, 2, ROWS, COLS)


def centre_patch(big):
    return big[..., (BROWS - ROWS) // 2:(BROWS - ROWS) // 2 + ROWS, (BCOLS - COLS) // 2:(BCOLS - COLS) // 2 + COLS]


def centre_big(field):
    field = padded(field.float() / 127.5 - 1.0 if field.dtype == torch.uint8 else field)
    _, _, fr, fj = field.shape
    top, left = (fr - BROWS) // 2, (fj - BCOLS) // 2
    return field[:, :, top:top + BROWS, left:left + BCOLS]


def kl_term(mean, logvar):
    return masked_mean(0.5 * (mean.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()), None)


def error_correlation(errors: list, region) -> float:
    """Mean pairwise correlation of six branches' errors over ``region``: 0 for independent errors, 1 for identical ones, -0.2 at the most negative six can reach.
    From mse(mean) = var * (1 + 5 rho) / 6 for equal variances."""
    mean = sum(errors) / 6
    var = sum(float(e[region].float().pow(2).mean()) for e in errors) / 6
    return (36 * float(mean[region].float().pow(2).mean()) / var - 6) / 30


def configure(rows: int) -> None:
    """Set the crop height (default 136). Code-space rotation (``decsix``/``latsix``) is exact when rows and columns are multiples of 16, e.g. ``--rows 128``;
    otherwise the picture centre is off the latent lattice (``tests/check_hex.py``, latent rotation)."""
    global ROWS, BROWS
    ROWS, BROWS = rows, 2 * rows


@dataclass
class Recipe:
    """How one arm is trained; ``mix`` is the (plain24, frame) share of blocks in a ``cycle`` round."""

    steps: int = STEPS
    init: str | None = None
    latent: int = 4
    save: str | None = None
    lr: float = 1e-4
    mix: tuple[int, int] = (1, 1)
    block: int = CYCLE_BLOCK
    grow: tuple[int, ...] | None = None
    freeze: float = 1.0


def phase(arm: str, step: int, mix: tuple[int, int] = (1, 1), block: int = CYCLE_BLOCK) -> str:
    """The arm that trains this step: ``cycle`` goes through ``mix`` blocks of plain24 then of frame, ``block`` steps each (24 trunk samples either way); block 1 alternates every step."""
    if arm != "cycle":
        return arm
    return "plain24" if (step // block) % sum(mix) < mix[0] else "frame"


class FrameBench:
    """The data, the rotation maps and the held-out evaluation shared by every arm; ``run(arm)`` trains one arm from the same seed."""

    def __init__(self):
        c = sqlite3.connect("datasets/my_set/library.sqlite")
        rows = c.execute("select id,path,width,height from images").fetchall()
        images = ImageSet(tuple(r[0] for r in rows), {r[0]: r[1] for r in rows}, {r[0]: (r[2], r[3]) for r in rows}, dataset="my_set")
        hexes = HexStore("datasets/my_set/hex/d0.866025-b1024-a2-r3-v1").view(images, skip_missing=True)
        train_paths, held_paths = split_held_out([images.paths[i] for i in hexes.ids])
        by_path = {images.paths[i]: i for i in hexes.ids}
        self.train_ids = [by_path[p] for p in train_paths]
        self.held_ids = [by_path[p] for p in held_paths][:8]
        self.crops = HexCrops(hexes, columns=COLS, rows=ROWS, seed=0, ids=self.train_ids, levels=3)
        self.maps = [pull_map((ROWS, COLS), (BROWS, BCOLS), g) for g in range(6)]
        self.inv_maps = [pull_map((ROWS, COLS), (ROWS, COLS), (-g) % 6) for g in range(6)]
        self.coverage = sum((m < 2 * ROWS * COLS).float().reshape(2, ROWS, COLS) for m in self.inv_maps).to(DEV)
        self.grid = HexGrid(HexCells(ROWS, COLS, density=0.8660254, levels=3))
        self.big_held = torch.stack([centre_big(self.crops._field(i).to(DEV)) for i in self.held_ids])
        self.fixed = centre_patch(self.big_held)

    def big_crop(self, image_id, rng):
        field = padded(self.crops._field(image_id).to(DEV).float() / 127.5 - 1.0)  # decoded on the card: CPU-side conversion starves it at batch 24
        _, _, fr, fj = field.shape
        top = int(rng.integers(0, fr - BROWS + 1)) if fr > BROWS else 0
        left = int(rng.integers(0, fj - BCOLS + 1)) if fj > BCOLS else 0
        return field[:, :, top:top + BROWS, left:left + BCOLS]

    def batch(self, rng, size):
        return torch.stack([self.big_crop(self.train_ids[int(rng.integers(0, len(self.train_ids)))], rng) for _ in range(size)])

    def averaged(self, recon_frames):
        return sum(back_rotated(recon_frames[g], self.inv_maps[g]) for g in range(6)) / self.coverage[None, None]

    def _pull_lat(self, x, index):
        """Gather a latent field (B,C,2,Lr,Lc) by flat pull indices (last = appended zero cell)."""
        B, C, P, R, J = x.shape
        flat = torch.cat((x.reshape(B, C, -1), x.new_zeros(B, C, 1)), dim=2)
        return flat.index_select(2, index).reshape(B, C, P, R, J)

    def _lat_maps(self, shape) -> None:
        if getattr(self, "lat_fwd", None) is None:
            lr, lc = shape
            self.lat_fwd = [pull_map((lr, lc), (lr, lc), g) for g in range(6)]
            self.lat_inv = [pull_map((lr, lc), (lr, lc), (-g) % 6) for g in range(6)]
            self.lat_coverage = sum((m < 2 * lr * lc).float().reshape(2, lr, lc) for m in self.lat_inv).to(DEV)

    def evaluate(self, trunk) -> tuple[float, float, float, float]:
        """Four held-out readings, all from one picture: ``single`` (one code, one decode); ``six`` (bench
        reading: six rotated encodes, six decodes, pictures averaged -- needs the picture at run time);
        ``decsix`` (one code, code rotated six ways in latent space, six decodes averaged -- the only
        six-picture reading a generated code can use); ``latsix`` (six rotated encodes averaged in latent
        space into one code, one decode -- one code stored, six encodes paid once at cache time)."""
        trunk.eval()
        with torch.no_grad():
            floor = self.grid.to_square(self.fixed)
            mean, _ = trunk.encode(self.fixed)
            self._lat_maps(mean.shape[-2:])
            single = self.grid.to_square(trunk.decode(mean))
            recs, latents = [], []
            for g in range(6):
                m, _ = trunk.encode(gather_frames(self.big_held, [self.maps[g]]))
                latents.append(m)
                recs.append(trunk.decode(m))
            six = self.grid.to_square(self.averaged(recs))
            dec_recs = [trunk.decode(self._pull_lat(mean, self.lat_fwd[g])) for g in range(6)]
            decsix = self.grid.to_square(self.averaged(dec_recs))
            z_bar = sum(self._pull_lat(latents[g], self.lat_inv[g]) for g in range(6)) / self.lat_coverage[None, None]
            latsix = self.grid.to_square(trunk.decode(z_bar))
            return tuple(float(10 * torch.log10(4.0 / (r.float() - floor.float()).pow(2).mean().clamp_min(1e-12)))
                         for r in (single, six, decsix, latsix))

    def branch_correlation(self, trunk) -> tuple[float, float]:
        """How alike the six passes' errors are on the cells all six cover (held-out pictures): six rotated pictures encoded separately, and one code rotated six ways (``decsix``)."""
        trunk.eval()
        with torch.no_grad():
            errors = []
            for g in range(6):
                m, _ = trunk.encode(gather_frames(self.big_held, [self.maps[g]]))
                errors.append(back_rotated(trunk.decode(m), self.inv_maps[g]) - self.fixed)
            region = (self.coverage > 5.5)[None, None].expand_as(errors[0])
            mean, _ = trunk.encode(self.fixed)
            self._lat_maps(mean.shape[-2:])
            code_errors = [back_rotated(trunk.decode(self._pull_lat(mean, self.lat_fwd[g])), self.inv_maps[g]) - self.fixed for g in range(6)]
            return error_correlation(errors, region), error_correlation(code_errors, region)

    def equivariance(self, net, mean, x, g: int):
        """L1 between the decode of the code rotated by 60g degrees and the picture rotated the same way, on the cells the rotated picture keeps
        (the footprint of a rotated crop does not fit its own rectangle). Makes ``decsix`` something the net is trained for."""
        self._lat_maps(mean.shape[-2:])
        rotated = net.decode(self._pull_lat(mean, self.lat_fwd[g]))
        index = self.inv_maps[(-g) % 6]
        keep = (index < 2 * ROWS * COLS).float().reshape(2, ROWS, COLS)
        return EQ_WEIGHT * masked_mean((rotated.float() - back_rotated(x, index).float()).abs(), keep)

    def reconstruct(self, net, arm, big):
        """(reconstruction, its target, mean, logvar) of one training batch for ``arm``."""
        if arm in ("plain", "plain24", "equiv"):
            target = centre_patch(big)
            recon, mean, logvar = net(target)
            return recon, target, mean, logvar
        frames = gather_frames(big, self.maps)
        recon, mean, logvar = net(frames)
        if arm == "aug24":
            return recon, frames, mean, logvar
        return self.averaged(recon.reshape(6, big.shape[0], 3, 2, ROWS, COLS)), centre_patch(big), mean, logvar

    def grown(self, path: str, recipe: Recipe):
        """The saved VAE (a Save-node file) grown to ``recipe.grow`` widths with the Expander, and the update scales that hold its old weights at ``recipe.freeze``
        (1 = frozen): the network answers like the old one at step 0, and only the new weights (or the share of the old ones left free) learn."""
        model = read(path, HexVAEModel)
        bigger, origin = VAEExpander(widths=recipe.grow).expand(model)
        net = VAESpec.from_dict(bigger.extra["vae"]).build(self.grid, checkpointing=True).to(DEV)
        net.load_state_dict(bigger.state)
        scales = origin.scales([recipe.freeze])
        print(f"grown to widths {recipe.grow}, old weights held at {recipe.freeze}; {scales.frozen_share:.0%} of the named weights take no update", flush=True)
        return net, scales.bind(net, torch.device(DEV))

    def run(self, arm: str, recipe: Recipe):
        steps, init, latent, save = recipe.steps, recipe.init, recipe.latent, recipe.save
        torch.manual_seed(0)
        scaled = []
        if recipe.grow:
            net, scaled = self.grown(init, recipe)
        else:
            net = VAESpec((32, 64, 128, 128), 1, latent, 3, 8).build(self.grid, checkpointing=True).to(DEV)
            if init:
                net.load_state_dict(load_file(init))
        if init:
            print(f"{arm}: initialized from {init}{' and grown to ' + str(recipe.grow) if recipe.grow else ''}; step 0 reads "
                  f"{tuple(round(v, 2) for v in self.evaluate(net))} (single/six/decsix/latsix)", flush=True)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=recipe.lr, weight_decay=0.0, betas=(0.9, 0.99))
        rng = np.random.default_rng(0)
        started = time.time()
        for step in range(steps):
            run_frac = min(1.0, max(0.0, (step - 100) / max(steps - 1 - 100, 1)))
            for group in opt.param_groups:
                group["lr"] = recipe.lr * min(1.0, (step + 1) / 100) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * run_frac)))
            net.train()
            mode = phase(arm, step, recipe.mix, recipe.block)
            with torch.autocast(DEV, dtype=torch.bfloat16):
                recon, target, mean, logvar = self.reconstruct(net, mode, self.batch(rng, 24 if mode in ("plain24", "equiv") else BATCH))
                extra = self.equivariance(net, mean, target, 1 + step % 5) if mode == "equiv" else 0.0
            l1 = masked_mean((recon.float() - target.float()).abs(), None)
            opt.zero_grad(set_to_none=True)
            (l1 + extra + 1e-6 * kl_term(mean, logvar)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            before = [p.detach().clone() for p, _ in scaled]
            opt.step()
            with torch.no_grad():
                for (p, mask), was in zip(scaled, before, strict=True):
                    p.copy_(was + (p - was) * mask)
            decay = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.0 - decay)
            if (step + 1) % (250 if steps <= 4000 else 1000) == 0 or step + 1 == steps:
                single, six, decsix, latsix = self.evaluate(ema)
                print(f"{arm} step {step + 1}: held-out PSNR single {single:.2f} / six {six:.2f} / "
                      f"decsix {decsix:.2f} / latsix {latsix:.2f} dB "
                      f"(l1 {float(l1.detach()):.4f}, {time.time() - started:.0f}s)", flush=True)
        if save:
            save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, save)
        frames, code = self.branch_correlation(ema)
        print(f"{arm}: error correlation between the six passes: rotated pictures {frames:+.3f}, one code rotated {code:+.3f}", flush=True)
        return self.evaluate(ema)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("arms", nargs="*", default=["plain", "plain24", "aug24", "frame"], choices=["plain", "plain24", "aug24", "frame", "cycle", "equiv"])
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--rows", type=int, help="crop height in cells (default 136); a multiple of 16 makes decsix/latsix exact")
    parser.add_argument("--latent", type=int, default=4, help="latent channels (6x the default is the six-latent code frame averaging gets for free)")
    parser.add_argument("--lr", type=float, default=1e-4, help="peak learning rate (a run from a long-trained model restarts it; the frame run ended at 2e-5)")
    parser.add_argument("--mix", default="1:1", help="cycle: plain24:frame blocks per round of 50-step blocks, e.g. 1:4")
    parser.add_argument("--block", type=int, default=CYCLE_BLOCK, help="cycle: steps per block; 1 switches every step")
    parser.add_argument("--grow", type=int, nargs=4, metavar="W", help="widen the --init model (a Save-node file) to these level widths with the Expander before training")
    parser.add_argument("--freeze", type=float, default=1.0, help="with --grow: how firmly the old weights are held (1 = frozen, 0 = trained fully)")
    parser.add_argument("--save", help="write the final EMA weights here (one arm only), to start a later run with --init")
    parser.add_argument("--init", help="start every arm from this saved VAE (safetensors)")
    args = parser.parse_args()
    if args.save and len(args.arms) != 1:
        parser.error("--save needs exactly one arm")
    if args.rows:
        configure(args.rows)
    recipe = Recipe(args.steps, args.init, args.latent, args.save, args.lr, tuple(int(n) for n in args.mix.split(":")), args.block,
                    tuple(args.grow) if args.grow else None, args.freeze)
    bench = FrameBench()
    finals = {arm: bench.run(arm, recipe) for arm in args.arms}
    for arm, (single, six, decsix, latsix) in finals.items():
        print(f"FINAL {arm:8s} single {single:.2f} dB | six {six:.2f} dB | decsix {decsix:.2f} dB | latsix {latsix:.2f} dB")


if __name__ == "__main__":
    main()
