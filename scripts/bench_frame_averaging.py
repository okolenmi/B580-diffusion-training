"""Plain hex VAE vs frame-averaged (6 rotations, shared trunk) at equal params/steps.

Measured 2026-12-15 (2,000 steps, batch 4 / frame batch 24 equiv.): frame 23.25 dB vs plain 21.58 dB at
equal steps, and vs plain-at-batch-24 (equal trunk samples) 22.84 dB -- a +0.41 dB gain from rotation
sharing itself at equal compute, widening over the run. See docs/research/hex-grid.md, "Where a hexagonal
advantage could be", orientation item.


Same data order, init, schedule (AdamW 1e-4, warmup 100, cosine to 0.2), EMA and held-out eval for both
arms. Frame arm: each crop is pulled from a 2x bigger source crop in all six 60-degree rotations, the
shared trunk reconstructs each, reconstructions are counter-rotated and averaged (masked by coverage).
"""

import copy
import math
import sqlite3
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from data.library import ImageSet
from research.hex.heximage import HexCrops, HexStore
from research.hex.lattice import HexCells
from research.hex.grid import HexGrid
from research.hex.pictures import split_held_out
from research.hex.spec import VAESpec
from research.hex.vae import masked_mean

DEV = "xpu"
ROWS, COLS = 136, 240
BROWS, BCOLS = 272, 480
STEPS = 2000
BATCH = 4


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


def main():
    c = sqlite3.connect("datasets/my_set/library.sqlite")
    rows = c.execute("select id,path,width,height from images").fetchall()
    images = ImageSet(tuple(r[0] for r in rows), {r[0]: r[1] for r in rows}, {r[0]: (r[2], r[3]) for r in rows}, dataset="my_set")
    store = HexStore("datasets/my_set/hex/d0.866025-b1024-a2-r3-v1")
    hexes = store.view(images, skip_missing=True)
    train_paths, held_paths = split_held_out([images.paths[i] for i in hexes.ids])
    by_path = {images.paths[i]: i for i in hexes.ids}
    train_ids = [by_path[p] for p in train_paths]
    held_ids = [by_path[p] for p in held_paths][:8]
    crops = HexCrops(hexes, columns=COLS, rows=ROWS, seed=0, ids=train_ids, levels=3)
    held_crops = HexCrops(hexes, columns=COLS, rows=ROWS, seed=0, ids=held_ids, levels=3)

    maps = [pull_map((ROWS, COLS), (BROWS, BCOLS), g) for g in range(6)]
    inv_maps = [pull_map((ROWS, COLS), (ROWS, COLS), (-g) % 6) for g in range(6)]
    coverage = sum((m < 2 * ROWS * COLS).float().reshape(2, ROWS, COLS) for m in inv_maps).to(DEV)

    def decoded(crops_obj, image_id):
        return crops_obj._field(image_id).to(DEV).float() / 127.5 - 1.0  # decode on the card: CPU-side conversion starves it at batch 24

    def big_crop(crops_obj, image_id, rng):
        field = decoded(crops_obj, image_id)
        _, _, fr, fj = field.shape
        if fr < BROWS or fj < BCOLS:
            field = F.pad(field, (0, max(0, BCOLS - fj), 0, max(0, BROWS - fr)), mode="replicate")
            _, _, fr, fj = field.shape
        top = int(rng.integers(0, fr - BROWS + 1)) if fr > BROWS else 0
        left = int(rng.integers(0, fj - BCOLS + 1)) if fj > BCOLS else 0
        return field[:, :, top:top + BROWS, left:left + BCOLS]

    def batch(rng):
        parts = []
        for _ in range(BATCH):
            image_id = train_ids[int(rng.integers(0, len(train_ids)))]
            parts.append(big_crop(crops, image_id, rng))
        return torch.stack(parts)

    def centre_patch(big):
        return big[..., (BROWS - ROWS) // 2:(BROWS - ROWS) // 2 + ROWS, (BCOLS - COLS) // 2:(BCOLS - COLS) // 2 + COLS]

    grid = HexGrid(HexCells(ROWS, COLS, density=0.8660254, levels=3))

    def centre_big(field):
        field = field.float() / 127.5 - 1.0 if field.dtype == torch.uint8 else field
        _, _, fr, fj = field.shape
        if fr < BROWS or fj < BCOLS:
            field = F.pad(field, (0, max(0, BCOLS - fj), 0, max(0, BROWS - fr)), mode="replicate")
            _, _, fr, fj = field.shape
        top, left = (fr - BROWS) // 2, (fj - BCOLS) // 2
        return field[:, :, top:top + BROWS, left:left + BCOLS]

    def run(frame: bool):
        torch.manual_seed(0)
        net = VAESpec((32, 64, 128, 128), 1, 4, 3, 8).build(grid, checkpointing=True).to(DEV)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.0, betas=(0.9, 0.99))
        rng = np.random.default_rng(0)
        fixed = []
        for image_id in held_ids:
            fixed.append(centre_big(crops._field(image_id).to(DEV))[None][0])
            fixed[-1] = centre_patch(fixed[-1][None])[0]
        fixed = torch.stack(fixed)

        def evaluate(trunk):
            trunk.eval()
            with torch.no_grad():
                if not frame:
                    mean, _ = trunk.encode(fixed)
                    rec = grid.to_square(trunk.decode(mean))
                else:
                    big = torch.stack([centre_big(crops._field(i).to(DEV)) for i in held_ids])
                    recs = []
                    for g in range(6):
                        patch = gather_frames(big, [maps[g]])[:len(held_ids)]
                        mean, _ = trunk.encode(patch)
                        rec_g = trunk.decode(mean)
                        flat = torch.cat((rec_g.reshape(len(held_ids), 3, -1), rec_g.new_zeros(len(held_ids), 3, 1)), dim=2)
                        recs.append(flat.index_select(2, inv_maps[g]).reshape(len(held_ids), 3, 2, ROWS, COLS))
                    rec = grid.to_square(sum(recs) / coverage[None, None])
                floor = grid.to_square(fixed)
                return float(10 * torch.log10(4.0 / (rec.float() - floor.float()).pow(2).mean().clamp_min(1e-12)))

        started = time.time()
        for step in range(STEPS):
            rise = min(1.0, (step + 1) / 100)
            run_frac = min(1.0, max(0.0, (step - 100) / max(STEPS - 1 - 100, 1)))
            fall = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * run_frac))
            for group in opt.param_groups:
                group["lr"] = 1e-4 * rise * fall
            big = batch(rng)
            target = centre_patch(big)
            with torch.autocast(DEV, dtype=torch.bfloat16):
                if frame:
                    frames = gather_frames(big, maps)
                    recon_f, mean, logvar = net(frames)
                    B = big.shape[0]
                    recon_frames = recon_f.reshape(6, B, 3, 2, ROWS, COLS)
                    backs = []
                    for g in range(6):
                        flat_g = torch.cat((recon_frames[g].reshape(B, 3, -1), recon_frames[g].new_zeros(B, 3, 1)), dim=2)
                        backs.append(flat_g.index_select(2, inv_maps[g]).reshape(B, 3, 2, ROWS, COLS))
                    recon = sum(backs) / coverage[None, None]
                    kl = masked_mean(0.5 * (mean.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()), None)
                else:
                    recon, mean, logvar = net(target)
                    kl = masked_mean(0.5 * (mean.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()), None)
            l1 = masked_mean((recon.float() - target.float()).abs(), None)
            loss = l1 + 1e-6 * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            decay = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.0 - decay)
            if (step + 1) % 250 == 0 or step + 1 == STEPS:
                ps = evaluate(ema)
                print(f"{'frame' if frame else 'plain'} step {step + 1}: held-out PSNR {ps:.2f} dB "
                      f"(l1 {float(l1):.4f}, {time.time() - started:.0f}s)", flush=True)
        return evaluate(ema)

    plain_final = run(False)
    frame_final = run(True)
    print(f"FINAL plain {plain_final:.2f} dB | frame {frame_final:.2f} dB | gap {frame_final - plain_final:+.2f} dB")


if __name__ == "__main__":
    main()
