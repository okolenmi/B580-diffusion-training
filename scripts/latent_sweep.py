"""Latent-channel sweep: hex vs square at latent 3/4/6, 5,000 steps each, identical protocol.

Plots held-out PSNR against latent size (cells x channels) per grid: if the hex curve sits left of the
square one, density 0.866 buys the same quality with fewer latent values; if they lie on top of each
other, 0.866 is just a smaller latent, not a free gain. (docs/research/hex-grid.md, items 1-2.)

    python scripts/latent_sweep.py   # from the repo root; needs the card and the stored hex folder
"""

import sqlite3
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.library import ImageSet
from research.hex.heximage import HexCrops, HexStore, square_size
from research.hex.pictures import CropsAhead, split_held_out
from research.hex.spec import GridSpec, VAESpec
from research.hex.vae_trainer import VAEConfig, VAETrainer

DEV = "xpu"
ROWS, COLS = 136, 240
STEPS = 5000


def main():
    c = sqlite3.connect("datasets/my_set/library.sqlite")
    rows = c.execute("select id,path,width,height from images").fetchall()
    images = ImageSet(tuple(r[0] for r in rows), {r[0]: r[1] for r in rows}, {r[0]: (r[2], r[3]) for r in rows}, dataset="my_set")
    hexes = HexStore("datasets/my_set/hex/d0.866025-b1024-a2-r3-v1").view(images, skip_missing=True)
    train_paths, held_paths = split_held_out([images.paths[i] for i in hexes.ids])
    by_path = {images.paths[i]: i for i in hexes.ids}
    train_ids = [by_path[p] for p in train_paths]
    held_ids = [by_path[p] for p in held_paths]
    print(f"train {len(train_ids)} held {len(held_ids)}", flush=True)

    results = {}
    for grid_name in ("hex", "square"):
        if grid_name == "hex":
            spec = GridSpec("hex", rows=ROWS, columns=COLS, density=hexes.density, levels=3, tight=True)
            latent_cells = 2 * (ROWS // 8) * (COLS // 8)
        else:
            w, h = square_size(ROWS, COLS, hexes.density, 3)
            spec = GridSpec("square", height=h, width=w, density=hexes.density, levels=3)
            latent_cells = (h // 8) * (w // 8)
        train = HexCrops(hexes, columns=COLS, rows=ROWS, seed=0, ids=train_ids, mode=grid_name, levels=3)
        held = HexCrops(hexes, columns=COLS, rows=ROWS, seed=0, ids=held_ids, mode=grid_name, levels=3)
        fixed = held.fixed(8)
        for latent_ch in (3, 4, 6):
            torch.manual_seed(0)
            net = VAESpec((32, 64, 128, 128), 1, latent_ch, 3, 8).build(spec.build())
            feed = CropsAhead(train, 4)
            trainer = VAETrainer(net, feed, VAEConfig(steps=STEPS, batch=4, lr=1e-4, warmup=100, kl=1e-6, seed=0, ema=0.999, lr_end=0.2),
                                 torch.device(DEV), precision=torch.bfloat16)
            started = time.time()
            scores = {}
            try:
                for step in range(STEPS):
                    trainer.step()
                    if (step + 1) % 500 == 0 or step + 1 == STEPS:
                        scores[step + 1] = trainer.evaluate(fixed)["psnr"]
                        print(f"{grid_name} latent{latent_ch} step {step + 1}: PSNR {scores[step + 1]:.2f} dB ({time.time() - started:.0f}s)", flush=True)
            finally:
                feed.close()
            values = latent_cells * latent_ch
            results[(grid_name, latent_ch)] = (values, scores[STEPS])
            print(f"RESULT {grid_name} latent={latent_ch} values={values} PSNR={scores[STEPS]:.2f}", flush=True)

    print("\nlatent values -> PSNR (5000 steps)")
    for grid_name in ("hex", "square"):
        pts = sorted((v, p) for (g, _), (v, p) in results.items() if g == grid_name)
        print(grid_name, " ".join(f"{v}:{p:.2f}" for v, p in pts))


if __name__ == "__main__":
    main()
