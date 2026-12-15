"""PSNR vs rotation angle for the trained fresh-20k hex and square VAEs, on held-out pictures."""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, ".")
from data.images import to_rgb
from engine.savable import read
from research.hex.heximage import ConvertSpec, convert, square_size
from research.hex.lattice import HexCells
from research.hex.pictures import split_held_out
from research.hex.resampling import hex_to_square
from research.hex.vae import HexVAEModel

DEV = "xpu"
SPEC = ConvertSpec()  # density sqrt(3)/2, base 1024 (convert() itself does not resize)
ROWS, COLS = 136, 240


def load_model(path):
    m = read(path, HexVAEModel)
    grid, net = m.network()
    return grid.to(DEV) if hasattr(grid, "to") else grid, net.to(DEV).eval()


def psnr(a, b):
    return float(10 * torch.log10(4.0 / (a.float() - b.float()).pow(2).mean().clamp_min(1e-12)))


def centre_square(picture: Image.Image, size: int) -> Image.Image:
    w, h = picture.size
    left, top = (w - size) // 2, (h - size) // 2
    return picture.crop((left, top, left + size, top + size))


def main():
    c = sqlite3.connect("datasets/my_set/library.sqlite")
    rows = c.execute("select id,path,width,height from images").fetchall()
    paths = [r[1] for r in rows]
    _, held_paths = split_held_out(paths)
    by_path = {r[1]: r for r in rows}
    held = [by_path[p] for p in held_paths][:8]
    print(f"{len(held)} held-out pictures")

    hex_grid, hex_net = load_model("output/saved/hex_vae_hex_step20000.safetensors")
    sq_grid, sq_net = load_model("output/saved/hex_vae_square_step20000.safetensors")
    hex_lat = HexCells(ROWS, COLS, density=SPEC.density, levels=3)
    sq_w, sq_h = square_size(ROWS, COLS, SPEC.density, 3)

    angles = [0, 15, 30, 45, 60, 75, 90]
    results = {a: {"hex": [], "square": []} for a in angles}
    for _, path, w, h in held:
        with Image.open(path) as opened:
            base = to_rgb(opened)
        side = min(base.size) // 2 * 2
        square_src = centre_square(base, side).resize((512, 512), Image.Resampling.LANCZOS)
        for angle in angles:
            rotated = square_src.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
            arr = np.asarray(rotated, dtype=np.float32) / 127.5 - 1.0
            square = torch.from_numpy(arr).permute(2, 0, 1)[None].to(DEV)
            field, _ = convert(square, SPEC, DEV)
            f = field[0].float() / 127.5 - 1.0  # (3,2,R,J)
            _, _, fr, fj = f.shape
            top, left = (fr - ROWS) // 2, (fj - COLS) // 2
            patch = f[:, :, top:top + ROWS, left:left + COLS][None]
            with torch.no_grad():
                mean, _ = hex_net.encode(patch)
                rec = hex_grid.to_square(hex_net.decode(mean))
                floor = hex_grid.to_square(patch)
                results[angle]["hex"].append(psnr(rec, floor))
                sq_patch = hex_to_square(patch, hex_lat.positions(0), sq_w, sq_h,
                                         hex_lat.pixel_size[0], hex_lat.pixel_size[1], hex_lat.cutoff)
                mean, _ = sq_net.encode(sq_patch)
                rec_s = sq_net.decode(mean)
                results[angle]["square"].append(psnr(rec_s, sq_patch))
    print(f"{'angle':>6} {'hex':>8} {'square':>8} {'gap':>7}")
    for a in angles:
        hm = sum(results[a]["hex"]) / len(results[a]["hex"])
        sm = sum(results[a]["square"]) / len(results[a]["square"])
        print(f"{a:6d} {hm:8.2f} {sm:8.2f} {hm - sm:+7.2f}")


if __name__ == "__main__":
    main()
