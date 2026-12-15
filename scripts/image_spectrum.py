"""Where the energy of your pictures sits in the frequency plane: what a hexagonal lattice can and cannot gain on them.

    python scripts/image_spectrum.py <folder> [--size 1024] [--limit 200]
    python scripts/image_spectrum.py --synthetic            # self-check on made-up fields

A square grid holds the band |fx|, |fy| <= 0.5 cycles per pixel. A hexagonal lattice with 13.4 % fewer cells (density 0.866) holds the circle of radius 0.5
and loses the four corners of the square; at equal density it holds a hexagon that is wider on one axis and cut on the others. Whether that costs anything depends on
how much energy the corners carry, and how it is spread over orientations. Two numbers per folder (luminance, Hann window, DC removed, power averaged over pictures):

* ``corner``: the share of power beyond radius 0.5. Small means a lattice that keeps only the circle (density 0.866) loses little on these pictures.
* ``axis/diagonal``: power in the four 30 degree cones around the axes divided by the four around the diagonals, in the ring 0.1 <= r <= 0.5. 1.0 is an isotropic spectrum;
  natural pictures usually have more along the axes (the oblique effect), which favours a square grid whose own axes are the same two directions.

The size matters: pictures are first scaled so that the shorter side is ``--size`` (the size the trainer sees), with a box filter, and the centre square is analysed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
RING = (0.1, 0.5)
CONE = np.deg2rad(15.0)


class Spectrum:
    """The power spectrum of a square luminance field, with the two summaries."""

    def __init__(self, field: np.ndarray):
        n = field.shape[0]
        window = np.outer(np.hanning(n), np.hanning(n))
        field = (field - field.mean()) * window
        self.power = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
        freq = np.fft.fftshift(np.fft.fftfreq(n))
        fx, fy = np.meshgrid(freq, freq)
        self.radius = np.hypot(fx, fy)
        self.angle = np.arctan2(fy, fx)

    def corner(self) -> float:
        total = self.power.sum()
        return float(self.power[self.radius > 0.5].sum() / total) if total else 0.0

    def cones(self) -> tuple[float, float]:
        ring = (self.radius >= RING[0]) & (self.radius <= RING[1])
        folded = np.abs(((self.angle + np.pi / 4) % (np.pi / 2)) - np.pi / 4)  # distance to the nearest axis
        axis = ring & (folded <= CONE)
        diagonal = ring & (folded >= np.pi / 4 - CONE)
        return float(self.power[axis].sum()), float(self.power[diagonal].sum())


def luminance(path: Path, size: int) -> np.ndarray:
    picture = Image.open(path).convert("L")
    scale = size / min(picture.size)
    if scale < 1:
        picture = picture.resize((max(1, round(picture.width * scale)), max(1, round(picture.height * scale))), Image.BOX)
    field = np.asarray(picture, dtype=np.float64) / 255.0
    n = min(field.shape)
    top, left = (field.shape[0] - n) // 2, (field.shape[1] - n) // 2
    return field[top : top + n, left : left + n]


def summarize(fields) -> tuple[int, float, float]:
    corner, axis, diagonal, count = 0.0, 0.0, 0.0, 0
    for field in fields:
        spectrum = Spectrum(field)
        a, d = spectrum.cones()
        corner, axis, diagonal, count = corner + spectrum.corner(), axis + a, diagonal + d, count + 1
    return count, corner / max(count, 1), axis / diagonal if diagonal else float("nan")


def synthetic(n: int = 256) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    freq = np.fft.fftfreq(n)
    radius = np.hypot(*np.meshgrid(freq, freq))
    amplitude = 1.0 / np.maximum(radius, 1.0 / n)
    isotropic = np.fft.ifft2(amplitude * np.exp(2j * np.pi * rng.random((n, n)))).real
    fx, fy = np.meshgrid(freq, freq)
    stretched = np.fft.ifft2(amplitude * np.exp(-8 * np.minimum(np.abs(fx), np.abs(fy)) / 0.5) * np.exp(2j * np.pi * rng.random((n, n)))).real
    return {"white noise": rng.standard_normal((n, n)), "isotropic 1/f": isotropic, "energy on the axes": stretched}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        for name, field in synthetic().items():
            _, corner, ratio = summarize([field])
            print(f"{name:20s} corner {corner:6.1%}   axis/diagonal {ratio:5.2f}")
        return
    if args.folder is None or not args.folder.is_dir():
        sys.exit("give a folder of pictures (or --synthetic)")
    paths = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in EXTENSIONS)[: args.limit]
    count, corner, ratio = summarize(luminance(p, args.size) for p in paths)
    print(f"{count} pictures at {args.size} px: corner {corner:.2%}   axis/diagonal {ratio:.2f}")


if __name__ == "__main__":
    main()
