"""Hex convolution forms against each other: the current HexConv (three convolutions) and one that treats the parity as channels.

    python scripts/bench_hexconv_forms.py                      # on the XPU
    python scripts/bench_hexconv_forms.py --device cpu --size 32 --iters 2   # smoke test of the script itself

The pair form folds the two parities into the channels of one tensor (a free reshape of the brick layout) and computes each output parity with ONE
Conv2d of kernel 2x3 over 2*cin channels, with the centre and cross weights placed in it and zeros elsewhere. That is 12 taps' worth of arithmetic per output cell instead of 7,
in exchange for two library convolutions instead of three plus pads, a permute and an add. Whether that trade wins on the card is what this measures; the outputs are first
compared with HexConv, so a form that is not the same function is not timed.
Times are synchronised wall times per forward+backward call in milliseconds, bf16 autocast.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.hex.grid import HexConv  # noqa: E402

# (cin = cout, rows, cells per row) of the levels of the Hex VAE at 1080x1920-ish crops, batch 4
SHAPES = ((32, 136, 240), (64, 68, 120), (128, 34, 60))


def pair_weights(conv: HexConv) -> tuple[torch.Tensor, torch.Tensor]:
    """The two 2x3 kernels over (cin, parity) channels, ordered ``2 * c + parity`` as the reshape of ``[B, C, 2, R, J]`` gives them."""
    centre, cross = conv.center.weight[:, :, 0, 0], conv.cross.weight  # [cout, cin, 3], [cout, cin, 2, 2]
    cout, cin = centre.shape[:2]
    even = centre.new_zeros(cout, cin, 2, 2, 3)  # output parity 0: even cells in row i, odd cells in rows i..i+1, cells j..j+1
    odd = centre.new_zeros(cout, cin, 2, 2, 3)  # output parity 1: even cells in rows i-1..i, cells j-1..j; odd cells in row i
    even[:, :, 0, 0, :] = centre
    even[:, :, 1, :, 1:] = cross
    odd[:, :, 0, :, :2] = cross
    odd[:, :, 1, 1, :] = centre
    return even.reshape(cout, 2 * cin, 2, 3), odd.reshape(cout, 2 * cin, 2, 3)


def pair_form(conv: HexConv, x: torch.Tensor) -> torch.Tensor:
    b, c, _, r, j = x.shape
    even_w, odd_w = pair_weights(conv)
    z = x.reshape(b, 2 * c, r, j)
    bias = conv.center.bias
    out_even = F.conv2d(F.pad(z, (1, 1, 0, 1)), even_w.to(x.dtype), None if bias is None else bias.to(x.dtype))
    out_odd = F.conv2d(F.pad(z, (1, 1, 1, 0)), odd_w.to(x.dtype), None if bias is None else bias.to(x.dtype))
    return torch.stack((out_even, out_odd), dim=2)


def timed(fn, device: torch.device, iters: int) -> float:
    sync = getattr(getattr(torch, device.type, None), "synchronize", lambda: None)
    for _ in range(max(2, iters // 4)):
        fn()
    sync()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - start) / iters * 1000


def step_time(form, conv: HexConv, x: torch.Tensor, device: torch.device, iters: int) -> float:
    def step() -> None:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            form(conv, x).float().square().mean().backward()

    return timed(step, device, iters)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--size", type=int, default=0, help="override rows and cells per row of every shape (smoke tests)")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    device = torch.device(args.device)
    print(f"{'shape':>16} {'current':>10} {'pair':>10}   max difference")
    for width, rows, cols in SHAPES:
        rows, cols = (args.size, args.size) if args.size else (rows, cols)
        conv = HexConv(width, width, torch.ones(2, rows, cols)).to(device)
        x = torch.randn(args.batch, width, 2, rows, cols, device=device, requires_grad=True)
        with torch.no_grad():
            difference = (conv(x) - pair_form(conv, x)).abs().max().item()
        times = [step_time(form, conv, x, device, args.iters) for form in (lambda c, v: c(v), pair_form)]
        print(f"{width:>4} {rows:>3}x{cols:<4}  {times[0]:>8.2f}   {times[1]:>8.2f}   {difference:.2e}")


if __name__ == "__main__":
    main()
