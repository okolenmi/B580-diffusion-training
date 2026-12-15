"""HexConv forms: the split centre+cross convolutions vs one dense Conv2d over parity-stacked channels.

Checks the two forms agree (fp32), then times forward and forward+backward on the XPU at the VAE's
shapes (batch 4, bf16). Run: ``python scripts/bench_hexconv_forms.py`` (needs the card; on a CPU-only
machine it says so and exits). The dense form is what ``HexConv`` runs now
(``research/hex/grid.py`` ``_dense_hex_weight``); this script keeps the split form as the reference
so the comparison stays reproducible.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.hex.grid import _dense_hex_weight, _interleaved_bias  # noqa: E402


def split_form(x, wc, bc, wx):
    """The original three-convolution form: centre over both arrays, cross per parity on pads."""
    even, odd = x[:, :, 0], x[:, :, 1]
    around = torch.stack((F.conv2d(F.pad(odd, (0, 1, 0, 1)), wx),
                          F.conv2d(F.pad(even, (1, 0, 1, 0)), wx)), dim=2)
    b, c, p, r, j = x.shape
    core = F.conv2d(x.permute(0, 2, 1, 3, 4).reshape(b * p, c, r, j), wc.squeeze(2), bc, padding=(0, 1))
    return core.reshape(b, p, -1, r, j).permute(0, 2, 1, 3, 4) + around


def dense_form(x, wc, bc, wx):
    b, c, p, r, j = x.shape
    out = F.conv2d(x.reshape(b, 2 * c, r, j), _dense_hex_weight(wc[:, :, 0, 0, :], wx, odd_centre_row=1),
                   _interleaved_bias(bc), padding=1)
    return out.reshape(b, -1, p, r, j)


def bench(fn, iters=30):
    for _ in range(5):
        fn()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.xpu.synchronize()
    return (time.time() - t0) / iters * 1000


def main():
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        print("no XPU here: the timing comparison needs the card")
        return
    for (B, Cin, Cout, R, J) in [(4, 3, 32, 136, 240), (4, 32, 32, 136, 240), (4, 64, 64, 68, 120),
                                 (4, 128, 128, 17, 30), (4, 32, 3, 136, 240)]:
        g = torch.Generator(device="xpu").manual_seed(0)
        wc = (torch.randn(Cout, Cin, 1, 1, 3, generator=g, device="xpu") * 0.3).float()
        bc = (torch.randn(Cout, generator=g, device="xpu") * 0.1).float()
        wx = (torch.randn(Cout, Cin, 2, 2, generator=g, device="xpu") * 0.3).float()
        x = torch.randn(B, Cin, 2, R, J, generator=g, device="xpu") * 0.5
        with torch.no_grad():
            diff = float((split_form(x, wc, bc, wx) - dense_form(x, wc, bc, wx)).abs().max())
        print(f"{(B, Cin, Cout, R, J)} fp32 maxdiff {diff:.2e}")
        xb = x.bfloat16()
        wcb, bcb, wxb = wc.bfloat16(), bc.bfloat16(), wx.bfloat16()
        dy = torch.randn(B, Cout, 2, R, J, generator=g, device="xpu", dtype=torch.bfloat16)

        def run(form):
            xt = xb.detach().clone().requires_grad_(True)
            w1 = wcb.detach().clone().requires_grad_(True)
            w2 = wxb.detach().clone().requires_grad_(True)
            b1 = bcb.detach().clone().requires_grad_(True)
            torch.autograd.grad(form(xt, w1, b1, w2), (xt, w1, b1, w2), dy)

        with torch.no_grad():
            f_split = bench(lambda: split_form(xb, wcb, bcb, wxb))
            f_dense = bench(lambda: dense_form(xb, wcb, bcb, wxb))
        print(f"   fwd {f_split:.3f} ms vs {f_dense:.3f} ms | fwd+bwd {bench(lambda: run(split_form)):.3f} ms "
              f"vs {bench(lambda: run(dense_form)):.3f} ms")


if __name__ == "__main__":
    main()
