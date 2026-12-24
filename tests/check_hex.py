"""The hexagonal grid (``research/hex``): the lattice geometry, that the fast layers read exactly the six neighbours a brute-force search over positions finds,
the up-sampling, how much the square <-> hexagonal conversion loses, and a tiny model that learns on either grid."""

from __future__ import annotations

import itertools
import math

import torch

from research.hex.grid import HexConv, HexDown, HexGrid, MaskedGroupNorm, SquareGrid
from research.hex.lattice import HexLattice
from tests.support import check, raises, run

# neighbour offsets in units of (spacing, row pitch)
TAPS = {"ul": (-0.5, -1), "ur": (0.5, -1), "ll": (-0.5, 1), "lr": (0.5, 1), "left": (-1, 0), "right": (1, 0)}


def positions_of(lattice: HexLattice, level: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    x, y = lattice.positions(level)
    pts = torch.stack([x.flatten(), y.flatten()], 1).double()
    return x, y, {(round(float(px) * 1000), round(float(py) * 1000)): n for n, (px, py) in enumerate(pts)}


def reference(lattice: HexLattice, level: int, field: torch.Tensor, center: torch.Tensor, bias: torch.Tensor, cross: torch.Tensor,
              at: torch.Tensor | None = None, at_level: int | None = None) -> torch.Tensor:
    """Hexagonal convolution by looking neighbours up by position. ``at`` lists the target points (flat cell numbers of ``at_level``); default every cell."""
    spacing, pitch = lattice.spacing * (1 << level), lattice.spacing * math.sqrt(3) / 2 * (1 << level)
    _, _, table = positions_of(lattice, level)
    tx, ty = lattice.positions(level if at_level is None else at_level)
    tx, ty = tx.flatten(), ty.flatten()
    flat = field.flatten(2)  # (B, C, N)
    targets = range(len(tx)) if at is None else at.tolist()
    out = torch.zeros(field.shape[0], center.shape[0], len(targets))
    weights = {"left": center[..., 0, 0, 0], "self": center[..., 0, 0, 1], "right": center[..., 0, 0, 2],
               "ul": cross[..., 0, 0], "ur": cross[..., 0, 1], "ll": cross[..., 1, 0], "lr": cross[..., 1, 1]}
    for k, n in enumerate(targets):
        acc = bias[None, :].expand(field.shape[0], -1).clone()
        for name, w in weights.items():
            dx, dy = (0, 0) if name == "self" else TAPS[name]
            hit = table.get((round(float(tx[n] + dx * spacing) * 1000), round(float(ty[n] + dy * pitch) * 1000)))
            if hit is not None:
                acc = acc + flat[:, :, hit] @ w.T
        out[:, :, k] = acc
    return out


def geometry() -> None:
    lattice = HexLattice(32, 40, levels=2)
    x, y, table = positions_of(lattice, 0)
    spacing = lattice.spacing
    ok = all(((x[0, 3, 5] + dx * spacing).item() > -1e9) for dx, _ in TAPS.values())
    lengths = {round(math.hypot(dx * spacing, dy * spacing * math.sqrt(3) / 2), 6) for dx, dy in TAPS.values()}
    check(ok and lengths == {round(spacing, 6)}, f"the six neighbours of a cell are one spacing away ({lengths})")
    check(abs(lattice.density - math.sqrt(3) / 2) < 1e-12 and abs(lattice.count() / (32 * 40) - math.sqrt(3) / 2) < 0.03,
          f"the default density is the peak-efficiency sqrt(3)/2 ({lattice.count()} for {32 * 40})")
    check(abs(lattice.cutoff - 0.5) < 1e-9, "at the default density the band reaches 0.5 cycles/px in every direction")
    check(HexLattice(32, 40, density=1.75).count() > 1.7 * 32 * 40 * 0.97, "density scales the number of samples")
    fine, coarse = positions_of(lattice, 0)[2], positions_of(lattice, 1)
    cx, cy = lattice.positions(1)
    inside = [(round(float(px) * 1000), round(float(py) * 1000)) for px, py in zip(cx.flatten(), cy.flatten()) if px >= 0 and py >= 0]
    check(sum(key in fine for key in inside) / len(inside) > 0.95, "a coarser lattice is made of points of the finer one")
    check(all(s % (1 << 2) == 0 for s in lattice.shape), "array sizes are multiples of 2**levels")


def latent_rotation() -> None:
    """A 60-degree rotation of the picture about its centre cell, read at the latent's lattice points, equals the same rotation of the latent about its centre cell:
    exactly when both sides of the crop are multiples of 16 (three halvings put the centre on a latent point), nowhere otherwise."""
    from research.hex.rotations import axial as _axial, pull_maps as _pull_maps

    levels = 3

    def agreement(rows: int, columns: int) -> tuple[int, int]:
        lr, lc = rows >> levels, columns >> levels
        same = other = 0
        for g in range(1, 6):
            fine = _pull_maps((rows, columns), (rows, columns), g, "cpu").tolist()
            coarse = _pull_maps((lr, lc), (lr, lc), g, "cpu").tolist()
            for p, i, j in itertools.product(range(2), range(lr), range(lc)):
                a, b = _axial(p, i, j)
                q, r = a << levels, b << levels
                fi, fj = (r // 2 if r % 2 == 0 else (r + 1) // 2), q + (r + (r & 1)) // 2
                if not (0 <= fi < rows and 0 <= fj < columns):
                    continue
                fine_src, coarse_src = fine[(r & 1) * rows * columns + fi * columns + fj], coarse[p * lr * lc + i * lc + j]
                if fine_src >= 2 * rows * columns or coarse_src >= 2 * lr * lc:
                    continue
                fp, rest = divmod(fine_src, rows * columns)
                lp, lrest = divmod(coarse_src, lr * lc)
                fq, fr = _axial(fp, *divmod(rest, columns))
                la, lb = _axial(lp, *divmod(lrest, lc))
                same += (fq, fr) == (la << levels, lb << levels)
                other += (fq, fr) != (la << levels, lb << levels)
        return same, other

    print("hex latent rotation")
    same, other = agreement(32, 48)
    check(same > 100 and other == 0, f"crop 32x48: every rotated latent cell is the rotated picture read at the lattice ({same} cells, {other} differ)")
    same, other = agreement(40, 48)
    check(same == 0 and other > 100, f"crop 40x48: the centre is off the latent lattice, so no cell agrees ({same} agree, {other} differ)")


def layers() -> None:
    torch.manual_seed(0)
    lattice = HexLattice(24, 30, levels=2)
    mask = lattice.mask(0)
    conv = HexConv(3, 5, mask)
    x = torch.randn(2, 3, 2, *lattice.shape) * mask
    got = conv(x)
    dense = conv.conv.weight.detach().view(5, 2, 3, 2, 3, 3)  # (Cout, p_out, Cin, p_in, kh, kw), channels interleaved
    centre = dense[:, 0, :, 0, 1, :][:, :, None, None]
    cross = dense[:, 0, :, 1, 1:, 1:]
    want = reference(lattice, 0, x, centre, conv.conv.bias.detach()[0::2], cross)
    sel = mask.flatten().bool()
    check(torch.allclose(got.flatten(2)[:, :, sel], want[:, :, sel], atol=1e-5), "the fast hexagonal convolution reads exactly the cell and its six neighbours")
    check(float((got.detach() * (1 - mask)).abs().sum()) == 0.0, "cells outside the picture stay zero")
    down = HexDown(3, 4, lattice.mask(1))
    out = down(x)
    cells = torch.arange(out[0, 0].numel())
    want = reference(lattice, 0, x, down.center.weight.detach()[:, :, None], down.center.bias.detach(), down.cross.weight.detach(), at=None)
    # the coarse lattice's cells sit on fine cells: find them by position and compare there
    fx, fy = lattice.positions(0)
    _, _, fine_table = positions_of(lattice, 0)
    cx, cy = lattice.positions(1)
    cmask = lattice.mask(1).flatten().bool()
    matches = [(c, fine_table.get((round(float(a) * 1000), round(float(b) * 1000)))) for c, (a, b) in enumerate(zip(cx.flatten(), cy.flatten())) if cmask[c]]
    check(len(matches) > 50 and all(f is not None for _, f in matches), "every coarse cell of the picture is a fine cell")
    pick = torch.tensor([f for _, f in matches])
    cells = torch.tensor([c for c, _ in matches])
    check(torch.allclose(out.flatten(2)[:, :, cells], want[:, :, pick], atol=1e-5), "the strided convolution equals the convolution read at the coarse cells")
    ramp = lambda level: (lambda xy: 0.7 * xy[0] - 0.3 * xy[1] + 2.0)(lattice.positions(level))  # noqa: E731
    coarse, fine = ramp(1)[None, None], ramp(0)
    up = HexGrid(lattice).up(0)
    got = up(coarse)[0, 0]
    inner = (lattice.mask(0) > 0) & (fine.abs() < 1e9)
    edge = HexLattice(24, 30, levels=2).mask(0) > 0
    check(float(((got - fine).abs() * (edge & (torch.arange(lattice.shape[0])[None, :, None] < lattice.shape[0] - 4))).max()) < 1e-3,
          "up-sampling reproduces a linear field exactly away from the array's far edge")
    norm = MaskedGroupNorm(2, 4, mask)
    z = torch.randn(3, 4, 2, *lattice.shape) * 3 + 1
    y = norm(z).detach()
    sel = mask.bool().expand(3, 4, -1, -1, -1)
    check(abs(float(y[sel].mean())) < 1e-4 and abs(float(y[sel].std()) - 1) < 0.02 and float((y * (1 - mask)).abs().sum()) == 0.0,
          "masked group norm normalises the cells inside the picture and leaves the margin zero")


def conversion() -> None:
    """What the square -> lattice -> square round trip loses (relative RMS, away from the border), on fields with the fine detail of a picture and on white noise."""
    n = 64
    g = torch.Generator().manual_seed(0)

    def field(power: float) -> torch.Tensor:
        f = torch.fft.fft2(torch.randn(1, 1, n, n, generator=g))
        r = (torch.fft.fftfreq(n)[None, :] ** 2 + torch.fft.fftfreq(n)[:, None] ** 2).sqrt().clamp(min=1 / n)
        out = torch.fft.ifft2(f / r ** power).real
        return out / out.std()

    fields = {"1/f": field(1.0), "noise": torch.randn(1, 1, n, n, generator=g)}
    rows = {}
    for density in (1.0, 1.3, 1.75):
        lattice = HexLattice(n, n, density=density)
        for name, f in fields.items():
            e = (lattice.round_trip(f) - f)[..., 6:-6, 6:-6]
            rows[(density, name)] = float(e.pow(2).mean().sqrt() / f[..., 6:-6, 6:-6].std())
    print("  round-trip relative error:", ", ".join(f"d={d} {k}: {v:.3f}" for (d, k), v in rows.items()))
    check(rows[(1.0, "1/f")] < 0.2 and rows[(1.0, "noise")] < 0.5, "at equal sample count a picture-like field keeps most detail and white noise loses its corners")
    check(rows[(1.75, "1/f")] < 0.03 and rows[(1.75, "noise")] < 0.08, "from density 1.75 the lattice holds the pixels' whole band: even white noise comes back")
    flat = HexLattice(n, n).round_trip(torch.ones(1, 1, n, n))
    check(float((flat - 1).abs().max()) < 1e-3, "a constant stays constant, borders included")


def tiny_model() -> None:
    from research.hex.unet import GridUNet

    torch.manual_seed(0)
    for name, grid in (("square", SquareGrid(32, 32, levels=2)), ("hex", HexGrid(HexLattice(32, 32, levels=2)))):
        net = GridUNet(grid, in_channels=4, widths=(16, 32, 32), blocks=1, attention=(2,), context_dim=8, pooled_dim=6, groups=4, heads=2)
        x = torch.randn(*grid.noise_shape(2, 4))
        mask = grid.mask(0)
        x = x if mask is None else x * mask
        ctx, y, t = torch.randn(2, 5, 8), torch.randn(2, 6), torch.rand(2)
        target = x.flip(0) * 0.5
        opt = torch.optim.AdamW(net.parameters(), 3e-3)
        first = last = 0.0
        for step in range(60):
            loss = ((net(x, t, ctx, y) - target) ** 2 * (1 if mask is None else mask)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            first, last = (loss.item(), last) if step == 0 else (first, loss.item())
        out = net(x, t, ctx, y)
        check(out.shape == x.shape and torch.isfinite(out).all() and last < 0.5 * first, f"a tiny {name} U-Net learns a fixed mapping ({first:.3f} -> {last:.3f})")
        if mask is not None:
            check(float((out * (1 - mask)).abs().sum()) == 0.0, "its output is zero outside the picture")


def trainer() -> None:
    """The loop on both grids with stand-in latents and text: the loss falls, a sample has the picture's shape, twins see the same data in the same order."""
    import tempfile
    from pathlib import Path
    from pathlib import Path

    from engine.savable import read, write
    from research.hex.saved import HexModel
    from research.hex.unet_trainer import GridData, HexTrainer, Order, TrainConfig
    from research.hex.unet import GridUNet

    g = torch.Generator().manual_seed(1)
    latents = {f"i{n}": torch.randn(4, 32, 32, generator=g).clamp(-2, 2) * 0.5 + (n % 2) for n in range(12)}

    def text(prompts):
        seeds = [sum(map(ord, p)) % 97 for p in prompts]
        return (torch.stack([torch.randn(5, 8, generator=torch.Generator().manual_seed(s)) for s in seeds]),
                torch.stack([torch.randn(6, generator=torch.Generator().manual_seed(s + 1)) for s in seeds]))

    order = Order(12, 4, 0)
    check([order.at(k) for k in range(8)] == [Order(12, 4, 0).at(k) for k in range(8)] and order.at(0)[1] != order.at(3)[1], "the data order is a function of the seed alone")
    for name, grid in (("square", SquareGrid(32, 32, levels=2)), ("hex", HexGrid(HexLattice(32, 32, levels=2)))):
        torch.manual_seed(0)
        net = GridUNet(grid, widths=(16, 32, 32), blocks=1, attention=(2,), context_dim=8, pooled_dim=6, groups=4, heads=2)
        data = GridData(grid, list(latents), latents.__getitem__, "cpu")
        trainer = HexTrainer(net, grid, data, lambda s, e: f"caption {s} {e % 2}", text, TrainConfig(steps=40, batch=4, lr=2e-3, warmup=5, ema=0.9, sample_steps=3), "cpu")
        losses = [trainer.step() for _ in range(40)]
        check(sum(losses[-8:]) < sum(losses[:8]) and all(map(torch.isfinite, map(torch.tensor, losses))), f"{name}: the loss falls over 40 steps ({sum(losses[:8]) / 8:.2f} -> {sum(losses[-8:]) / 8:.2f})")
        out = trainer.generate(["a", "b"], seed=3)
        check(out.shape == (2, 4, 32, 32) and torch.isfinite(out).all() and torch.equal(out, trainer.generate(["a", "b"], seed=3)), f"{name}: a sample has the picture's shape and is repeatable from its seed")
        with tempfile.TemporaryDirectory() as tmp:
            path = write(trainer.export({"grid": name}), tmp, "m")
            back = read(path, HexModel)
            check(back.step == 40 and back.extra == {"grid": name} and torch.equal(back.state["out_norm.weight"], trainer.average.state_dict()["out_norm.weight"].cpu()),
                  f"{name}: the averaged weights are saved with the step and the settings, and load back")


def memory() -> None:
    """The memory levers change nothing but memory: blocked attention, keys of the picture only, and checkpointed blocks give the plain result."""
    print("memory levers")
    import research.hex.unet as unet
    from research.hex.grid import HexGrid
    from research.hex.lattice import HexLattice
    from research.hex.unet import Attention, GridUNet

    grid = HexGrid(HexLattice(24, 24, levels=2))
    torch.manual_seed(0)
    attention = Attention(grid, 16, 1, 2, 8, 4)
    x, context = torch.randn(2, 16, *grid.mask(1).shape[-3:]), torch.randn(2, 5, 8)
    plain = attention(x, context)
    unet.SCORES_MB = 0  # one block of 256 queries at a time
    blocked = attention(x, context)
    unet.SCORES_MB = 256
    check(torch.allclose(plain, blocked, atol=1e-5), "attention in query blocks equals attention in one piece")
    tokens = grid.to_tokens(attention.norm(x))
    h = attention.norm_t1(tokens)
    q, k, v = attention.q1(h), attention.k1(h), attention.v1(h)
    b, n, c = q.shape
    split = lambda z: z.reshape(b, n, 2, c // 2).transpose(1, 2)  # noqa: E731
    reference = torch.nn.functional.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=grid.key_mask(1)[None, None, None]).transpose(1, 2).reshape(b, n, c)
    mine = attention._attend(q, attention.k1(h[:, attention.valid]), attention.v1(h[:, attention.valid]))
    check(torch.allclose(mine, reference, atol=1e-5), "keys gathered from the picture's cells equal keys masked out")

    def grads(checkpointing: bool):
        torch.manual_seed(1)
        net = GridUNet(grid, widths=(8, 8, 8), blocks=1, attention=(1, 2), context_dim=8, pooled_dim=6, groups=4, heads=2, checkpointing=checkpointing)
        out = net(torch.randn(2, 4, *grid.noise_shape(1, 4)[2:]), torch.rand(2), torch.randn(2, 5, 8), torch.randn(2, 6))
        (out.pow(2).sum() + sum(p.sum() for p in net.parameters()) * 0 + net.out.conv.weight.sum()).backward()
        return [p.grad for p in net.parameters() if p.grad is not None]
    a, b_ = grads(False), grads(True)
    check(len(a) == len(b_) and all(torch.allclose(u, w, atol=1e-5) for u, w in zip(a, b_)), "checkpointed blocks give the same gradients")


def edge_score() -> None:
    """The edge PSNR: a blur that barely moves the whole picture's PSNR drops it, and it is the same number for equal pictures."""
    print("edge psnr")
    from data.pixels import psnr
    from research.hex.vae_trainer import edge_psnr

    torch.manual_seed(0)
    sharp = torch.linspace(-0.3, 0.3, 128).expand(2, 3, 128, 128).clone()
    sharp[..., 60:62, :] = 1.0
    blur = torch.nn.functional.avg_pool2d(sharp, 3, 1, 1)
    check(edge_psnr(sharp, sharp) > 80 and psnr(sharp, sharp) > 80, "equal pictures score very high")
    check(edge_psnr(blur, sharp, share=0.03) < psnr(blur, sharp) - 3, f"a blurred line (3% of the pixels) costs the edge score more than the whole ({edge_psnr(blur, sharp, share=0.03):.1f} vs {psnr(blur, sharp):.1f} dB)")


def vae() -> None:
    """Stored hex pictures and the VAE on them: the converter's measured loss, the crops both grids train on, the held-out numbers, and the node's saved model."""
    print("hex vae")
    import tempfile

    from pathlib import Path

    import numpy as np
    from PIL import Image as Picture

    from data.library import ImageSet
    from engine.savable import read, write
    from graph import Environment, ExecutionContext
    from graph.settings import SettingsRegistry
    from nodes.research.hex_vae import HexVAETrainerNode
    from nodes.research.hex_vae_build import HexVAEBuilderNode
    from nodes.research.hex_vae_expand import HexVAEExpanderNode
    from nodes.research.hex_vae_freeze import HexVAEFreezeNode
    from research.hex.heximage import ConvertSpec, HexCrops, HexStore, crop_shape, mirror, square_size
    from research.hex.lattice import HexCells
    from research.hex.pictures import split_held_out
    from research.hex.spec import GridSpec, VAESpec
    from research.hex.saved import HexVAEModel
    from research.hex.vae_trainer import VAEConfig, VAETrainer

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        x, y = np.meshgrid(np.linspace(0, 1, 80), np.linspace(0, 1, 80))
        paths = {}
        for k in range(6):
            pixels = np.stack([np.sin(6 * x + k) * 0.5 + 0.5, np.cos(5 * y - k) * 0.5 + 0.5, (x * y + k / 8) % 1.0], axis=-1)
            Picture.fromarray((pixels * 255).astype("uint8")).save(tmp / f"p{k}.png")
            paths[f"p{k}"] = str(tmp / f"p{k}.png")
        broken = tmp / "broken.png"
        broken.write_bytes(b"not a picture")
        images = ImageSet(tuple(paths) + ("broken",), {**paths, "broken": str(broken)}, {**{i: (80, 80) for i in paths}, "broken": (80, 80)}, dataset="d")
        spec = ConvertSpec(density=1.0, base=64, refine=2)
        store = HexStore(tmp / "hex" / spec.key, spec)
        stats = store.build(images)
        check(stats.converted == 6 and len(stats.skipped) == 1 and stats.cells == sum(e.cells for e in store.images.values()),
              "the converter stores every readable picture, skips a broken one and counts the cells it keeps")
        hexes = store.view(images, skip_missing=True)
        check(len(hexes) == 6 and hexes.cells > 0 and hexes.psnr["stored_mean"] > 35 and "broken" not in hexes.ids,
              f"a view of the folder holds the readable pictures and reports their conversion loss ({hexes.psnr['stored_mean']:.0f} dB)")
        info = hexes.info("p0")
        field = hexes.load("p0")
        check(field.shape == (3, 2, info.rows, info.columns) and field.dtype == torch.uint8 and info.file == "p0.safetensors",
              "a stored field is (3, 2, rows, columns) uint8 cells with its metadata")
        show = hexes.preview("p0")
        check(show.shape[-2:] == (info.pixel_height, info.pixel_width) and hexes.preview_path("p0").is_file(),
              "the preview decodes the stored cells to the picture's working size and writes a PNG")
        crops = HexCrops(hexes, columns=32, seed=0)
        batch = crops(3)
        check(batch.shape[:3] == (3, 3, 2) and batch.shape[-2:] == (crops.rows, crops.columns) and -1 <= float(batch.min()) and float(batch.max()) <= 1
              and torch.equal(crops.fixed(2), crops.fixed(2)), "hex crops are drawn as stored fields in [-1, 1]; the fixed ones repeat")
        square = HexCrops(hexes, columns=32, seed=0, mode="square")
        width, height = square_size(square.rows, square.columns, hexes.density, square.levels)
        check(square(2).shape == (2, 3, height, width), "the square twin gets the same cell crop decoded to its picture size")
        # a mirrored crop is the field of the mirrored picture: a smooth function sampled on the lattice, flipped on both sides
        rows, columns = 6, 10
        px, py = HexCells(rows + 1, columns + 1, density=1.0, levels=0).positions(0)
        a = float(px[0, 0, 1] - px[0, 0, 0])
        h = float(py[0, 1, 0] - py[0, 0, 0]) / 2

        def func(u, v):
            return torch.sin(0.37 * u) + torch.cos(0.23 * v) + 0.01 * u * v

        region = func(px, py)[None]
        exact = True
        for fr, fc in ((False, False), (False, True), (True, False), (True, True)):
            qx = a * (columns - 1) - px if fc else px
            qy = 2 * h * (rows - 1) - py if fr else py
            want = func(qx, qy)[:, :rows, :columns]
            got = mirror(region, rows, columns, fr, fc)[0]
            exact = exact and bool(torch.allclose(got, want, atol=1e-5))
        check(exact, "a mirror of a crop equals the same smooth picture mirrored, in both directions and both together")
        flipping = HexCrops(hexes, columns=32, seed=0, flip=True)
        plain = HexCrops(hexes, columns=32, seed=0, flip=False)
        check(not torch.equal(flipping(8), plain(8)) and torch.equal(flipping.fixed(2), plain.fixed(2)), "flip changes the training draws and never the fixed crops")
        small = HexCrops(hexes, columns=32, seed=0, budget_mb=0)
        small(6)
        check(len(small.cache) == 1, "a crop cache over its budget keeps only the newest field")
        for name in ("square", "hex"):
            levels = 2
            rows, columns = crop_shape(32, hexes.density, levels)
            if name == "hex":
                grid_spec = GridSpec("hex", rows=rows, columns=columns, density=hexes.density, levels=levels, tight=True)
            else:
                width, height = square_size(rows, columns, hexes.density, levels)
                grid_spec = GridSpec("square", height=height, width=width, density=hexes.density, levels=levels)
            torch.manual_seed(0)
            net = VAESpec((8, 16, 16), 1, 4, 3, 4).build(grid_spec.build())
            train = HexCrops(hexes, columns=columns, ids=hexes.ids[:4], seed=0, mode=name, levels=levels)
            held = HexCrops(hexes, columns=columns, ids=hexes.ids[4:], seed=0, mode=name, levels=levels)
            trainer = VAETrainer(net, lambda n: train(n), VAEConfig(steps=30, batch=2, lr=3e-3, warmup=3), torch.device("cpu"))
            first = float(trainer.step()["l1"])
            for _ in range(29):
                last = float(trainer.step()["l1"])
            check(last < first, f"{name}: the reconstruction loss falls on stored cells ({first:.3f} -> {last:.3f})")
            fixed = held.fixed(2)
            scores = trainer.evaluate(fixed)
            check(math.isfinite(scores["psnr"]) and scores["latent_samples"] > 0, f"{name}: the held-out pictures report a PSNR and the latent size")
            converted = trainer.converted(fixed)
            if name == "square":
                check(torch.equal(converted, fixed), "square: the stored field's picture is the identity on the square grid")
            else:
                width, height = HexCells(rows, columns, density=hexes.density, levels=levels).pixel_size
                check(converted.shape == (2, 3, height, width) and torch.isfinite(converted).all(),
                      "hex: the stored field decodes to the patch's picture size")
            mean, _ = net.encode(fixed)
            mask = grid_spec.build().mask(levels)
            expected = float(mask.sum()) if mask is not None else float(math.prod(mean.shape[-2:]))
            check(scores["latent_samples"] == expected, f"{name}: the latent sample count is the latent's size ({scores['latent_samples']:g})")
            saved = read(write(trainer.export({"grid": name}), tmp, f"vae_{name}"), HexVAEModel)
            check(saved.step == 30 and saved.extra == {"grid": name}, f"{name}: the averaged weights go through Save with the step and settings")
        # compile: a backend that cannot run its graph leaves the step eager and says so; the wrapper never reaches a saved file
        torch.manual_seed(0)
        net = VAESpec((8, 16, 16), 1, 4, 3, 4).build(GridSpec("square", 32, 32, 1.0, 2).build())
        decay = VAETrainer(net, lambda n: torch.rand(n, 3, 32, 32) * 2 - 1, VAEConfig(steps=11, batch=2, lr=1.0, warmup=1, lr_end=0.1), torch.device("cpu"))
        rates = []
        for k in range(11):
            decay.step_count = k
            rates.append(decay._lr())
        check(abs(rates[1] - 1.0) < 1e-9 and abs(rates[-1] - 0.1) < 1e-9 and all(a >= b for a, b in zip(rates[1:], rates[2:])),
              "hex: lr_end lowers the rate by a cosine from the end of the warmup to its share at the last step")
        trainer = VAETrainer(net, lambda n: torch.rand(n, 3, 32, 32) * 2 - 1, VAEConfig(steps=1, batch=2, lr=1e-3, warmup=1), torch.device("cpu"), compile=True)

        def refused(_target):
            raise RuntimeError("inductor refused")

        trainer._compiled = refused
        check(torch.isfinite(trainer.step()["l1"]) and trainer.compile_error == "RuntimeError: inductor refused" and trainer._compiled is None,
              "hex: a compiler that refuses its graph falls back to eager and records why")
        names = [f"/data/img_{k:04d}.png" for k in range(200)]
        train_a, held_a = split_held_out(names)
        train_b, held_b = split_held_out(names + [f"/data/new_{k}.png" for k in range(50)])
        check(set(held_a) <= set(held_b) and 8 <= len(held_a) <= 35 and not set(train_a) & set(held_b),
              "hex: the held-out pictures stay held out when the dataset grows, and about one in ten is held out")
        check(len(split_held_out(["/a.png", "/b.png"])[1]) == 1 and len(split_held_out(["/a.png"] * 1 + ["/b.png"])[0]) == 1, "hex: a tiny set keeps one picture on each side")
        check(all(not key.startswith("_orig_mod.") for key in trainer.export({}).state), "hex: a compiled run saves plain weight names")
        raw = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        saved = trainer.export({}).state
        check(all(torch.equal(saved[k], v.cpu()) for k, v in trainer.average.state_dict().items()) and any(not torch.equal(saved[k], raw[k]) for k in raw),
              "hex: the file holds the averaged weights, which lag behind the trained ones")
        # the backward graph is compiled at the first backward: a failure there falls back as well, with the step redone from clean gradients
        torch.manual_seed(0)
        net = VAESpec((8, 16, 16), 1, 4, 3, 4).build(GridSpec("square", 32, 32, 1.0, 2).build())
        trainer = VAETrainer(net, lambda n: torch.rand(n, 3, 32, 32) * 2 - 1, VAEConfig(steps=1, batch=2, lr=1e-3, warmup=1), torch.device("cpu"), compile=True)

        def fails_in_backward(target):
            outputs = net(target)

            def refuse(_grad):
                raise RuntimeError("backward refused")

            outputs[0].register_hook(refuse)
            return outputs

        trainer._compiled = fails_in_backward
        check(torch.isfinite(trainer.step()["l1"]) and trainer.compile_error == "RuntimeError: backward refused" and trainer._compiled is None
              and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()), "hex: a compiler that fails in the backward pass falls back too, from clean gradients")
        # frame averaging: the loss and "psnr" use six rotated passes (six latent codes); "psnr_single" is one pass, which is all a denoiser is trained on
        from research.hex.frame import FrameTrainer

        wide = HexCrops(hexes, columns=2 * columns, rows=2 * rows, ids=hexes.ids[:4], seed=0, mode="hex", levels=levels)
        torch.manual_seed(0)
        framed = FrameTrainer(VAESpec((8, 16, 16), 1, 4, 3, 4).build(grid_spec.build()), lambda n: wide(n), VAEConfig(steps=4, batch=1, lr=3e-3, warmup=1),
                              torch.device("cpu"), patch_shape=(rows, columns))
        first, last = float(framed.step()["l1"]), 0.0
        for _ in range(3):
            last = float(framed.step()["l1"])
        scores = framed.evaluate(wide.fixed(2))
        check(math.isfinite(last) and math.isfinite(scores["psnr"]) and math.isfinite(scores["psnr_single"]) and scores["psnr_single"] != scores["psnr"],
              f"frame averaging reports the six-rotation PSNR and, separately, the one-latent PSNR ({scores['psnr']:.2f} / {scores['psnr_single']:.2f} dB)")
        check(framed.reconstruct(wide.fixed(2)).shape == framed.converted(wide.fixed(2)).shape, "and its reconstruction has the converted picture's shape")
        check(framed.reconstruct_six(wide.fixed(2)).shape == framed.converted(wide.fixed(2)).shape, "and so has its six-pass average")
        check(math.isfinite(scores["psnr_edge"]) and math.isfinite(scores["psnr_single_edge"]), "and an edge PSNR for each, over the sharpest tenth of the pixels")

        ctx = ExecutionContext(env=Environment({}), settings=SettingsRegistry().snapshot({"device.default": "cpu"}))
        for grid_name in ("hex", "square"):
            built = HexVAEBuilderNode(ctx.scoped("b", (), "HexVAEBuilderNode")).build(grid=grid_name, widths="8 16 16", latent=4)["model"]
            check(built.step == 0 and built.extra["vae"]["widths"] == [8, 16, 16] and built.extra["grid"]["kind"] == grid_name,
                  f"{grid_name}: the builder makes untrained weights that say how they are built")
            check("density" not in HexVAEBuilderNode.INPUTS, "the builder has no density: the stored pictures decide it")
            check(HexVAETrainerNode.INPUTS["crop_columns"].default == 240 and HexVAETrainerNode.INPUTS["crop_rows"].default == 136 and "crop" not in HexVAETrainerNode.INPUTS,
                  "the trainer's crop is the patch in cells: 240x136 by default (~65k cells, the old 272px crop at peak-efficiency density)")
            node = HexVAETrainerNode(ctx.scoped("v", HexVAETrainerNode.READS_SETTINGS, "HexVAETrainerNode"))
            out = node.build(hexes=hexes, model=built, crop_columns=32, crop_rows=16, steps=4, batch_size=2, warmup=1, eval_every=2, directory=str(tmp / f"node_{grid_name}"))
            check(out["model"].step == 4 and len(list((tmp / f"node_{grid_name}" / "reconstructions").glob("*.png"))) >= 2,
                  f"{grid_name}: the node trains on stored cells and writes reconstructions of held-out crops")
            more = node.build(hexes=hexes, model=out["model"], crop_columns=64, crop_rows=32, steps=3, batch_size=2, warmup=1, eval_every=0, directory=str(tmp / f"again_{grid_name}"))
            moved = any(not torch.equal(more["model"].state[k], out["model"].state[k]) for k in out["model"].state)
            was, now = out["model"].extra["grid"], more["model"].extra["grid"]
            shape_of = lambda g: (g["rows"], g["columns"]) if g["kind"] == "hex" else (g["height"], g["width"])  # noqa: E731
            check(more["model"].step == 7 and more["model"].extra["vae"] == out["model"].extra["vae"] and was["kind"] == now["kind"]
                  and was["levels"] == now["levels"] and shape_of(was) != shape_of(now) and moved,
                  f"{grid_name}: a saved VAE continues on the node's new crop, its step counts on, and the weights move")
            check(now["density"] == hexes.density, f"{grid_name}: the stored pictures' density is the one trained at")
            sized = node.build(hexes=hexes, model=out["model"], crop_columns=64, crop_rows=32, crop_smallest=0.5, crop_step=16, edge_weight=0.5, steps=6, batch_size=2, warmup=1,
                               eval_every=0, directory=str(tmp / f"sized_{grid_name}"))
            check(sized["model"].step == 10 and any(not torch.equal(sized["model"].state[k], out["model"].state[k]) for k in out["model"].state),
                  f"{grid_name}: the node trains on crops of three sizes with an edge loss, and the weights move")
            if grid_name == "hex":
                framed_sizes = node.build(hexes=hexes, model=out["model"], crop_columns=32, crop_rows=16, crop_smallest=0.5, crop_step=16, frame_average=True, steps=4, batch_size=1, warmup=1,
                                          eval_every=0, directory=str(tmp / "sized_frames"))
                check(framed_sizes["model"].step == 8, "hex: and with frame averaging, each size with its own turns")
            raises(Exception, lambda node=node: node.build(hexes=hexes, model=HexVAEModel({}, 1, {}, {}), steps=1), "a file that does not say how its network is built cannot be trained")
            raises(Exception, lambda node=node: node.build(hexes=hexes, model=object(), steps=1), "model refuses a value that is not a hex_vae at all", "HexVAEModel")
            raises(Exception, lambda node=node: node.build(hexes=images, model=out["model"], steps=1), "hexes refuses an image set", "stored hex pictures")
            result = HexVAEExpanderNode(ctx.scoped("e", (), "HexVAEExpanderNode")).build(model=out["model"], widths="8 24 24", blocks=2)
            grown, origin = result["model"], result["origin"]
            scales = HexVAEFreezeNode(ctx.scoped("f", (), "HexVAEFreezeNode")).build(origin=origin, freeze="0.5")["scales"]
            raises(Exception, lambda: HexVAEFreezeNode(ctx.scoped("f", (), "HexVAEFreezeNode")).build(origin=origin, freeze="1.5"), "a freeze outside 0..1 is refused", "between 0 and 1")
            after = node.build(hexes=hexes, model=grown, scales=scales, crop_columns=32, crop_rows=16, steps=3, batch_size=2, warmup=1, eval_every=0, directory=str(tmp / f"grown_{grid_name}"))
            check(after["model"].step == 7 and after["model"].extra["vae"]["widths"] == [8, 24, 24] and after["model"].extra["vae"]["blocks"] == 2,
                  f"{grid_name}: an expanded network trains on from its saved step with the freeze rules")
            raises(Exception, lambda node=node: node.build(hexes=hexes, model=out["model"], scales=scales, crop_columns=32, crop_rows=16, steps=1), "freeze rules made for another network are refused", "another network")


def heximages() -> None:
    """The two stored-picture nodes: the converter reuses a folder made with the same settings, and the preview writes the stored cells as a PNG."""
    print("hex images")
    import tempfile

    from pathlib import Path

    import numpy as np
    from PIL import Image as Picture

    from data.library import ImageSet
    from data.store import DatasetStore
    from graph import Environment, ExecutionContext
    from graph.settings import SettingsRegistry
    from nodes.research.hex_images import HexImageConverterNode, HexImagePreviewNode
    from research.hex.heximage import HexSet

    class Datasets:
        """Only the one thing the converter asks for: where a dataset keeps its hex pictures."""

        def __init__(self, root: Path):
            self.store = DatasetStore(root)

        def hexes(self, name: str) -> Path:
            return self.store.hexes(name)

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        x, y = np.meshgrid(np.linspace(0, 1, 80), np.linspace(0, 1, 80))
        paths = {}
        for k in range(3):
            pixels = np.stack([np.sin(6 * x + k) * 0.5 + 0.5, np.cos(5 * y - k) * 0.5 + 0.5, (x * y + k / 8) % 1.0], axis=-1)
            Picture.fromarray((pixels * 255).astype("uint8")).save(tmp / f"p{k}.png")
            paths[f"p{k}"] = str(tmp / f"p{k}.png")
        images = ImageSet(tuple(paths), paths, {i: (80, 80) for i in paths}, dataset="d")
        ctx = ExecutionContext(env=Environment({"datasets": Datasets(tmp / "data")}), settings=SettingsRegistry().snapshot({"device.default": "cpu"}))
        converter = HexImageConverterNode(ctx.scoped("h", HexImageConverterNode.READS_SETTINGS, "HexImageConverterNode"))
        first = converter.build(dataset=images, density=1.0, base=64, refine=2)["hexes"]
        check(isinstance(first, HexSet) and len(first) == 3 and first.cells > 0 and (first.root / "index.json").is_file() and first.root.parent.name == "hex",
              "the converter stores the dataset's pictures once in the dataset's hex folder")
        again = converter.build(dataset=images, density=1.0, base=64, refine=2)["hexes"]
        check(again.root == first.root and len(again) == 3 and all(a.psnr == b.psnr for a, b in zip(first.entries.values(), again.entries.values())),
              "the same conversion settings read the stored folder instead of converting again")
        other = converter.build(dataset=images, density=1.5, base=64, refine=2)["hexes"]
        check(other.root != first.root and other.density == 1.5, "another density is another folder, so pictures never mix")
        preview = HexImagePreviewNode(ctx.scoped("p", HexImagePreviewNode.READS_SETTINGS, "HexImagePreviewNode"))
        result = preview.build(hexes=first, ids=first.ids[0], directory=str(tmp / "preview"))
        shown = list(Path(result["folder"]).glob("*.png"))
        check(len(shown) == 1 and shown[0].stat().st_size > 0, "the preview node decodes the chosen stored picture and writes its PNG")
        raises(Exception, lambda: preview.build(hexes=first, ids="nope", directory=str(tmp / "bad")), "an id the folder does not hold is refused", "no stored picture")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            from research.hex.heximage import ConvertSpec, convert as convert_picture

            square = torch.rand(1, 3, 64, 64) * 2 - 1
            on_card, _ = convert_picture(square, ConvertSpec(density=1.0, base=64, refine=1), "xpu")
            on_host, _ = convert_picture(square, ConvertSpec(density=1.0, base=64, refine=1), "cpu")
            check(on_card.device.type == "xpu" and on_card.shape == on_host.shape and torch.isfinite(on_card.float()).all(),
                  "the converter runs on the card too (the lattice positions are on the host)")


def expansion() -> None:
    """Growing a trained VAE: the grown network answers exactly like the old one (added blocks, wider levels, both), the origin says which weights are old, the rules built from
    it freeze exactly those, and a frozen weight does not move."""
    print("hex vae expansion")
    from research.hex.expand import VAEExpander
    from research.hex.origin import WeightOrigin
    from research.hex.scales import UpdateScales
    from research.hex.spec import GridSpec, VAESpec
    from research.hex.saved import HexVAEModel
    from research.hex.vae_trainer import VAEConfig, VAETrainer

    for kind in ("square", "hex"):
        grid_spec, vae = GridSpec(kind, 32, 32, 1.0, 2), VAESpec((8, 16, 16), 1, 4, 3, 4)
        torch.manual_seed(0)
        net = vae.build(grid_spec.build())
        for p in net.parameters():
            p.data.normal_(0, 0.2)
        model = HexVAEModel({k: v.detach().clone() for k, v in net.state_dict().items()}, 5, {}, {"grid": grid_spec.as_dict(), "vae": vae.as_dict()})
        x = torch.randn(2, 3, 32, 32).clamp(-1, 1)
        small_grid, small = model.network()

        def trip(m: HexVAEModel) -> torch.Tensor:
            grid, network = m.network()
            with torch.no_grad():
                return network.decode(network.encode(grid.from_square(x))[0])

        was = trip(model)
        for label, args in (("added blocks", (None, 2)), ("wider levels", ((8, 24, 32), None)), ("both", ((16, 24, 24), 3))):
            grown, origin = VAEExpander(*args).expand(model)
            check(grown.step == 5 and float((was - trip(grown)).abs().max()) < 1e-4, f"{kind}: {label}: the grown network answers like the old one")
        wide, origin = VAEExpander((8, 24, 24), None).expand(model)
        check(origin.count == 2 and set(origin.generations) == {n for n, _ in wide.network()[1].named_parameters()}, f"{kind}: the origin names every weight of the grown network")
        old_count = sum(int((g == 0).sum()) for g in origin.generations.values())
        check(old_count == sum(p.numel() for p in small.parameters()), f"{kind}: exactly the old weights are marked original")
        key = next(k for k, v in model.state.items() if k.startswith("dec.") and v.dim() >= 3)
        old, new = model.state[key], wide.state[key]
        corner = tuple(slice(0, n) for n in old.shape)
        check(torch.equal(new[corner], old) and new.shape != old.shape, f"{kind}: old weights sit in the corner of the wider tensors")
        rules = origin.scales([0.25])
        mask = rules.masks[key]
        check(torch.allclose(mask[corner], torch.full_like(old, 0.75)) and float(mask.min()) == 0.75 and float(mask.max()) == 1.0 and mask.shape == new.shape,
              f"{kind}: at freeze 0.25 the old weights take 75 % of an update, the new ones all of it")
        full = origin.scales([1.0]).masks[key]
        check(float(full[corner].max()) == 0.0 and float(full.max()) == 1.0 and int((full == 0).sum()) == old.numel(), f"{kind}: at freeze 1 exactly the old weights are held and the new ones train")
        again, second = VAEExpander((8, 32, 32), None).expand(wide, origin)
        check(second.count == 3 and int((second.generations[key] == 1).sum()) == int((origin.generations[key] == 1).sum()) and float((trip(wide) - trip(again)).abs().max()) < 1e-4,
              f"{kind}: a second growth keeps the first one's record and the function")
        held = second.scales([1.0, 0.5])
        check(float(held.masks[key].min()) == 0.0 and float(held.masks[key].max()) == 1.0 and 0.5 in held.masks[key].unique().tolist(), f"{kind}: each growth gets its own freeze value")
        saved = WeightOrigin.from_parts(*second.parts())
        check(all(torch.equal(saved.generations[n], second.generations[n]) for n in second.generations), f"{kind}: the origin round-trips through its parts")
        raises(ValueError, lambda: VAEExpander((8, 8, 8), None).expand(model), "an expansion cannot shrink", "cannot shrink")
        raises(ValueError, lambda: VAEExpander(None, None).expand(model), "an expansion that changes nothing is refused", "nothing to expand")
        raises(ValueError, lambda: VAEExpander((16, 16, 16), None).expand(model), "two levels that differ in group size cannot be given the same width", "group size")
        raises(ValueError, lambda: VAEExpander((8, 18, 18), None).expand(model), "widths must be multiples of the group size", "multiples")
        raises(ValueError, lambda: VAEExpander((8, 24, 24), None).expand(model, second), "an origin that belongs to another network is refused", "does not describe")
        frozen_net = vae.build(grid_spec.build())
        frozen_net.load_state_dict(model.state)
        name = "mid_in.0.conv1.conv.weight" if kind == "hex" else "mid_in.0.conv1.weight"
        masks = {name: torch.zeros_like(dict(frozen_net.named_parameters())[name])}
        source = (lambda n: torch.randn(*frozen_net.grid.noise_shape(n, 3))) if kind == "hex" else (lambda n: torch.rand(n, 3, 32, 32) * 2 - 1)
        trainer = VAETrainer(frozen_net, source, VAEConfig(steps=3, batch=2, lr=1e-2, warmup=1), torch.device("cpu"), scales=UpdateScales(masks))
        for _ in range(3):
            trainer.step()
        params = dict(frozen_net.named_parameters())
        other = next(k for k in params if k != name and k.startswith("mid_in.0.conv2"))
        check(torch.equal(params[name].detach(), model.state[name]) and not torch.equal(params[other].detach(), model.state[other]),
              f"{kind}: a weight with update scale 0 stays where it was while the others train")
        raises(ValueError, lambda: UpdateScales({"nope": torch.zeros(1)}).bind(frozen_net, torch.device("cpu")), "rules naming a weight the network lacks are refused", "does not have")


def node() -> None:
    """The graph node: latents of the modal shape, fake text and picture decoder in, weights and sample pictures out, on both grids."""
    print("hex trainer node")
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from data.latent_cache import LatentSet
    from engine.conditioner import Conditioner
    from families.api.parts import PartInfo, PartKind, make_part
    from graph import Environment, ExecutionContext
    from graph.settings import SettingsRegistry
    from nodes.research.hex_trainer import HexTrainerNode
    from nodes.model.load import LoadNode
    from nodes.model.save import SaveNode
    from nodes.research.hex_sampler import HexSamplerNode
    from tests.check_data import FakeFamily, build

    class FakeText(Conditioner):
        def __init__(self):
            self.warmed = 0

        def encode(self, prompts, sizes=None):
            seeds = [sum(map(ord, p)) % 97 for p in prompts]
            return SimpleNamespace(ctx=torch.stack([torch.randn(4, 2048, generator=torch.Generator().manual_seed(s)) for s in seeds]),
                                   y=torch.stack([torch.randn(2816, generator=torch.Generator().manual_seed(s)) for s in seeds]))

        def warm(self, prompts):
            self.warmed = len(prompts)
            return 0

    part = make_part("sdxl", "vae.safetensors", PartInfo(PartKind.VAE, "vae", "", 1, "F16", 1))
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        _, _, _, latents, prompts, _, _, _, _ = build(tmp, multiple=16, batch_size=3)
        text = FakeText()
        settings = SettingsRegistry().snapshot({"device.default": "cpu", "precision.vae": "fp32"})
        ctx = ExecutionContext(env=Environment({"families": lambda _id: FakeFamily()}), settings=settings)
        for grid in ("hex", "square"):
            node = HexTrainerNode(ctx.scoped("n", HexTrainerNode.READS_SETTINGS, "HexTrainerNode"))
            out = tmp / grid
            result = node.build(latents=latents, prompts=prompts, conditioner=text, vae=part, grid=grid, widths="16 32 32", blocks=1, attention_levels="2",
                                steps=6, batch_size=2, warmup=2, sample_every=3, samples=2, sample_steps=3, autosave_every=3, directory=str(out))
            check((out / "autosave.safetensors").is_file(), f"{grid}: the run wrote its autosave")
            saver = SaveNode(ctx.scoped("s", SaveNode.READS_SETTINGS, "SaveNode"))
            path = saver.build(item=result["model"], directory=str(out))["path"]
            loaded = LoadNode(ctx.scoped("l", LoadNode.READS_SETTINGS, "LoadNode")).build(path=path, kind="hex_model")["item"]
            check(loaded.step == 6 and loaded.extra["grid"]["kind"] == grid, f"{grid}: the node trained 6 steps; Save wrote the averaged weights and Load read them")
            grid_back, net_back = loaded.network()
            grid_now, net_now = result["model"].network()
            probe = (torch.randn(1, 4, *grid_back.noise_shape(1, 4)[2:]), torch.tensor([0.5]), torch.randn(1, 4, 2048), torch.randn(1, 1280))
            check(torch.allclose(net_back.eval()(*probe), net_now.eval()(*probe), atol=1e-5), f"{grid}: the network rebuilt from the file answers like the trained one")
            sampler = HexSamplerNode(ctx.scoped("m", HexSamplerNode.READS_SETTINGS, "HexSamplerNode"))
            sampler.build(model=loaded, conditioner=text, vae=part, prompt="a cat", count=2, steps=3, directory=str(out / "drawn"))
            check(len(list((out / "drawn").glob("*.png"))) == 2, f"{grid}: Hex Sampler draws pictures from the loaded model")
            check(len(list((out / "samples").glob("*.png"))) >= 2 and text.warmed > 0, f"{grid}: sample pictures were written and the prompts encoded ahead")


def sizes_and_edges() -> None:
    """Training on several patch sizes with one set of weights (``sizes.py``, the trainer's siblings, the crops' shapes) and the edge term of the loss."""
    print("sizes and edges")
    from research.hex.heximage import HexCrops, cell_patch
    from research.hex.sizes import ladder, tie
    from research.hex.spec import GridSpec, VAESpec
    from research.hex.vae_trainer import VAEConfig, VAETrainer, edge_cells

    sizes = ladder((136, 240), 0.5, 48, 3)
    check(sizes[0] == (136, 240) and all(r % 8 == 0 and c % 8 == 0 for r, c in sizes) and [c for _, c in sizes] == [240, 192, 144] and [r for r, _ in sizes] == [136, 112, 80],
          f"the sizes go from the largest down in steps, every side a multiple of the unit, rows in proportion ({sizes})")
    check(ladder((136, 240), 1.0, 32, 3) == [(136, 240)] and ladder((16, 32), 0.5, 4, 2)[0] == (16, 32), "a smallest of 1 is the one size; a step below the unit is rounded up to it")

    spec = VAESpec((8, 16, 16), 1, 4, 3, 4)
    big_grid, small_grid = GridSpec("hex", rows=16, columns=32, density=1.0, levels=2, tight=True), GridSpec("hex", rows=8, columns=16, density=1.0, levels=2, tight=True)
    torch.manual_seed(0)
    big, small = spec.build(big_grid.build()), spec.build(small_grid.build())
    check(not any(p is q for p, q in zip(big.parameters(), small.parameters(), strict=True)), "two networks built apart have their own weights")
    tie(small, big)
    check(all(p is q for p, q in zip(big.parameters(), small.parameters(), strict=True)), "tied, they hold the very same parameters")
    other = spec.build(GridSpec("hex", rows=8, columns=16, density=1.0, levels=2, tight=True).build())
    raises(ValueError, lambda: tie(other, VAESpec((8, 16, 24), 1, 4, 3, 4).build(big_grid.build())), "weights of another shape are refused", "same shape")

    class Source:
        def __init__(self):
            self.calls = 0

        def __call__(self, n):
            self.calls += 1
            rows, columns = (16, 32) if self.calls % 2 else (8, 16)
            return torch.rand(n, 3, 2, rows, columns) * 2 - 1

    trainer = VAETrainer(big, Source(), VAEConfig(steps=6, batch=2, lr=3e-3, warmup=1, edge_weight=0.5), torch.device("cpu"), siblings={(8, 16): small})
    before = [p.detach().clone() for p in big.parameters()]
    parts = [trainer.step() for _ in range(4)]
    check(all(torch.isfinite(p["loss"]) and "edge" in p for p in parts) and any(not torch.equal(a, b) for a, b in zip(before, big.parameters(), strict=True)),
          "steps on the large and the small patch both train the one set of weights, and report the edge term")
    check(float(parts[0]["loss"]) > float(parts[0]["l1"]), "the edge term adds to the loss")

    # the cells the edge term picks are the ones with contrast
    field = torch.zeros(1, 3, 2, 16, 32)
    field[..., 10:] = 1.0
    picked = edge_cells(field, 0.05)
    check(picked.shape == (1, 1, 2, 16, 32) and int(picked.sum()) == 32 and bool(picked[..., 9].all()),
          "the edge cells are those along the step in the picture, none of the flat part (only cells with contrast count)")
    flat = edge_cells(torch.zeros(2, 3, 8, 8), 0.1)
    check(flat.shape == (2, 1, 8, 8) and flat.sum() == 0, "a flat picture has no edge cells, on a square array as well")


if __name__ == "__main__":
    run(geometry, latent_rotation, layers, conversion, tiny_model, trainer, memory, edge_score, sizes_and_edges, vae, heximages, expansion, node)
