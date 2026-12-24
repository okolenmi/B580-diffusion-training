"""Plateau probe: where does one hex-VAE run stop improving, and is that overfitting or under-fitting?

Trains one network and every ``--every`` steps scores the same EMA weights on fixed crops of the
*training* pictures and of the held-out ones. The reading:

* train far above held-out (gap of several dB) and both flat: the net memorises 200 pictures, so more
  data, augmentation or regularisation are the levers; width and steps are not.
* train close to held-out and both still rising: under-trained, so steps, batch or learning rate.
* train close to held-out and both flat: capacity, so width/depth (or the latent, see latent_sweep.py).

Equal-compute comparisons are made by hand: ``--steps 12000 --batch 4`` costs the same trunk samples
as ``--steps 2000 --batch 24``.

    python scripts/plateau_probe.py [--grid hex|square] [--steps N] [--batch B] [--lr LR]
                                    [--widths 32 64 128 128] [--latent C] [--every N]

Needs the card and the stored hex folder of ``datasets/my_set``.
"""

import argparse
import time

import torch
from hexdata import HexData

from research.hex.pictures import CropsAhead
from research.hex.spec import VAESpec
from research.hex.vae_trainer import VAEConfig, VAETrainer

DEV = "xpu"


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--grid", choices=("hex", "square"), default="hex")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--widths", type=int, nargs=4, default=(32, 64, 128, 128))
    p.add_argument("--latent", type=int, default=4)
    p.add_argument("--every", type=int, default=500)
    return p.parse_args()


def main():
    args = parse()
    data = HexData(args.grid)
    print(f"{args.grid}: train {data.train_count} pictures, held {data.held_count}; {args}", flush=True)
    torch.manual_seed(0)
    net = VAESpec(tuple(args.widths), 1, args.latent, 3, 8).build(data.spec.build())
    params = sum(p.numel() for p in net.parameters())
    feed = CropsAhead(data.train, args.batch)
    config = VAEConfig(steps=args.steps, batch=args.batch, lr=args.lr, warmup=100, kl=1e-6, seed=0, ema=0.999, lr_end=0.2)
    trainer = VAETrainer(net, feed, config, torch.device(DEV), precision=torch.bfloat16)
    started = time.time()
    try:
        for step in range(args.steps):
            trainer.step()
            if (step + 1) % args.every == 0 or step + 1 == args.steps:
                train = trainer.evaluate(data.train_eval)["psnr"]
                held = trainer.evaluate(data.held_eval)["psnr"]
                print(f"step {step + 1}: train {train:.2f} held {held:.2f} gap {train - held:+.2f} dB ({time.time() - started:.0f}s)", flush=True)
    finally:
        feed.close()
    print(f"params {params / 1e6:.2f}M, trunk samples {args.steps * args.batch}", flush=True)


if __name__ == "__main__":
    main()
