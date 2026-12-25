"""The second form of the cycle idea: a *learned* feedback path (a separate weight set from the forward ones, as cortical feedback is), a local prediction error at each layer and
what it can and cannot do. Run: python -m research.cycle.predictive"""

from __future__ import annotations

import sys

import torch
from torch import Tensor, nn

from .experiment import auc, spearman
from .toy import SIGMA, Denoiser, Source, ToyRun, unit_costs


class Feedback(nn.Module):
    """For every layer a decoder from its output back to its input, trained only by its own local loss (inputs and outputs are detached)."""

    def __init__(self, net: Denoiser):
        super().__init__()
        self.decoders = nn.ModuleList([nn.Linear(layer.out_features, layer.in_features) for layer in net.layers])

    def losses(self, ins: list[Tensor], outs: list[Tensor], detach: bool = True) -> list[Tensor]:
        result = []
        for d, h_in, h_out in zip(self.decoders, ins, outs, strict=True):
            h_in, h_out = (h_in.detach(), h_out.detach()) if detach else (h_in, h_out)
            result.append((d(h_out) - h_in.detach()).pow(2).mean() / (h_in.detach().pow(2).mean() + 1e-8))
        return result

    def input_error(self, ins: list[Tensor], outs: list[Tensor]) -> list[Tensor]:
        """Per sample: how badly the layer's output predicts the layer's input (relative to the input's size)."""
        return [(d(o) - i).pow(2).sum(1).sqrt() / (i.pow(2).sum(1).sqrt() + 1e-8) for d, i, o in zip(self.decoders, ins, outs, strict=True)]


def forward(net: Denoiser, y: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor]]:
    """The output with every layer's input and output."""
    ins: list[Tensor] = []
    out = net(y, ins)
    return out, ins, [*ins[1:], out]


class Run(ToyRun):
    """The learned feedback path, whose loss reaches the denoiser with ``beta``; ``train_size`` makes the clean points a fixed pool."""

    def __init__(self, seed: int, train_size: int | None, beta: float = 0.0, decay: float = 0.0, uniform: bool = False, steps: int = 2500, batch: int = 128, source_seed: int = 0):
        super().__init__(seed, steps, batch, beta, decay, uniform, source_seed)
        self.feedback = Feedback(self.net)
        self.pool = None if train_size is None else self.source.clean(train_size, torch.Generator().manual_seed(seed + 5))

    def draw(self) -> Tensor:
        if self.pool is None:
            return super().draw()
        return self.pool[torch.randint(0, len(self.pool), (self.batch,), generator=self.g)]

    def train(self) -> Run:
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        opt_f = torch.optim.Adam(self.feedback.parameters(), 1e-3)
        for _ in range(self.steps):
            x = self.draw()
            out, ins, outs = forward(self.net, self.source.noisy(x, SIGMA, self.g))
            task = (out - x).pow(2).mean()
            local = self.feedback.losses(ins, outs, detach=not self.beta)
            loss = task + (self.beta * sum(local) if self.beta else 0.0)
            opt.zero_grad()
            opt_f.zero_grad()
            (loss + (sum(local) if not self.beta else 0.0)).backward()
            opt.step()
            opt_f.step()
            if self.decay:
                for k, layer in enumerate(self.net.layers[:2]):
                    self.shrink(layer, lambda k=k, outs=outs: (self.feedback.decoders[k + 1](outs[k + 1].detach()) - outs[k].detach()).abs().mean(0))
        return self


def detector(run: Run) -> None:
    print("1. does the prediction error of the learned feedback tell the training kind of input from other input? (chance that the other input has the larger error; 0.5 = no)")
    gen = torch.Generator().manual_seed(11)
    x = run.source.clean(2048, gen)
    same = run.source.noisy(x, SIGMA, gen)
    cases = {"white noise of the same norm": torch.randn(x.shape, generator=gen), "other structure (a different subspace)": Source(seed=5).noisy(Source(seed=5).clean(2048, gen), SIGMA, gen)}
    cases["white noise of the same norm"] *= same.norm(dim=1, keepdim=True) / cases["white noise of the same norm"].norm(dim=1, keepdim=True)
    with torch.no_grad():
        base = run.feedback.input_error(*forward(run.net, same)[1:])
        for name, data in cases.items():
            other = run.feedback.input_error(*forward(run.net, data)[1:])
            print(f"   {name:42s} " + "  ".join(f"layer {k}: {auc(other[k], base[k]):.2f}" for k in range(3)))


def units(run: Run) -> None:
    print("2. per hidden unit: top-down prediction error (layer above predicts this layer) against the cost of removing the unit (Spearman; the idea expects NEGATIVE)")
    gen = torch.Generator().manual_seed(13)
    x = run.source.clean(2048, gen)
    y = run.source.noisy(x, SIGMA, gen)
    with torch.no_grad():
        out, ins, outs = forward(run.net, y)
        for k in (0, 1):
            layer = run.net.layers[k]
            error = (run.feedback.decoders[k + 1](outs[k + 1]) - outs[k]).abs().mean(0)
            rel = error / (outs[k].abs().mean(0) + 1e-8)
            cost = unit_costs(run.net, layer, y, x)
            print(f"   layer {k}: error {spearman(error, cost):+.2f}   relative to the unit's activity {spearman(rel, cost):+.2f}   activity {spearman(outs[k].abs().mean(0), cost):+.2f}")


def training(sizes: tuple, seeds: int) -> None:
    print("3. training, same steps; held-out error at the training noise (0.8) and more noise (1.4); mean of the seeds; the training set is a fixed pool of clean points")
    variants = (("plain", {}), ("feedback loss 0.01", {"beta": 0.01}), ("feedback loss 0.1", {"beta": 0.1}), ("decay by prediction error 1e-2", {"decay": 1e-2}), ("same decay for all 1e-2", {"decay": 1e-2, "uniform": True}))
    for size in sizes:
        print(f"   training points: {'unlimited' if size is None else size}")
        for name, kw in variants:
            runs = [Run(s, size, **kw).train() for s in range(seeds)]
            row = [[r.error(sg) for r in runs] for sg in (0.8, 1.4)]
            print(f"      {name:34s} " + "   ".join(f"{sum(e) / seeds:.4f} (±{(max(e) - min(e)) / 2:.4f})" for e in row))


if __name__ == "__main__":
    probe = Run(0, None).train()
    print(f"toy as before; held-out error {probe.error():.4f} (noise alone {SIGMA ** 2:.2f})")
    detector(probe)
    units(probe)
    if "--no-training" not in sys.argv:
        training((64, 512, None), 3)
