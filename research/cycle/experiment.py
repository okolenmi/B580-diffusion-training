"""Runs the three questions of docs/research/connection-quality.md on the toy denoiser: python -m research.cycle.experiment"""

from __future__ import annotations

import copy
import sys

import torch

from .toy import Denoiser, Source

SIGMA = 0.8


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def auc(positive: torch.Tensor, negative: torch.Tensor) -> float:
    """Chance that a random 'positive' score is higher than a random 'negative' one."""
    return float((positive[:, None] > negative[None, :]).float().mean() + 0.5 * (positive[:, None] == negative[None, :]).float().mean())


class Run:
    def __init__(self, seed: int, beta: float = 0.0, decay: float = 0.0, uniform: bool = False, steps: int = 3000, batch: int = 256):
        self.source, self.seed = Source(seed=0), seed
        torch.manual_seed(seed)
        self.net = Denoiser()
        self.g = torch.Generator().manual_seed(seed + 100)
        self.beta, self.decay, self.uniform, self.steps, self.batch = beta, decay, uniform, steps, batch

    def train(self) -> "Run":
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        for step in range(self.steps):
            x = self.source.clean(self.batch, self.g)
            kept: list = []
            out = self.net(self.source.noisy(x, SIGMA, self.g), kept)
            loss = (out - x).pow(2).mean()
            if self.beta:
                loss = loss + self.beta * sum(c.loss(h) for c, h in zip(self.net.checks(), kept))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if self.decay:
                with torch.no_grad():
                    for check, h, layer in zip(self.net.checks(), kept, self.net.layers):
                        e = torch.ones(layer.weight.shape[0]) if self.uniform else check.unit_error(h.detach()).abs().mean(0)
                        layer.weight.mul_(1 - self.decay * (e / (e.mean() + 1e-8))[:, None])
        return self

    def error(self, sigma: float, n: int = 4096, g: int = 7) -> float:
        gen = torch.Generator().manual_seed(g)
        x = self.source.clean(n, gen)
        with torch.no_grad():
            return float((self.net(self.source.noisy(x, sigma, gen)) - x).pow(2).mean())


def detector(run: Run) -> None:
    """Does the layers' round trip tell structured input from noise of the same size?"""
    gen = torch.Generator().manual_seed(11)
    x = run.source.clean(2048, gen)
    noise = torch.randn(x.shape, generator=gen)
    noise = noise * (x.norm(dim=1, keepdim=True) / noise.norm(dim=1, keepdim=True))
    print("1. structured input against noise of the same norm: chance that noise has the larger round-trip error (1 = the idea's detector works; 0.5 = none; below 0.5 = reversed)")
    for name, batch in (("clean structured", x), ("structured + noise (training input)", run.source.noisy(x, SIGMA, gen))):
        for per_sample in (False, True):
            scores = []
            for label, data in (("structured", batch), ("noise", noise)):
                kept: list = []
                with torch.no_grad():
                    run.net(data, kept)
                    scores.append([c.unit_error(h, per_sample).pow(2).mean(1).sqrt() for c, h in zip(run.net.checks(), kept)])
            row = "  ".join(f"layer {k}: {auc(scores[1][k], scores[0][k]):.2f}" for k in range(3))
            print(f"   {name:36s} {'per-sample' if per_sample else 'per-batch ':10s} {row}")


def importance(run: Run) -> None:
    """Does the error say which units and connections the output can do without?"""
    gen = torch.Generator().manual_seed(13)
    x = run.source.clean(2048, gen)
    y = run.source.noisy(x, SIGMA, gen)
    net = run.net

    def loss() -> float:
        with torch.no_grad():
            return float((net(y) - x).pow(2).mean())

    base = loss()
    print("2. does the cycle error predict what removing a part costs? (Spearman; the idea expects NEGATIVE: high error = can be weakened)")
    kept: list = []
    with torch.no_grad():
        net(y, kept)
    for k in (0, 1):
        layer, check = net.layers[k], net.checks()[k]
        unit_error = check.unit_error(kept[k]).abs().mean(0)
        relative = check.unit_error(kept[k], True).abs().mean(0)
        unit_out = check.forward(kept[k]).abs().mean(0)
        cost = torch.zeros(len(unit_error))
        for i in range(len(unit_error)):
            w, b = layer.weight[i].clone(), layer.bias[i].clone()
            with torch.no_grad():
                layer.weight[i], layer.bias[i] = 0, 0
            cost[i] = loss() - base
            with torch.no_grad():
                layer.weight[i], layer.bias[i] = w, b
        print(f"   layer {k} units: error {spearman(unit_error, cost):+.2f}   error relative to the sample's output {spearman(relative, cost):+.2f}   activity {spearman(unit_out, cost):+.2f}   weight norm {spearman(layer.weight.norm(dim=1), cost):+.2f}")
        # connections: the gradient of the round-trip loss on each weight is the idea's blame
        layer.weight.grad = None
        check.loss(kept[k]).backward()
        blame = layer.weight.grad.abs().flatten()
        pick = torch.randperm(layer.weight.numel(), generator=gen)[:600]
        magnitude = layer.weight.detach().abs().flatten()
        contribution = (layer.weight.detach().abs() * kept[k].abs().mean(0)[None, :]).flatten()
        cost = torch.zeros(len(pick))
        for n, idx in enumerate(pick.tolist()):
            i, j = divmod(idx, layer.weight.shape[1])
            w = layer.weight[i, j].item()
            with torch.no_grad():
                layer.weight[i, j] = 0
            cost[n] = loss() - base
            with torch.no_grad():
                layer.weight[i, j] = w
        print(f"   layer {k} connections: blame {spearman(blame[pick], cost):+.2f}   magnitude {spearman(magnitude[pick], cost):+.2f}   |w|*activity {spearman(contribution[pick], cost):+.2f}")
        layer.weight.grad = None


def pruning(run: Run) -> None:
    """Take away a share of the connections by a rule and see what the loss does."""
    gen = torch.Generator().manual_seed(17)
    x = run.source.clean(2048, gen)
    y = run.source.noisy(x, SIGMA, gen)
    kept: list = []
    with torch.no_grad():
        run.net(y, kept)
    scores: dict[str, list] = {n: [] for n in ("random", "magnitude", "|w|*activity", "round-trip blame low", "round-trip blame high")}
    for k in range(3):
        layer, check = run.net.layers[k], run.net.checks()[k]
        layer.weight.grad = None
        check.loss(kept[k]).backward()
        blame = layer.weight.grad.abs().clone()
        layer.weight.grad = None
        w = layer.weight.detach().abs()
        scores["random"].append(torch.rand(w.shape, generator=gen))
        scores["magnitude"].append(w)
        scores["|w|*activity"].append(w * kept[k].abs().mean(0)[None, :])
        scores["round-trip blame low"].append(-blame)
        scores["round-trip blame high"].append(blame)
    print("3. connections removed by a rule (lowest score first), loss relative to the full net")
    full = float((run.net(y) - x).pow(2).mean().detach())
    for share in (0.3, 0.6):
        row = []
        for name, per_layer in scores.items():
            net = copy.deepcopy(run.net)
            for layer, s in zip(net.layers, per_layer):
                cut = s.flatten().argsort()[: int(share * s.numel())]
                layer.weight.data.view(-1)[cut] = 0
            with torch.no_grad():
                row.append(f"{name} {float((net(y) - x).pow(2).mean()) / full:.2f}")
        print(f"   {int(share * 100)}%: " + "; ".join(row))


def training() -> None:
    """Does the round trip as an extra loss, or as a decay of the weights of units that fail it, give a better denoiser at the same steps?"""
    print("4. training, same data and steps, 4 seeds: mean squared error on new data at the training noise (0.8), at more noise (1.4) and a little (0.3)")
    for name, kw in (("plain", {}), ("round-trip loss 0.001", {"beta": 1e-3}), ("round-trip loss 0.01", {"beta": 1e-2}), ("round-trip loss 0.1", {"beta": 0.1}), ("decay by unit error 1e-3", {"decay": 1e-3}), ("decay by unit error 1e-2", {"decay": 1e-2}), ("same decay for all units 1e-2", {"decay": 1e-2, "uniform": True})):
        runs = [Run(s, **kw).train() for s in range(4)]
        errors = [[r.error(sg) for r in runs] for sg in (0.8, 1.4, 0.3)]
        print(f"   {name:26s} " + "   ".join(f"{sum(e) / 4:.4f} (±{(max(e) - min(e)) / 2:.4f})" for e in errors))


def main() -> None:
    run = Run(0).train()
    print(f"toy: 64-d points on a 6-d subspace, MLP 64-128-128-64, noise {SIGMA}; error of the trained net {run.error(SIGMA):.4f} (noise alone: {SIGMA ** 2:.2f})")
    detector(run)
    importance(run)
    pruning(run)
    if "--no-training" not in sys.argv:
        training()


if __name__ == "__main__":
    main()
