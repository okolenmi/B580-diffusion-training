"""Training engine contract: a few real steps on a tiny SDXL-shaped UNet with adapters, through the real batcher.

    python -m tests.check_engine

Covers what must keep holding: only adapter weights train, one optimizer step per accumulation window, events
and stopping at step boundaries, fused and plain optimizers agreeing, loss weighting bounds, and the optimizer's
state offload and quantized-state round trips.
"""

from __future__ import annotations

import random
import contextlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

import zlib

import torch

from data.batcher import Batcher
from data.conditioning_cache import ConditioningCache
from data.images import SizePolicy
from data.latent_cache import LatentCache
from data.library import ImageLibrary
from data.noise import Noiser, RegionLadder
from data.prompts import PromptTable
from engine.conditioner import Conditioner
from engine.optim.algorithms import AdamW
from engine.optim.handle import FusedOptimizer, Optimizer, ParamGroup
from engine.step.loss_curve import LossCurve
from engine.step.balance import TimeBalance
from engine.step.graphed import GraphedCompute, GraphRefused
from engine.step.loss import Uniform
from engine.runtime.checkpointing import ActivationCheckpointer
from engine.step.schedule import Constant
from engine.step.warmup import Warmup
from engine.step.state import StepState
from engine.step.trainer import Trainer
from families.api.adapters import TrainableSelection
from families.general.ldm_unet.unet import UNetModel
from families.sdxl.conditioning import SDXLConditioning, TextEncoding
from families.sdxl.denoiser import SDXLDenoiser
from families.sdxl.family import FAMILY
from families.sdxl.latents import LATENTS
from diffusion.ddpm import DDPMObjective
from graph.events import StepFinished
from .check_data import FakeEncoder, make_images
from .check_sdxl import TINY_UNET
from .support import check, raises, run


class FakeKit:
    """Deterministic embeddings per prompt in the tiny UNet's widths."""

    split_roles = ("clip_l", "clip_g")  # as SDXL's kit, so a run with a caption chain per encoder can use it

    def cache_key(self, prompt):
        return ("fake", prompt)

    def encode_text(self, prompts):
        out = []
        for p in prompts:
            g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
            out.append(TextEncoding(torch.randn(1, 5, 48, generator=g), torch.randn(1, 40, generator=g)))
        return out

    def dump_text(self, text):
        return {"ctx": text.ctx, "pooled": text.pooled}

    def load_text(self, tensors):
        return TextEncoding(tensors["ctx"], tensors["pooled"])

    def assemble(self, text, size=None):
        return SDXLConditioning(text.ctx, text.pooled)

    def stack(self, items):
        return SDXLConditioning.stack(items)

    def bytes_per_prompt(self):
        return 5 * 48 * 4 + 40 * 4


def rig(tmp: Path, *, fused: bool = False, accumulation: int = 1, steps: int = 3, graph_api=None, graph_clock=None, device: str = "cpu",
        restart_at: int = 0, **extra):
    folder = tmp / "images"
    if not folder.exists():
        folder.mkdir(parents=True)
        make_images(folder)
        for p in folder.glob("*.png"):
            from PIL import Image
            Image.open(p).resize((128, 128)).save(p)
    library = ImageLibrary(tmp / "lib.sqlite")
    library.ingest(folder)
    images = library.snapshot()
    cache = LatentCache(tmp / "caches", "v", LATENTS)
    policy = SizePolicy(base=128, mode="center_crop", multiple=8)
    cache.build(images, policy, FakeEncoder(), batch_size=2)
    batcher = Batcher(cache.view(images, policy), Noiser(DDPMObjective()),
                      batch_size=2, keep_incomplete=True, seed=7)
    torch.manual_seed(0)
    denoiser = SDXLDenoiser(UNetModel(**TINY_UNET), device=device, dtype=torch.float32)
    base = {k: v.clone() for k, v in denoiser.model.state_dict().items()}
    adapted = FAMILY.inject_denoiser(denoiser, TrainableSelection(), rank=4, alpha=4.0)
    with torch.no_grad():
        for p in adapted.trainable_parameters():
            if p.shape[0] and p.ndim == 2 and p.abs().sum() == 0:
                p.normal_(std=0.02)  # lora_B starts at zero; a nonzero start makes every factor receive gradient
    groups = [ParamGroup(g["params"], g["lr_mult"]) for g in adapted.param_groups()]
    optimizer = (FusedOptimizer if fused else Optimizer)(AdamW(weight_decay=0.0), groups, 1e-3)
    if restart_at:
        from engine.step.restart import WarmupRestart
        extra["warmup"] = Warmup(restart_at, 2e-3, WarmupRestart(adapted.layers, optimizer, None))
    events: list = []
    graph = None
    synchronize = getattr(getattr(torch, torch.device(device).type), "synchronize", lambda: None) if device != "cpu" else (lambda: None)
    if graph_api is not None:
        optimizer.hold_grads()
        graph = lambda eager: GraphedCompute(eager=eager, optimizer=optimizer, graph_api=graph_api,  # noqa: E731
                                             synchronize=synchronize, say=lambda text: None, clock=graph_clock)
    trainer = Trainer(batches=batcher, denoiser=denoiser, conditioner=Conditioner(ConditioningCache(FakeKit()), device=device, dtype=torch.float32, captions=PromptTable.from_images(images)),
                      optimizer=optimizer, schedule=Constant(1e-3), weighting=Uniform(), steps=steps, accumulation=accumulation,
                      gate=adapted.gate, emit=events.append, graph=graph, device=device, **extra)
    if isinstance(graph_api, FakeGraphs):
        graph_api.owner = trainer.graphed
    return trainer, adapted, denoiser, base, events, optimizer


class FakeGraphs:
    """Stands in for torch.xpu's graph API: a capture runs the computation once, a replay runs it again on the same
    static buffers and writes the outputs the capture handed out."""

    def __init__(self, fail: bool = False, clock=None, replay_cost: float = 0.0):
        self.fail, self.owner, self.clock, self.replay_cost = fail, None, clock, replay_cost
        self.replaying = False  # true while the fake runs the computation again, which a device would do without the host

    def graph_pool_handle(self):
        return "pool"

    def XPUGraph(self):  # noqa: N802 - the device API's name
        return _FakeGraph(self)

    @contextlib.contextmanager
    def graph(self, graph, pool=None):
        if self.fail:
            raise RuntimeError("capture is not available")
        yield


class _FakeGraph:
    def __init__(self, api: FakeGraphs):
        self.api = api

    def replay(self):
        if self.api.clock is not None:
            self.api.clock.t += self.api.replay_cost
        slot = next(s for s in self.api.owner._slots.values() if s.graph is self)
        self.api.replaying = True
        for held, new in zip(slot.outputs, self.api.owner._compute(slot.buffers), strict=True):
            if held is not None:
                held.copy_(new)
        self.api.replaying = False


def graph_must_pay():
    from engine.step.phases import StepPhase

    class Clock:
        t = 0.0

        def __call__(self):
            return self.t

    class Spend(StepPhase):
        label = "spend"

        def __init__(self, api, cost):
            self.api, self.cost = api, cost

        def run(self, state):
            if not self.api.replaying:  # a replay runs the device's kernels, not the host's work
                self.api.clock.t += self.cost

    def run(replay_cost):
        clock = Clock()
        with tempfile.TemporaryDirectory() as raw:
            api = FakeGraphs(clock=clock, replay_cost=replay_cost)
            trainer, *_ = rig(Path(raw), steps=24, graph_api=api, graph_clock=clock)
            trainer.graphed._eager.append(Spend(api, 10.0))
            trainer.run()
            return trainer.graphed

    slow, fast = run(12.0), run(5.0)
    check(slow.captures >= 1 and slow.dropped >= 1 and slow.dropped == slow.captures,
          f"a graph whose replay is not faster than the eager step is dropped ({slow.dropped} of {slow.captures})")
    check(fast.captures >= 1 and fast.dropped == 0 and fast.replays > slow.replays, "a graph that wins keeps replaying")


def blended_conditioning():
    from engine.conditioner import BlendedConditioner
    from families.sdxl.conditioning import SDXLConditioning

    class Cache:
        def get(self, prompts, sizes=None):
            level = torch.tensor([{"caption": 1.0, "": 0.0, "other": -1.0}[p] for p in prompts])
            return SDXLConditioning(level.view(-1, 1, 1).expand(-1, 3, 2048).clone(), level.view(-1, 1).expand(-1, 2816).clone())

    plain = Conditioner(Cache(), dtype=torch.float32)

    def blend(**kw):
        return BlendedConditioner(plain, kw.pop("partners", [""]), generator=torch.Generator().manual_seed(1), **kw)

    batch = ["caption"] * 6
    half = blend(strength=(0.5, 0.5)).encode(batch)
    check(torch.allclose(half.ctx, torch.full_like(half.ctx, 0.5)) and torch.allclose(half.y, torch.full_like(half.y, 0.5)),
          "a fixed strength of 0.5 is the midpoint between the caption and the empty prompt")
    spread = blend(strength=(0.2, 0.6)).encode(batch).ctx[:, 0, 0]
    check(bool(((spread >= 0.4 - 1e-6) & (spread <= 0.8 + 1e-6)).all()) and spread.unique().numel() > 1, "each sample draws its own strength")
    chance = blend(strength=(1.0, 1.0), probability=0.5).encode(["caption"] * 200).ctx[:, 0, 0]
    check(0.3 < float((chance == 0).float().mean()) < 0.7 and bool(((chance == 0) | (chance == 1)).all()),
          "the probability picks which samples are blended; the rest keep their caption exactly")
    check(torch.equal(blend(strength=(0.0, 0.0)).encode(batch).ctx, plain.encode(batch).ctx), "strength 0 is the caption bit for bit")
    partnered = blend(partners=["other"], strength=(1.0, 1.0)).encode(batch).ctx[:, 0, 0]
    check(bool((partnered == -1).all()), "partners other than the empty prompt work")
    only_g = blend(strength=(1.0, 1.0), segments=["clip_g"]).encode(batch)
    check(bool((only_g.ctx[..., :768] == 1).all() and (only_g.ctx[..., 768:] == 0).all() and (only_g.y == 1).all()), "segments limit what is blended")
    first, second = blend(strength=(0, 1)).encode(batch).ctx, blend(strength=(0, 1)).encode(batch).ctx
    check(torch.equal(first, second), "the same seed draws the same blends")
    check("" in plain.extra and plain.cache is not None, "partners are registered with the conditioner that owns the cache")
    raises(ValueError, lambda: blend(strength=(0.8, 0.2)), "min above max", "strength")


def epochs():
    print("epochs")
    from nodes.train.schedules import CosineLRNode
    from graph import HostContext
    from nodes.train.trainer import DiffusionTrainerNode
    from nodes.train.triggers import EveryEpoch

    with tempfile.TemporaryDirectory() as raw:
        trainer, _, _, _, events, _ = rig(Path(raw), steps=7)
        batches = len(trainer._batches)
        trainer.run()
        seen = [(e.metrics["epoch"], e.metrics["epoch_end"]) for e in events if isinstance(e, StepFinished)]
        ends = [i + 1 for i, (_, end) in enumerate(seen) if end]
        check(ends == list(range(batches, 8, batches)) and [e for e, _ in seen][:batches + 1] == [0] * batches + [1],
              f"steps report their epoch and mark the last step of each epoch ({batches} batches per epoch: {ends})")
        due = []
        hub = SimpleNamespace(emit=lambda address, name, event: due.append(event))
        node = EveryEpoch(HostContext("graph", SimpleNamespace(events=hub), "graph"), "e")
        node.build(every=2)
        for step, (epoch, end) in enumerate(seen, 1):
            node.on_step(StepFinished(step, 7, {"epoch": epoch, "epoch_end": end}), None)
        check([d.step for d in due] == [ends[1]] and "epoch 2" in due[0].reason, "Every Epoch fires on the last step of every second epoch")
    fake = SimpleNamespace
    each = lambda n: fake(batches_in=lambda epochs: n * epochs)  # noqa: E731 -- a batcher with n batches in every epoch
    total = lambda batches, steps=1000, epochs=0, accumulation=1: DiffusionTrainerNode()._total_steps(  # noqa: E731
        fake(batches=batches, steps=steps, epochs=epochs, accumulation=accumulation))
    check(total(each(7), epochs=2, accumulation=2) == 7 and total(each(7), steps=5, epochs=2) == 5
          and total(each(4), steps=0, epochs=3) == 12 and total(each(4)) == 1000,
          "the run ends at whichever of the step and epoch limits comes first (0 turns one off)")
    raises(ValueError, lambda: total(None, steps=0), "no limit at all is refused", "steps or epochs")
    node = CosineLRNode(fake(uid="c", settings=None))
    schedule = node.build(lr=1.0)["schedule"]
    fitted = schedule.fitted(11)
    fixed = node.build(lr=1.0, total_steps=5)["schedule"]
    check(fitted.total == 11 and fixed.fitted(11).total == 5 and schedule.total == 1,
          "a cosine schedule without a length follows the run in a copy; one with a length keeps it")
    first, second = schedule.fitted(10), schedule.fitted(20)
    check(first.total == 10 and second.total == 20 and schedule.total == 1,
          "two trainers of different lengths each get their own cosine, without changing the node's value")


def graphed():
    print("graph replay")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        eager, a1, *_ = rig(tmp / "a", steps=12)
        api = FakeGraphs()
        replayed, a2, *_ = rig(tmp / "b", steps=12, graph_api=api)
        eager.run(), replayed.run()
        gap = max((p - q).abs().max().item() for p, q in zip(a1.trainable_parameters(), a2.trainable_parameters()))
        check(replayed.graphed.captures >= 1 and replayed.graphed.replays >= 1,
              f"shapes seen often enough are captured and replayed ({replayed.graphed.captures} graphs, {replayed.graphed.replays} replays)")
        check(gap < 1e-5, f"replayed steps train the same adapters as eager ones (max gap {gap:.1e})")
        weighted = {}
        for name, fakes in (("eager", None), ("replayed", FakeGraphs())):
            events: list = []
            balance = TimeBalance("normalize", warmup_reports=1)
            trainer, *_ = rig(tmp / f"balance-{name}", steps=8, graph_api=fakes, balance=balance)
            trainer.emit = events.append
            trainer.run()
            weighted[name] = [e.metrics["loss"] for e in events]
        check(trainer.graphed.replays >= 1 and weighted["replayed"] == weighted["eager"],
              "with loss weights on top, a replayed step logs the same plain loss as an eager one")
        entered = []

        @contextlib.contextmanager
        def counting():
            entered.append(1)
            yield

        replays = replayed.graphed.replays
        replayed.graphed._attentions, replayed.graphed.force_eager = [counting], True
        replayed.steps = 14
        replayed.run(start=12)
        check(replayed.graphed.replays == replays and len(entered) == 2, "a step forced eager (for the profiler) does not replay and runs under the attention the capture chose")
        broken, a3, *_ = rig(tmp / "c", steps=12, graph_api=FakeGraphs(fail=True))
        broken.run()
        gap = max((p - q).abs().max().item() for p, q in zip(a1.trainable_parameters(), a3.trainable_parameters()))
        check(broken.graphed.captures == 0 and gap < 1e-5, "a capture that fails leaves the shape running eagerly with the same result")
        picky, a4, *_ = rig(tmp / "d", steps=12, graph_api=FakeGraphs())
        shapes = picky._batches.shape_counts()
        check(sum(shapes.values()) == len(picky._batches) and all(n >= 1 for n in shapes.values()), "the batcher says how many batches each shape has")
        picky.graphed._wanted = frozenset()
        picky.run()
        check(picky.graphed.captures == 0 and picky.graphed.replays == 0, "a shape outside the wanted ones never gets a graph")
        asked = []
        tight, a5, *_ = rig(tmp / "e", steps=12, graph_api=FakeGraphs())
        tight.graphed._fits = lambda mb, units: asked.append(mb) or False
        tight.run()
        gap = max((p - q).abs().max().item() for p, q in zip(a1.trainable_parameters(), a5.trainable_parameters()))
        check(asked and tight.graphed.captures == 0 and gap < 1e-5, "a memory cap with no room for a graph leaves the shape eager, with the same result")
    model, optimizer = SimpleNamespace(deterministic=True, gate=None, gate_window=None), SimpleNamespace(holds_grads=True)
    refuse = GraphedCompute.refuse_unless_capturable
    refuse(model, optimizer, False)
    for label, args in (("a fused optimizer", (model, optimizer, True)), ("gradients that are not held", (model, SimpleNamespace(holds_grads=False), False)),
                        ("a forward with dropout", (SimpleNamespace(deterministic=False, gate=None, gate_window=None), optimizer, False)),
                        ("a per-batch gate", (SimpleNamespace(deterministic=True, gate=object(), gate_window=object()), optimizer, False))):
        raises(GraphRefused, lambda args=args: refuse(*args), f"{label} is refused")


def loss_by_timestep():
    """The loss curve reads a sample against what is usual at its timestep, and says nothing before it has seen enough."""
    curve = LossCurve(after=50, window=200)
    usual = lambda place: 1.0 - 0.9 * place  # noqa: E731 - the loss falls with the timestep, tenfold over the range
    rng = random.Random(1)
    reports = []
    for step in range(400):
        place = rng.random()
        hard = step % 10 == 0
        curve.measured(["hard" if hard else f"easy{step % 7}"], torch.tensor([usual(place) * (2.0 if hard else 1.0)]), torch.tensor([place]))
        reports.append(curve.report(step, {}))
    check(all("loss_ratio" not in r and "t_frac" in r for r in reports[:50]) and "loss_ratio" in reports[50], "the first 50 steps only collect")
    summary = curve.summary
    ratios = {name: ratio for name, (ratio, _) in summary["images"].items()}
    check(1.7 < ratios.pop("hard") < 2.3 and all(0.85 < v < 1.15 for v in ratios.values()),
          f"a picture twice as hard stands out at whatever timesteps it drew ({ratios})")
    check(all(abs(value - usual(place)) < 0.15 for place, value in zip(summary["places"], summary["usual"])),
          f"the curve follows the usual loss ({summary['usual']})")
    check(len(curve._sorted) == 200, "only the latest samples are held")


def main() -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        print("training run")
        trainer, adapted, denoiser, base, events, optimizer = rig(tmp / "a")
        before = {id(p): p.detach().clone() for p in adapted.trainable_parameters()}
        result = trainer.run()
        check(result.steps_done == 3 and not result.stopped and result.last_loss is not None and result.last_loss == result.last_loss,
              "three steps run and the loss is finite")
        moved = [not torch.equal(before[id(p)], p) for p in adapted.trainable_parameters()]
        check(all(moved), f"every adapter parameter received an update ({len(moved)} parameters, {moved.count(False)} unchanged)")
        frozen = [k for k, v in denoiser.model.state_dict().items() if k in base and not torch.equal(v, base[k])]
        check(not frozen, f"no base weight changed {frozen[:2]}")
        steps = [e for e in events if isinstance(e, StepFinished)]
        check([e.step for e in steps] == [1, 2, 3] and all({"loss", "lr", "step_ms"} <= set(e.metrics) for e in steps),
              "one StepFinished per optimizer step with loss, lr and timing")

        print("accumulation and stopping")
        trainer, *_ , optimizer2 = rig(tmp / "b", accumulation=2, steps=2)
        trainer.run()
        check(optimizer2.counters() == [2] * len(optimizer2.stacks), "two optimizer steps for two accumulation windows of two micro-steps")
        flag = {"stop": False}
        trainer, _, _, _, ev, _ = rig(tmp / "c", steps=5, should_stop=lambda: flag["stop"])
        trainer.emit = lambda e: (ev.append(e), flag.__setitem__("stop", True))
        stopped = trainer.run()
        check(stopped.stopped and stopped.steps_done == 1, "stopping takes effect at the next step boundary")

        trainer, *_ = rig(tmp / "r", steps=1)
        trainer._batches.noiser = Noiser(DDPMObjective(), ladder=RegionLadder(2))
        batch = trainer._next_batch()
        by_region = trainer._gradient_pass(batch)
        together = trainer._gradient_pass({k: v for k, v in batch.items() if k != "region"})
        check(abs(by_region - together) < 1e-5, f"a pass outside the steps reports the same loss region by region as in one batch ({by_region:.4f} / {together:.4f})")

        print("fused optimizer")
        plain, a1, *_ = rig(tmp / "d", steps=2)
        fused, a2, *_ = rig(tmp / "e", steps=2, fused=True)
        plain.run(), fused.run()
        gap = max((p - q).abs().max().item() for p, q in zip(a1.trainable_parameters(), a2.trainable_parameters()))
        check(gap < 1e-6, f"fused and plain optimizers give the same adapters (max gap {gap:.1e})")

        retried, _, _, _, _, optimizer = rig(tmp / "f", steps=1, accumulation=2, fused=True)
        original, calls = retried.pipeline.run, {"n": 0}
        def fail_first(state):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("XPU out of memory")
            return original(state)
        retried.pipeline.run = fail_first
        retried.run()
        check(calls["n"] > 2 and optimizer.counters() == [1] * len(optimizer.stacks),
              "an out-of-memory before any fused update is retried without counting the step twice")
        half, _, _, _, _, optimizer = rig(tmp / "g", steps=1, accumulation=2, fused=True)
        original, calls = half.pipeline.run, {"n": 0}
        def fail_last(state):
            calls["n"] += 1
            result = original(state)
            if calls["n"] == 2:
                raise RuntimeError("XPU out of memory")
            return result
        half.pipeline.run = fail_last
        raises(RuntimeError, half.run, "an out-of-memory after a fused update is not retried (the update stays once)", "out of memory")
        check(calls["n"] == 2 and optimizer.counters() == [1] * len(optimizer.stacks),
              "a fused step that already applied its update is not applied a second time")

        print("warmup restart in a run")
        restarted, adapted, _, _, _, optimizer = rig(tmp / "h", steps=2, restart_at=1)
        before = [p.detach().clone() for p in adapted.trainable_parameters()]
        params = list(adapted.trainable_parameters())
        restart = restarted.warmup.scout
        restore = restart.run
        def checked_restore():
            moved = not all(torch.equal(p, s) for p, s in zip(params, before, strict=True))
            summary = restore()
            check(moved and all(torch.equal(p, s) for p, s in zip(params, before, strict=True)),
                  "the trainer puts the adapter back at the warmup boundary")
            return summary
        restart.run = checked_restore
        restarted.run()
        done = restarted.summaries().get("warmup_restart", {})
        check(done.get("at") == 1 and done["moments"] == "kept"
              and optimizer.counters() == [2] * len(optimizer.stacks),
              "the warmup restart keeps the optimizer's moments and counts")

    print("activation checkpointing")
    grads = {}
    for label, fraction in (("off", None), ("all", 1.0), ("half", 0.5), ("quiet", 1.0)):
        tmp2 = Path(tempfile.mkdtemp())
        trainer, adapted, denoiser, *_ = rig(tmp2, steps=1)
        if fraction is not None:
            denoiser.set_checkpointer(ActivationCheckpointer(preserve_rng=label != "quiet"), fraction)
        state = StepState(0, 0, "cpu")
        trainer._fetch.run(state)
        for phase in trainer.pipeline.phases[:4]:
            phase.run(state)
        state.loss.backward()
        grads[label] = torch.cat([p.grad.flatten() for p in adapted.trainable_parameters()])
    check(torch.allclose(grads["off"], grads["all"], atol=1e-6) and torch.allclose(grads["off"], grads["half"], atol=1e-6)
          and torch.allclose(grads["off"], grads["quiet"], atol=1e-6),
          "checkpointed gradients equal plain ones (all blocks, half of the attention blocks, and without saving the random state)")


def time_balance():
    def feed(balance, reports):
        for low, mid, high in reports:
            balance.observe({"loss_t_low": low, "loss_t_mid": mid, "loss_t_high": high})
        return balance

    off = feed(TimeBalance("off", warmup_reports=2), [(0.2, 0.1, 0.05)] * 3)
    check(off.weights_for(torch.rand(4)) is None and off.third_probabilities() is None, "mode off only tracks: no weights, no sampling bias")
    norm = feed(TimeBalance("normalize", warmup_reports=2), [(0.2, 0.1, 0.05)] * 3)
    w = norm.weights
    check(abs(sum(w.values()) / 3 - 1) < 1e-6 and w["loss_t_high"] > w["loss_t_mid"] > w["loss_t_low"],
          "normalize gives the third with the smallest loss the largest weight, with mean 1")
    early = feed(TimeBalance("normalize", warmup_reports=5), [(0.2, 0.1, 0.05)] * 3)
    check(early.weights_for(torch.rand(4)) is None, "nothing is weighted before a third has a baseline")
    speed = feed(TimeBalance("speed", warmup_reports=2, eta=1.0), [(0.2, 0.1, 0.1)] * 2 + [(0.2, 0.1, 0.05)] * 6)
    check(speed.weights["loss_t_low"] > speed.weights["loss_t_high"], "speed gives weight to the third that descends slower than the rest")
    history = [(0.2, 0.1, 0.1)] * 2 + [(0.2, 0.1, 0.05)] * 40 + [(0.2, 0.1, 0.05)] * 300
    kept, forgot = (feed(TimeBalance("speed", warmup_reports=2, eta=1.0, leak=leak), history) for leak in (0.0, 0.05))
    check(kept.weights["loss_t_low"] > 1.2 and abs(forgot.weights["loss_t_low"] - 1.0) < 0.05,
          "a difference in speed that has stopped no longer holds the weights away from 1 (the leak pulls them back)")
    dro = feed(TimeBalance("dro", warmup_reports=2, dro_lambda=5.0), [(0.2, 0.1, 0.1)] * 2 + [(0.4, 0.1, 0.1)] * 80)
    check(max(dro.weights, key=dro.weights.get) == "loss_t_low", "dro puts the weight on the third furthest above its baseline")
    frac = torch.tensor([0.1, 0.5, 0.9, 1.0])
    check(torch.allclose(norm.weights_for(frac), torch.tensor([w["loss_t_low"], w["loss_t_mid"], w["loss_t_high"], w["loss_t_high"]])),
          "each sample takes the weight of the third its timestep falls in")
    biased = feed(TimeBalance("off", warmup_reports=2, sample_bias=1.0), [(0.2, 0.1, 0.1)] * 2 + [(0.4, 0.1, 0.1)] * 80)
    probs = biased.third_probabilities()
    check(probs is not None and abs(sum(probs) - 1) < 1e-9 and probs[0] > probs[1] == probs[2], "sampling leans towards the third that is behind")
    noiser = Noiser(DDPMObjective(), balance=biased)
    drawn = noiser(torch.zeros(4000, 4, 4, 4), torch.Generator().manual_seed(1))["t_frac"]
    share = [(drawn < 1 / 3).float().mean().item(), ((drawn >= 1 / 3) & (drawn < 2 / 3)).float().mean().item()]
    check(abs(share[0] - probs[0]) < 0.04 and abs(share[1] - probs[1]) < 0.04, f"the Noiser draws thirds with those chances ({share})")
    with tempfile.TemporaryDirectory() as raw:
        balance = TimeBalance("speed", warmup_reports=1)
        trainer, *_, events, _ = rig(Path(raw), steps=3, balance=balance)
        trainer.run()
        keys = {k for e in events for k in e.metrics}
        check(any(k.startswith("weight_t_") for k in keys), "a run with a balance reports the weights it applied")
    with tempfile.TemporaryDirectory() as raw:
        trainer, *_, events, _ = rig(Path(raw), steps=3, balance=TimeBalance("off", warmup_reports=1, sample_bias=1.0))
        trainer.run()
        check(any(k.startswith("draw_t_") for e in events for k in e.metrics), "a run that biases the sampling reports the chance of each third")


def time_probe():
    from engine.step.alignment import GradientAlignment
    from engine.step.probe import TimeProbe

    with tempfile.TemporaryDirectory() as raw:
        trainer, adapted, denoiser, *_ = rig(Path(raw) / "parts", steps=0)
        batcher = trainer._batches
        probe = TimeProbe(denoiser=denoiser, conditioner=trainer.pipeline.phases[1]._conditioner, gate=adapted.gate, noiser=batcher.noiser,
                          item_of=batcher.clean_item, device="cpu", every=2, items=2, points=2, seed=3)
        events: list = []
        trainer = Trainer(batches=batcher, denoiser=denoiser, conditioner=trainer.pipeline.phases[1]._conditioner, optimizer=trainer.optimizer, schedule=Constant(1e-3),
                          weighting=Uniform(), steps=4, gate=adapted.gate, emit=events.append, device="cpu", probe=probe)
        trainer.run()
        with_probe = [e for e in events if "probe_worst_rel" in e.metrics]
        check([e.step for e in with_probe] == [1, 2, 4] and probe.ready,
              f"the probe runs before the first update and then every N steps ({[e.step for e in with_probe]})")
        first, second = probe.run(), probe.run()
        check(first == second and set(first) >= {"probe_rel_t_low", "probe_rel_t_mid", "probe_rel_t_high", "probe_drift_t_mid", "probe_worst_rel"},
              "the same samples, noise and timesteps give the same record every time")
        check(first["probe_worst_rel"] == max(first[f"probe_rel_t_{t}"] for t in ("low", "mid", "high")) and first["probe_drift_t_low"] > 0,
              "the worst ratio is the largest of the thirds and a trained adapter has moved the prediction")
        probe.alignment = GradientAlignment(adapted.trainable_parameters, denoiser.module)
        aligned = probe.run()
        floors = [v for k, v in aligned.items() if k.startswith("gc_self_")]
        check(floors and all(-1.0001 <= v <= 1.0001 for k, v in aligned.items() if k.startswith(("gc_cos", "gc_align", "gc_self")))
              and abs(sum(v for k, v in aligned.items() if k.startswith("gc_share_")) - 1) < 1e-6 and probe.run().keys() == aligned.keys(),
              "on the real network the probe adds gradient statistics that are cosines and shares")
        x0, mask, size = batcher.clean_item(batcher.latents.samples[0])
        check(x0.shape[0] == 1 and (mask is None or mask.shape[-2:] == x0.shape[-2:]), "a probe item is one sample in its bucket shape, with a mask when padded")


if __name__ == "__main__":
    run(main, time_balance, time_probe, blended_conditioning, epochs, graphed, graph_must_pay, loss_by_timestep)
