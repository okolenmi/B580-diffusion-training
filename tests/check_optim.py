"""Scoped: the training engine's parts on their own, no model: loss weighting, learning-rate schedules and warmup, optimizer state
(offload, quantized state, per-stack counts), the warmup restart, the Muon rule, weight averages, gradient alignment and the training
state files.

    python -m tests.check_optim
"""

from __future__ import annotations

import contextlib
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace


import torch

from engine.optim.algorithms import AdamW, Muon
from engine.optim.handle import FusedOptimizer, Optimizer, ParamGroup
from engine.optim.state import Int8BlockStore
from engine.step.loss import MinSNR, per_sample_mse
from engine.step.schedule import Constant, Cosine, Staged
from engine.step.warmup import Warmup
from graph.events import StepFinished
from .support import check, raises, run


def main() -> None:
    print("loss, schedules, optimizer state")
    sigma = torch.tensor([0.1, 1.0, 10.0])
    check(bool((MinSNR(5.0).weight(sigma) <= 1.0).all()) and bool((MinSNR(5.0).for_prediction("v").weight(sigma) <= 1.0).all()), "Min-SNR weights stay at or below one")
    pred, target = torch.zeros(2, 1, 2, 2), torch.ones(2, 1, 2, 2)
    mask = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]], [[[1.0, 1.0], [1.0, 1.0]]]])
    check(torch.allclose(per_sample_mse(pred, target, mask), torch.ones(2)), "masked MSE averages over valid positions only")
    warm, cosine = Warmup(10), Cosine(1.0, 100)
    ramp = [warm.rate(step, cosine.value(step)) for step in (0, 5, 9, 10, 99)]
    check(ramp[0] < ramp[1] < ramp[2] and ramp[3] == cosine.value(10) and ramp[4] == cosine.value(99), "warmup ramps into the cosine schedule and then leaves it alone")
    cold = Warmup(80, 0.0)
    check(abs(cold.rate(0, 2e-6) - 2e-6 / 80) < 1e-15 and not cold.notes(2e-6), "a cold warmup starts at target / steps and is not reported as a warm-down")
    down = Warmup(80, 2e-4)
    check(abs(down.rate(0, 2e-6) - (2e-4 + (2e-6 - 2e-4) / 80)) < 1e-15 and "warm-down" in down.notes(2e-6)[0] and "scout" in down.notes(2e-6)[0],
          "a warmup started above the schedule is reported as a warm-down, with the scout as the hint")
    check(Warmup(80, 2e-4, scout=object()).notes(2e-6)[0].count("scout") == 0, "and without the hint when it is already a scout")
    raises(ValueError, lambda: Warmup(0, 1e-3, scout=object()), "a scout without steps is refused", "needs warmup steps")
    staged = Staged(Constant(1.0), (10, 30), (1.0, 0.25, 0.05), warmup=4)
    check([staged.value(s) for s in (0, 9)] == [1.0, 1.0] and [staged.value(s) for s in (10, 11, 13, 14, 29)] == [0.0625, 0.125, 0.25, 0.25, 0.25]
          and abs(staged.value(30) - 0.0125) < 1e-12 and staged.value(60) == 0.05,
          "staged rates switch at the boundaries and ramp up over the warmup from the second stage on")
    try:
        Staged(Constant(1.0), (10,), (1.0,))
        check(False, "staged rates need a ratio for every stage")
    except ValueError:
        check(True, "staged rates need a ratio for every stage")
    ps = [torch.nn.Parameter(torch.randn(8, 8)) for _ in range(3)]
    opt = Optimizer(AdamW(), [ParamGroup(ps)], 1e-2, store=Int8BlockStore())
    for p in ps:
        p.grad = torch.randn_like(p)
    opt.step()
    held = opt.footprint_bytes()
    opt.offload()
    check(held > 0 and opt.footprint_bytes() == 0, "offloading state frees its footprint")
    opt.reload("cpu")
    for p in ps:
        p.grad = torch.randn_like(p)
    opt.step()
    check(opt.footprint_bytes() == held, "reloaded state steps again with the same footprint")
    targets = []
    real_to = opt.store.to
    opt.store.to = lambda state, device: (targets.append(device), state if device == "xpu:0" else real_to(state, device))[1]
    opt.offload()
    check(opt._home == "cpu", "an offload notes where the state was")
    opt._home = "xpu:0"  # as if the weights had been on the card while the state left
    opt.reload()
    check(targets[-1] == "xpu:0", "state returns to where it left from, not to where the weights are at that moment")
    opt.store.to = real_to

    print("per-stack counts and the warmup restart")
    early, late = (torch.nn.Parameter(torch.ones(4)) for _ in range(2))
    opt = Optimizer(AdamW(weight_decay=0.0), [ParamGroup([early]), ParamGroup([late])], 1e-2)
    early.grad = torch.ones_like(early)
    opt.step()
    check(opt.counters() == [1, 0], "only the stack that received a gradient counts a step")
    before = late.detach().clone()
    late.grad = torch.ones_like(late)
    opt.step()
    first_step = (before - late).abs().mean().item()
    check(abs(first_step - 1e-2) < 1e-6, f"a stack whose first gradient comes late is corrected by its own count ({first_step:.4g})")

    class Layer:
        def __init__(self, param):
            self.param = param
        def adapter_state(self):
            return {"lora_A": self.param}
        def load_adapter_state(self, state):
            self.param.data.copy_(state["lora_A"].to(self.param.device, self.param.dtype))

    from engine.step.restart import WarmupRestart
    weight = torch.nn.Parameter(torch.ones(4))
    opt = Optimizer(AdamW(weight_decay=0.0), [ParamGroup([weight])], 1e-2)
    layer = Layer(weight)
    restart = WarmupRestart({"layer": layer}, opt, None)
    restart.arm(0, 2)
    with torch.no_grad():
        weight.add_(1.0)
    weight.grad = torch.ones_like(weight)
    summary = restart.run()
    check(torch.equal(weight, torch.ones(4)) and summary["moments"] == "kept" and opt.counters() == [0],
          "a warmup restart puts the adapter back and keeps the optimizer's moments")
    raises(ValueError, lambda: WarmupRestart({"layer": layer}, opt).arm(1, 2),
           "a resumed run cannot restart from a scout it did not see", "starting factors")
    restart = WarmupRestart({"layer": layer}, opt, moments=True)
    weight.grad = torch.ones_like(weight)
    opt.step()
    restart.arm(0, 1)
    restart.run()
    check(opt.counters() == [0], "with moments on, the restart also clears the optimizer's counts")

    from engine.step.ema import PowerEma
    average = PowerEma([weight], [0.1])
    for step in range(1, 4):
        with torch.no_grad():
            weight.fill_(float(step))
        average.update(step)
    average.restart()
    check(torch.equal(average.values(0)[0], weight) and average.updates == 0 and average._synced == 0,
          "a weight average restarted after the adapter was put back begins from those weights")


def muon_rule():
    print("the Muon update rule")
    torch.manual_seed(0)
    rule = Muon()
    grads = torch.randn(3, 8, 32)
    ortho = rule.orthogonalize(grads)
    values = torch.stack([torch.linalg.svdvals(m) for m in ortho])
    check(values.min() > 0.6 and values.max() < 1.25, f"every singular value of an orthogonalised matrix is near 1 ({values.min():.2f}..{values.max():.2f})")
    tall = torch.randn(2, 32, 8)
    check(torch.allclose(rule.orthogonalize(tall), rule.orthogonalize(tall.transpose(1, 2)).transpose(1, 2), atol=1e-5),
          "a tall matrix is treated as the transpose of a wide one")
    check(torch.equal(rule.orthogonalize(torch.zeros(2, 4, 6)), torch.zeros(2, 4, 6)), "a zero gradient stays zero (a LoRA factor whose partner is still zero)")

    def step_of(rule, grad, lr=1e-3):
        shape = tuple(grad.shape[1:])
        state = {k: torch.zeros(grad.shape[0], *v) for k, v in rule.state_shapes(shape).items()}
        return rule.update(grad, state, lr, [], 1)[0]

    delta = step_of(rule, grads)
    rms = delta.pow(2).mean().sqrt().item() / 1e-3
    check(0.12 < rms < 0.3, f"match_adamw gives a step with an AdamW-like RMS of about 0.2 x lr ({rms:.3f})")
    alone = torch.stack([step_of(rule, grads[i:i + 1])[0] for i in range(3)])
    check(torch.allclose(delta, alone, atol=1e-7), "a stack's members are updated as if alone")
    check(torch.allclose(step_of(rule, grads[:1]), step_of(rule, grads[:1].transpose(1, 2)).transpose(1, 2), atol=1e-8),
          "the step for a matrix is the transpose of the step for its transpose")
    kernel = torch.randn(2, 6, 3, 3, 3)
    check(torch.allclose(step_of(rule, kernel).reshape(2, 6, 27), step_of(rule, kernel.reshape(2, 6, 27)), atol=1e-8),
          "a convolution kernel is updated as an (out, in x kernel) matrix")
    bias = torch.randn(2, 5)
    check(torch.allclose(step_of(rule, bias), step_of(AdamW(), bias)), "a vector gets AdamW's update")
    for scale, expected in (("spectral", math.sqrt(4)), ("none", 1.0)):
        unit = step_of(Muon(lr_scale=scale), torch.randn(1, 16, 4), lr=1.0)
        check(abs(torch.linalg.svdvals(unit[0]).mean().item() / expected - 1) < 0.25, f"lr_scale {scale} sizes the step as documented")
    raises(ValueError, lambda: Muon(lr_scale="big"), "an unknown scale is refused", "lr_scale")

    target = torch.randn(8, 32)
    weight = torch.nn.Parameter(torch.zeros(8, 32))
    opt = Optimizer(Muon(weight_decay=0.0), [ParamGroup([weight])], 5e-2)
    first = (weight - target).pow(2).mean().item()
    for _ in range(150):
        weight.grad = 2 * (weight.detach() - target) / target.numel()
        opt.step()
    last = (weight - target).pow(2).mean().item()
    check(last < 0.1 * first, f"it fits a matrix through the optimizer ({first:.3f} -> {last:.4f})")

    squeezed = torch.nn.Parameter(torch.zeros(8, 32))
    opt = Optimizer(Muon(weight_decay=0.0), [ParamGroup([squeezed])], 5e-2, store=Int8BlockStore())
    for _ in range(150):
        squeezed.grad = 2 * (squeezed.detach() - target) / target.numel()
        opt.step()
    check((squeezed - target).pow(2).mean().item() < 0.1 * first, "it also fits with its momentum kept in int8 blocks")

    pair = [torch.nn.Parameter(torch.randn(8, 4) * 0.1) for _ in range(2)]
    twin = [torch.nn.Parameter(p.detach().clone()) for p in pair]
    plain, fused = Optimizer(Muon(), [ParamGroup(pair)], 1e-2), FusedOptimizer(Muon(), [ParamGroup(twin)], 1e-2)
    for _ in range(3):
        weights = [torch.randn(8, 4) for _ in pair]
        for p, w in zip(pair, weights):
            p.grad = w.clone()
        plain.step()
        fused.begin_step(1)
        sum((p * w).sum() for p, w in zip(twin, weights)).backward()
    check(all(torch.allclose(a, b, atol=1e-6) for a, b in zip(pair, twin)), "applied one member at a time on the gradient hook (fused) it gives the plain optimizer's result")
    saved = plain.state_tensors()
    again = Optimizer(Muon(), [ParamGroup([torch.nn.Parameter(torch.zeros(8, 4)) for _ in range(2)])], 1e-2)
    again.load_state_tensors(saved)
    check(all(torch.equal(saved[k], v) for k, v in again.state_tensors().items()), "the momentum survives a save and load of the optimizer state")


def step_summary_keeps_every_metric():

    metrics = {f"k{i}": float(i) for i in range(60)}
    check(StepFinished(1, 2, metrics).summary()["metrics"] == metrics, "a step's summary keeps all of its metrics (the console prints the late ones, such as the gradient alignment)")


def gradient_alignment():

    from engine.step.alignment import GradientAlignment

    module = torch.nn.Module()
    module.p = torch.nn.Parameter(torch.ones(3))
    inputs = [torch.tensor([[1.0, 0, 0]]), torch.tensor([[0, 1.0, 0]]), torch.tensor([[1.0, 0, 0]])]
    targets = [torch.zeros(1, 3), torch.zeros(1, 3), torch.tensor([[2.0, 0, 0]])]
    probe = SimpleNamespace(_items=[None], points=2, conditioning=lambda n: None, gate=SimpleNamespace(override=lambda v: contextlib.nullcontext()),
                            point=lambda n, third, point: (inputs[third], None, targets[third], None),
                            denoiser=SimpleNamespace(predict=lambda x, t, c: x * module.p))
    module.train()
    out = GradientAlignment(lambda: [module.p], lambda: module).run(probe)
    check(all(abs(out[f"gc_norm_t_{k}"] - 2 / 3) < 1e-6 and abs(out[f"gc_share_t_{k}"] - 1 / 3) < 1e-6 for k in ("low", "mid", "high")),
          "gradient norms and shares match the closed form")
    check(abs(out["gc_cos_low_high"] + 1) < 1e-6 and abs(out["gc_cos_low_mid"]) < 1e-6 and abs(out["gc_cos_mid_high"]) < 1e-6,
          "opposite gradients give cosine -1, private parameters give 0")
    check(abs(out["gc_align_t_mid"] - 1) < 1e-6 and abs(out["gc_align_t_low"]) < 1e-6 and abs(out["gc_align_t_high"]) < 1e-6,
          "the conflicting thirds cancel in the sum, so only the third with its own parameter follows it")
    check(all(abs(out[f"gc_self_t_{k}"] - 1) < 1e-6 for k in ("low", "mid", "high")), "identical halves agree completely (the noise floor is 1)")
    check(module.p.grad is None and module.training, "no gradient is left behind and the mode is restored")


def power_average():
    """The power-function average of weights: window width, swap in and out, one update per step."""
    from engine.step.ema import PowerEma, gamma_for
    check(abs(gamma_for(0.05) - 16.97) < 0.01 and abs(gamma_for(0.1) - 6.94) < 0.01, "the exponent for a window width matches the published values")
    raises(ValueError, lambda: gamma_for(0.5), "a window wider than the run is refused", "sigma_rel")
    weight = torch.nn.Parameter(torch.zeros(3))
    ema = PowerEma([weight], [0.1, 0.05])
    for step in range(1, 101):
        with torch.no_grad():
            weight.fill_(float(step))
        ema.update(step)
        ema.update(step)  # a second ask for the same step is ignored
    wide, narrow = (float(ema.values(i)[0][0]) for i in (0, 1))
    check(ema.updates == 100 and 87 < wide < 91 and narrow > wide, f"on a rising weight the average trails it, the narrower window less ({wide:.1f}, {narrow:.1f})")
    with ema.applied(0):
        inside = float(weight[0])
    check(abs(inside - wide) < 1e-5 and float(weight[0]) == 100.0, "the parameter holds the average inside the block and its own value after")
    first = PowerEma([weight], [0.1])
    first.update(1)
    check(float(first.values(0)[0][0]) == 100.0, "the first update takes the weights as they are")


def resumable_state():
    """The files of a training state survive a cut at any moment; what is in them goes back exactly."""
    from engine.optim.algorithms import AdamW
    from engine.optim.handle import Optimizer, ParamGroup
    from engine.optim.state import Int8BlockStore
    from engine.step.ema import PowerEma
    from engine.step.resume import ResumeStore

    tensors = lambda v: {"adapter/a/lora_A": torch.full((4, 3), float(v))}  # noqa: E731
    with tempfile.TemporaryDirectory() as raw:
        store = ResumeStore(raw)
        check(store.latest() is None, "a folder with no state gives none")
        for step in (200, 400, 600):
            store.save(step, step * 2, "id", tensors(step), {"optimizer_steps": step})
        names = sorted(p.name for p in Path(raw).iterdir())
        state = store.latest()
        check(names == ["resume_00000400.json", "resume_00000400.safetensors", "resume_00000600.json", "resume_00000600.safetensors"]
              and state.step == 600 and state.position == 1200 and float(state.tensors["adapter/a/lora_A"][0, 0]) == 600.0 and state.meta["optimizer_steps"] == 600,
              f"the newest two states stay and the newest loads with its position ({names})")
        newest = Path(raw) / "resume_00000600.safetensors"
        data = bytearray(newest.read_bytes())
        data[-1] ^= 0xFF
        newest.write_bytes(bytes(data))
        said: list[str] = []
        check(store.latest(said.append).step == 400 and said and "resume_00000600.json" in said[0], "a state whose bytes changed is skipped for the one before it, and said so")
        newest.write_bytes(bytes(data[:100]))
        check(store.latest().step == 400, "a truncated state file is skipped too")
        (Path(raw) / "resume_00000600.json").unlink()
        (Path(raw) / "resume_00000800.safetensors.tmp").write_bytes(b"half a write")
        check(store.latest().step == 400, "a state without its json (the cut came between the two files) never counts")
        store.save(800, 1600, "id", tensors(800), {"optimizer_steps": 800})
        check(sorted(p.name for p in Path(raw).iterdir()) == ["resume_00000400.json", "resume_00000400.safetensors", "resume_00000800.json", "resume_00000800.safetensors"],
              "leftovers of a cut write are removed once a newer state is complete")
        store.clear()
        check(not list(Path(raw).iterdir()), "clearing removes every state")

    torch.manual_seed(0)
    for store_cls in (None, Int8BlockStore):
        params = [torch.nn.Parameter(torch.randn(4, 3)) for _ in range(3)]
        make = lambda ps: Optimizer(AdamW(), [ParamGroup(ps)], 1e-2, **({"store": store_cls()} if store_cls else {}))  # noqa: E731
        first = make(params)
        for _ in range(3):
            for p in params:
                p.grad = torch.randn_like(p)
            first.step()
        saved, steps = first.state_tensors(), first.counters()
        copy = [torch.nn.Parameter(p.detach().clone()) for p in params]
        second = make(copy)
        second.load_state_tensors(saved)
        second.set_counters(steps)
        grads = [torch.randn_like(p) for p in params]
        for ps, opt in ((params, first), (copy, second)):
            for p, g in zip(ps, grads):
                p.grad = g.clone()
            opt.step()
        check(steps == [3] and all(torch.equal(a, b) for a, b in zip(params, copy)),
              f"an optimizer given back its state and step counts takes the same next step ({store_cls.__name__ if store_cls else 'float32'} state)")
    raises(ValueError, lambda: make([torch.nn.Parameter(torch.randn(2, 2))]).load_state_tensors(saved), "state from another layout is refused", "does not fit")

    weight = torch.nn.Parameter(torch.zeros(3))
    kept = PowerEma([weight], [0.1])
    for step in range(1, 11):
        with torch.no_grad():
            weight.fill_(float(step))
        kept.update(step)
    tensors_, meta = kept.state()
    again = PowerEma([weight], [0.1])
    again.restore(tensors_, meta)
    for step in (11, 12):
        with torch.no_grad():
            weight.fill_(float(step))
        kept.update(step)
        again.update(step)
    check(torch.equal(kept.values(0)[0], again.values(0)[0]) and again.updates == 12, "a restored weight average goes on as if it had never stopped")
    raises(ValueError, lambda: PowerEma([weight], [0.05]).restore(tensors_, meta), "averages of other widths are refused", "widths")


if __name__ == "__main__":
    run(main, muon_rule, step_summary_keeps_every_metric, gradient_alignment, power_average, resumable_state)
