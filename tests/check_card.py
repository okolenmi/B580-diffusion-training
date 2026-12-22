"""What the CPU stand-ins cannot say, on the real card, with tiny models.

    python -m tests.check_card                    # the default parts: engine, profile
    python -m tests.check_card graph numerics     # the named parts instead
    TESTS_CARD=off python run_tests.py            # leave the card alone
    TESTS_CARD=cpu python -m tests.check_card engine profile graph numerics   # try the parts on the host (no graph, no kernels)

Parts: ``engine`` (steps, and the losses against the host's), ``profile`` (a profiled window with real kernels), ``graph`` (capture and replay
against eager), ``numerics`` (the acceptance lab's checks, ``python -m accept numerics --tiny``), ``sixbit`` (the fused 6-bit dequantizer against
the torch chain, for the frozen base's layer shapes). ``graph``, ``numerics`` and ``sixbit`` are not in the default
run: they change the card's state the most (a captured graph's memory pool, a pattern over a block of device memory, pinned transfers), and
nothing yet shows that a run of each leaves the card as it was; the owner names them. A machine without a card passes, saying so.
It asks whether the code paths work and agree with the host, not how fast they are. ``tests.run_all`` runs it alone, after the other scripts.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from families.general.quantize.sixbit import SixbitFormat
from families.general.quantize.sixbit_backends import make_sixbit_backend
from families.general.quantize.weight import FrozenLinear
from graph.events import StepFinished
from perf.session import PerfSession
from .check_engine import rig
from .support import card, check, run

DEVICE = card()


def losses(events) -> list[float]:
    return [e.metrics["loss"] for e in events if isinstance(e, StepFinished)]


def adopt(target, source) -> None:
    """The adapters start from random values drawn on their own device; the host and the card must start from the same ones."""
    with torch.no_grad():
        for to, now in zip(target.trainable_parameters(), source.trainable_parameters(), strict=True):
            to.copy_(now)


def engine():
    """A few real steps on the card: only the adapters train, every one of them moves, and the losses are what the host computes."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        host, host_adapted, *_, host_events, _ = rig(tmp / "host", steps=3)
        trainer, adapted, denoiser, base, events, _ = rig(tmp / "card", steps=3, device=DEVICE)
        adopt(adapted, host_adapted)
        before = {id(p): p.detach().clone() for p in adapted.trainable_parameters()}
        result = trainer.run()
        host.run()
        check(result.steps_done == 3 and result.last_loss is not None and result.last_loss == result.last_loss, "three steps run on the card and the loss is finite")
        check(all(not torch.equal(before[id(p)], p) for p in adapted.trainable_parameters()), "every adapter parameter received an update")
        check(not [k for k, v in denoiser.model.state_dict().items() if k in base and not torch.equal(v, base[k])], "no base weight changed")
        got, want = losses(events), losses(host_events)
        check(len(got) == len(want) == 3 and all(abs(a - b) <= 1e-2 * abs(b) for a, b in zip(got, want, strict=True)),
              f"the losses agree with the host's ({[f'{x:.4f}' for x in got]} against {[f'{x:.4f}' for x in want]})")
        check(all(p.device.type == torch.device(DEVICE).type for p in adapted.trainable_parameters()), "the adapters live on the card")


def graph_replay():
    """The captured step replays to the adapters an eager run reaches (the trainer's graph mode rests on this)."""
    api = getattr(torch, torch.device(DEVICE).type, None)
    if not hasattr(api, "XPUGraph"):
        print("  SKIP this device cannot capture graphs")
        return
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        eager, a1, *_ = rig(tmp / "eager", steps=12, device=DEVICE)
        replayed, a2, *_ = rig(tmp / "replayed", steps=12, graph_api=api, device=DEVICE)
        adopt(a2, a1)
        eager.run()
        replayed.run()
        check(replayed.graphed.captures >= 1 and replayed.graphed.replays >= 1,
              f"shapes seen often enough are captured and replayed ({replayed.graphed.captures} graphs, {replayed.graphed.replays} replays)")
        gap = max((p - q).abs().max().item() for p, q in zip(a1.trainable_parameters(), a2.trainable_parameters(), strict=True))
        check(gap < 1e-4, f"replayed steps train the same adapters as eager ones (max gap {gap:.1e})")


def profiled_window():
    """The profiler on the card: kernels are read, and the report says its times are the device's."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "report"
        trainer, _, denoiser, *_ = rig(tmp / "run", steps=6, perf=None, device=DEVICE)
        session = PerfSession(denoiser.module(), DEVICE, folder, warmup=2, steps=2, quick_ceilings=True, say=lambda text: None)
        trainer._perf = session
        trainer.run()
        check(session.done and (folder / "report.json").exists(), "the window closed and the report was written")
        report = json.loads((folder / "report.json").read_text())
        on_host = torch.device(DEVICE).type == "cpu"
        check(report["meta"]["device_time_is_host_time"] == on_host, "the report says whether its times are the device's or the host's")
        if not on_host:
            check(report["budget"]["device_ms"] > 0 and report["kernels"] and report["budget"]["utilisation"] is not None, "kernels were read and the step has a utilisation")
        check(abs(sum(c["share"] for c in report["categories"]) - 1.0) < 1e-6, "category shares add up")
        check(not any(m._forward_hooks or m._backward_hooks for m in session.model.modules()), "hooks are removed after the window")


def numerics():
    """The acceptance lab's numeric checks (``python -m accept numerics --tiny``): copies, memory, repeated launches, graph replay, the model checks."""
    from accept.numerics import Context, NumericsRunner, all_checks, counts
    from accept.numerics.base import FAIL, WARN
    from accept.numerics.hardware import TransferRoundtrip

    checks = all_checks()
    for one in checks:
        if isinstance(one, TransferRoundtrip):
            one.SIZES_MB, one.REPEATS = (1, 64), 3  # the pageable and pinned round trips, not the full sweep
    ctx = Context(torch.device(DEVICE), tiny=True)
    findings = NumericsRunner(checks, ctx, say=lambda text: None, cleanup=ctx.release).run()
    for finding in findings:
        if finding.status == FAIL:
            check(False, f"{finding.check}: {finding.name} -- {finding.detail}")
        elif finding.status == WARN:
            print(f"  note {finding.line()}")
    tally = counts(findings)
    check(not tally[FAIL], "no numeric check failed (" + ", ".join(f"{n} {s}" for s, n in tally.items() if n) + ")")


GROUP = 32
LAYERS = ((4096, 1024), (4096, 14336), (14336, 4096))
HEAD = (128256, 4096)
ROWS = 64


def seeded_linear(in_features, out_features):
    """A linear on the card whose weights are a function of its shape, so a rerun is the same."""
    torch.manual_seed(in_features * 10_000 + out_features)
    return nn.Linear(in_features, out_features).to(DEVICE)


def sixbit_timed(function, runs=20, warmup=3):
    """Median of ``runs`` device-timed calls after ``warmup``, with a synchronisation around the region."""
    for _ in range(warmup):
        function()
    torch.xpu.synchronize()
    events = [(torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)) for _ in range(runs)]
    for start, end in events:
        start.record()
        function()
        end.record()
    torch.xpu.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in events)


def sixbit_dequantization(kernel, torch_backend):
    """The kernel against the chain, for every layer shape, in bf16 and fp32."""
    for in_features, out_features in LAYERS:
        stored = torch_backend.quantize(seeded_linear(in_features, out_features).weight, GROUP)
        for dtype in (torch.bfloat16, torch.float32):
            want = torch_backend.dequant(*stored, GROUP, dtype)
            got = kernel.dequant(*stored, GROUP, dtype)
            check(torch.equal(got, want), f"dequantize {out_features}x{in_features} {dtype} equals the torch chain")


def sixbit_module(kernel, torch_backend):
    """A 6-bit linear with the kernel against the same module with the chain, 64 rows."""
    original = seeded_linear(4096, 1024)
    x = torch.randn(ROWS, 4096, device=DEVICE).to(torch.bfloat16)
    fused = FrozenLinear(original, SixbitFormat(kernel))
    eager = FrozenLinear(original, SixbitFormat(torch_backend))
    check(torch.equal(fused(x), eager(x)), f"a 6-bit linear over {ROWS} activation rows equals the torch backend")


def sixbit_head(kernel, torch_backend):
    """The language-model head; its last rows are where a wrapped 32-bit row offset would show."""
    out_features, in_features = HEAD
    weight = torch.randn(out_features, in_features, device=DEVICE).to(torch.bfloat16)
    stored = torch_backend.quantize(weight, GROUP)
    del weight
    want = torch_backend.dequant(*(t[-16:] for t in stored), GROUP, torch.bfloat16)
    got = kernel.dequant(*stored, GROUP, torch.bfloat16)
    check(torch.equal(got[-16:], want), f"the {out_features}x{in_features} head's last 16 rows equal the torch chain")


def sixbit_notes(torch_backend, kernel):
    """One dequantization of a 14336 x 4096 weight for each backend, printed as a note."""
    stored = torch_backend.quantize(seeded_linear(4096, 14336).weight, GROUP)
    chain = sixbit_timed(lambda: torch_backend.dequant(*stored, GROUP, torch.bfloat16))
    fused = sixbit_timed(lambda: kernel.dequant(*stored, GROUP, torch.bfloat16))
    print(f"  note dequantize 14336x4096 bf16: torch {chain:.3f} ms, kernel {fused:.3f} ms")


def sixbit():
    """The fused 6-bit kernel against the torch chain on the card (a backend that cannot build reports why)."""
    kernel = make_sixbit_backend("xpu_kernels", DEVICE)
    torch_backend = make_sixbit_backend("torch", DEVICE)
    sixbit_dequantization(kernel, torch_backend)
    sixbit_module(kernel, torch_backend)
    sixbit_head(kernel, torch_backend)
    sixbit_notes(torch_backend, kernel)


PARTS = {"engine": engine, "profile": profiled_window, "graph": graph_replay, "numerics": numerics, "sixbit": sixbit}
DEFAULT = ("engine", "profile")


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(DEFAULT)
    if unknown := [name for name in wanted if name not in PARTS]:
        sys.exit(f"unknown part {unknown}; choose from {', '.join(PARTS)}")
    if DEVICE is None:
        print("no card here (no XPU, or TESTS_CARD=off): skipped")
    else:
        print(f"device: {DEVICE}; parts: {', '.join(wanted)}")
        run(*[PARTS[name] for name in wanted])
