"""What the CPU stand-ins cannot say, on the real card, with tiny models.

    python -m tests.check_card                    # the default parts: engine, profile
    python -m tests.check_card graph numerics     # the named parts instead
    TESTS_CARD=off python run_tests.py            # leave the card alone
    TESTS_CARD=cpu python -m tests.check_card engine profile graph numerics   # try the parts on the host (no graph, no kernels)

Parts: ``engine`` (steps, and the losses against the host's), ``profile`` (a profiled window with real kernels), ``graph`` (capture and replay
against eager), ``numerics`` (the acceptance lab's checks, ``python -m accept numerics --tiny``). ``graph`` and ``numerics`` are not in the default
run: they change the card's state the most (a captured graph's memory pool, a pattern over a block of device memory, pinned transfers), and
nothing yet shows that a run of each leaves the card as it was; the owner names them. A machine without a card passes, saying so.
It asks whether the code paths work and agree with the host, not how fast they are. ``tests.run_all`` runs it alone, after the other scripts.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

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


PARTS = {"engine": engine, "profile": profiled_window, "graph": graph_replay, "numerics": numerics}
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
