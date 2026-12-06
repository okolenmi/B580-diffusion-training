"""Per-image noise ranges: what the library stores, how the Noiser confines draws to an image's window (hard and soft edges),
how the soft weight reaches the loss, and a short run that carries ranges from the dataset to the step."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from data.images import SizePolicy
from data.library import COVERAGE_BINS, ImageLibrary
from data.noise import NoiseWindows, Noiser, TimestepPolicy
from engine.step.loss import extra_weights
from .check_data import build, make_images
from .check_pipeline import execute, graph
from .pipeline_nodes import TinyFamily
from .support import check, raises, run
from data.store import DatasetStore


def library_checks() -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        (tmp / "images").mkdir()
        make_images(tmp / "images")
        library = ImageLibrary(tmp / "lib.sqlite")
        library.ingest(tmp / "images")
        ids = list(library.snapshot().ids)
        check(library.noise_coverage()["ranged"] == 0 and library.noise_coverage()["bins"] == [len(ids)] * COVERAGE_BINS,
              "without ranges every part of the scale is covered by every image")
        library.set_ranges(ids[:2], 0.0, 0.7)
        library.set_ranges(ids[2:3], 0.4, 1.0)
        raises(ValueError, lambda: library.set_ranges(ids[:1], 0.8, 0.3), "an inverted range is refused")
        snapshot = library.snapshot()
        check(snapshot.ranges == {ids[0]: (0.0, 0.7), ids[1]: (0.0, 0.7), ids[2]: (0.4, 1.0)}, f"the snapshot carries the ranges ({snapshot.ranges})")
        coverage = library.noise_coverage()
        check(coverage["ranged"] == 3 and coverage["bins"][0] == len(ids) - 1 and coverage["bins"][-1] == len(ids) - 2
              and coverage["bins"][COVERAGE_BINS // 2] == len(ids),
              f"bins count the images whose range reaches them ({coverage['bins']})")
        rows = {r["id"]: r["range"] for r in library.page(limit=10)}
        check(rows[ids[0]] == [0.0, 0.7] and rows[ids[3]] is None, f"a page row shows the range, or None ({rows[ids[0]]}, {rows[ids[3]]})")
        library.set_ranges(ids[:2], None)
        library.set_ranges(ids[2:3], 0.0, 1.0)
        check(library.snapshot().ranges == {} and library.noise_coverage()["ranged"] == 0, "None or the whole scale takes a range away")
        library.set_ranges(ids[:1], 0.1, 0.5)
        library.close()
        reopened = ImageLibrary(tmp / "lib.sqlite")
        check(reopened.snapshot().ranges == {ids[0]: (0.1, 0.5)}, "ranges survive reopening")
        reopened.close()


def noiser_checks() -> None:
    objective = TinyFamily().objective("eps", False)
    x0 = torch.zeros(6, 1, 2, 2)
    plain = Noiser(objective)
    ranges = [(0.0, 0.3)] * 3 + [None] * 3  # clean fraction 0..0.3 is the noisiest 30% of the scale
    ignored = plain(x0, torch.Generator().manual_seed(1), ranges=ranges)
    same = plain(x0, torch.Generator().manual_seed(1))
    check(torch.equal(ignored["t"], same["t"]) and "weight" not in ignored, "without the addon the ranges change nothing")

    hard = Noiser(objective, windows=NoiseWindows())
    seen = torch.cat([hard(x0, torch.Generator().manual_seed(s), ranges=ranges)["t_frac"] for s in range(40)]).view(40, 6)
    check(bool((seen[:, :3] >= 0.7 - 1e-6).all()), f"clean fraction 0..0.3 keeps the first three images at the noisy 30% ({seen[:, :3].min():.3f})")
    check(float(seen[:, 3:].min()) < 0.3 and float(seen[:, 3:].max()) > 0.7, "images without a range keep the whole scale")
    check("weight" not in hard(x0, torch.Generator().manual_seed(1), ranges=ranges), "hard edges add no loss weight")

    for mode in ("uniform", "low", "high", "logit"):
        shaped = Noiser(objective, TimestepPolicy(mode=mode), windows=NoiseWindows())
        got = torch.cat([shaped(x0, torch.Generator().manual_seed(s), ranges=[(0.5, 0.9)] * 6)["t_frac"] for s in range(20)])
        check(bool(((got >= 0.1 - 0.002) & (got <= 0.5 + 0.002)).all()), f"mode {mode}: draws stay inside a narrow window ({got.min():.3f}..{got.max():.3f})")

    regional = Noiser(objective, TimestepPolicy(regions=3, layout="strata"), windows=NoiseWindows())
    batch = regional(torch.zeros(6, 1, 2, 2), torch.Generator().manual_seed(2), 3, [(0.0, 0.3), (0.5, 1.0)] * 3)
    frac = batch["t_frac"].view(3, 2)
    check(bool((frac[:, 0] >= 0.7 - 0.002).all()) and bool((frac[:, 1] <= 0.5 + 0.002).all()) and bool((frac[0, 0] < frac[1, 0]) & (frac[1, 0] < frac[2, 0])),
          f"regions spread over each image's own window, in order ({frac.tolist()})")

    picked = Noiser(objective, TimestepPolicy(values=(100.0, 900.0)), windows=NoiseWindows())
    got = torch.cat([picked(x0, torch.Generator().manual_seed(s), ranges=[(0.4, 0.6)] * 6)["t_frac"] for s in range(10)])
    check(bool(((got >= 0.4 - 0.002) & (got <= 0.6 + 0.002)).all()), "values that miss the window are replaced by draws from it")

    raises(ValueError, lambda: NoiseWindows(0.8), "a soft edge wider than half the scale is refused")


def soft_edge_checks() -> None:
    windows = NoiseWindows(0.2)
    hard = windows.bounds([(0.0, 0.5), None])  # clean 0..0.5 is the noisy half: fractions 0.5..1
    wide = windows.widened(hard)
    check(torch.allclose(hard, torch.tensor([[0.5, 1.0], [0.0, 1.0]])) and torch.allclose(wide, torch.tensor([[0.3, 1.0], [0.0, 1.0]])),
          f"windows widen by the soft edge and stop at the ends of the scale ({wide.tolist()})")
    t = torch.tensor([0.3, 0.4, 0.5, 0.75, 0.2])
    weight = windows.weights(t, hard[:1].expand(5, 2), wide[:1].expand(5, 2))
    check(weight[0] == 0 and 0 < weight[1] < 1 and weight[2] == 1 and weight[3] == 1 and weight[4] == 0,
          f"1 inside, fading to 0 at the widened edge ({weight.tolist()})")

    objective = TinyFamily().objective("eps", False)
    noiser = Noiser(objective, windows=windows)
    batch = noiser(torch.zeros(4, 1, 2, 2), torch.Generator().manual_seed(3), ranges=[(0.0, 0.5)] * 2 + [None] * 2)
    check(batch["weight"].shape == (4,) and bool((batch["weight"][2:] == 1).all()) and bool((batch["t_frac"][:2] >= 0.3 - 0.002).all()),
          f"a soft edge attaches a weight per sample, 1 for images without a range ({batch['weight'].tolist()})")
    bare = noiser(torch.zeros(2, 1, 2, 2), torch.Generator().manual_seed(3))
    check(bool((bare["weight"] == 1).all()), "batches without ranges still carry the weight, so a captured step keeps its shape")


def loss_checks() -> None:
    inputs = SimpleNamespace(x_t=torch.zeros(3, 1, 2, 2), t_frac=torch.tensor([0.1, 0.5, 0.9]), weight=None)
    check(extra_weights(inputs) is None, "no balance and no weight: no extra multiplier")
    inputs.weight = torch.tensor([1.0, 0.5, 0.0])
    check(torch.equal(extra_weights(inputs), inputs.weight), "the soft weight alone is the multiplier")
    balance = SimpleNamespace(weights_for=lambda t: torch.tensor([2.0, 2.0, 2.0]))
    check(torch.equal(extra_weights(inputs, balance), torch.tensor([2.0, 1.0, 0.0])), "balance and soft weight multiply")
    idle = SimpleNamespace(weights_for=lambda t: None)
    inputs.weight = None
    check(torch.equal(extra_weights(inputs, idle), torch.ones(3)), "a balance with nothing to weigh yet still gives ones")


def has_windows(doc) -> bool:
    return "NoiseWindowsAddon" in repr(doc.as_dict())


def flow_checks() -> None:
    """Ranges set on images reach the Batcher through the latent set, and a run with the addon finishes."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        library, images, cache, _, _, _, _, _, _ = build(tmp)
        first = images.ids[0]
        library.set_ranges([first], 0.0, 0.4)
        ranged = library.snapshot()
        view = cache.view(ranged, SizePolicy(base=64, mode="fit", multiple=8))
        check(view.ranges == {first: (0.0, 0.4)}, f"the latent set carries the image's range ({view.ranges})")
        library.close()

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        (tmp / "images").mkdir()
        make_images(tmp / "images")
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(tmp / "images")
        library.set_ranges(list(library.snapshot().ids)[:3], 0.0, 0.5)
        library.close()
        doc = graph(tmp, steps=4, save_every=1000, range_soft=0.1)
        _, outcome, trace = execute(store, doc)
        metrics = [f["summary"]["metrics"] for _, f in trace.frames if f.get("name") == "step_finished"]
        check(outcome.ok and len(metrics) == 4, f"a run with ranges and a soft edge finishes ({outcome.error})")
        plain = graph(tmp, steps=2, save_every=1000)
        check(has_windows(doc) and not has_windows(plain), "only the graph made with the option has the windows addon")


if __name__ == "__main__":
    run(library_checks, noiser_checks, soft_edge_checks, loss_checks, flow_checks)
