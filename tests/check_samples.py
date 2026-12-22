"""Acceptance: Training Samples, the same prompts drawn while a model trains and kept side by side.

    python -m tests.check_samples

A tiny training graph on the CPU with the node in it: what it writes, what the page is told, that training is not changed by being looked at, that a failed
round never ends the run, and that a stop ends it cleanly.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import torch
from PIL import Image as PILImage

from data.store import DatasetStore
from engine.generate.artifacts import ArtifactFolder
from engine.generate.grid import SheetPainter
from engine.generate.progress import ProgressSampler
from engine.generate.recipe import ImageStore

from .check_data import make_images
from .check_pipeline import execute as pipeline_execute
from .check_pipeline import graph
from .pipeline_nodes import TinyFamily
from .support import check, run

PROMPTS = "a red fox|a blue cat"


@contextmanager
def workspace() -> Iterator[tuple[Path, DatasetStore, ArtifactFolder]]:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        library.close()
        yield tmp, store, ArtifactFolder(tmp / "art")


def sampled(tmp: Path):
    return graph(tmp, 4, samples_every=2, samples_prompts=PROMPTS, samples_seeds=2, samples_steps=2)


def execute(store: DatasetStore, art: ArtifactFolder, doc, stop_after: int | None = None):
    return pipeline_execute(store, doc, stop_after=stop_after, services={"artifacts": art})


def files_and_frames() -> None:
    with workspace() as (tmp, store, art):
        doc = sampled(tmp)
        check(sum(n.class_name == "EncodePromptNode" for n in doc.nodes) == 2 and sum(n.class_name == "SamplingSettingsNode" for n in doc.nodes) == 1,
              "the starter makes one Encode Prompt for each sample prompt and one Sampling Settings")
        validation, outcome, trace = execute(store, art, doc)
        check(validation.ok and outcome.ok and not outcome.stopped, f"the graph with Training Samples validates and runs ({[i.message for i in validation.errors][:2]}, {outcome.error})")
        folder = tmp / "out" / "samples" / "toy"
        pngs = sorted(p.name for p in folder.glob("step*.png"))
        check(len(pngs) == 3 * 4 and pngs[0].startswith("step000000_00_seed0") and pngs[-1].startswith("step000004_03_seed1"),
              f"the start, step 2 and step 4 are drawn, four pictures each, as files ({len(pngs)}: {pngs[:2]} ... {pngs[-1:]})")
        meta = ImageStore.read_meta(folder / pngs[0])
        check(meta["step"] == 0 and meta["recipe"]["prompt"] == "a red fox" and meta["recipe"]["seed"] == 0, "a picture carries the step and the recipe that made it")
        sheet = PILImage.open(folder / "sheet.png")
        check(sheet.size[0] > SheetPainter.LABEL_WIDTH + 3 * 64, f"the sheet holds the three columns ({sheet.size})")
        frames = [f for s, f in trace.frames if s.startswith("node:") and "grid" in f]
        last = frames[-1]["grid"]
        check([f["step"] for f in frames] == [0, 2, 4] and last["columns"] == [0, 2, 4] and len(last["rows"]) == 4 and all(len(r["cells"]) == 3 for r in last["rows"]),
              f"the page is told the whole grid after every round ({[f['step'] for f in frames]}, {last['columns']})")
        check(all((tmp / "art" / cell[key]).is_file() for r in last["rows"] for cell in r["cells"] for key in ("path", "full")),
              "every cell of the grid is a small picture and a whole one the page can fetch")
        check(frames[0]["grid"]["columns"] == [0] and frames[1]["grid"]["columns"] == [0, 2], "an earlier frame holds only the rounds drawn by then")


def training_unchanged() -> None:
    with workspace() as (tmp, store, art):
        plain = execute(store, art, graph(tmp, 4))[1]
        unwatched = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors")).state
        shutil.rmtree(tmp / "out", ignore_errors=True)
        execute(store, art, sampled(tmp))
        watched = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors")).state
        check(plain.ok and unwatched.keys() == watched.keys() and all(torch.equal(unwatched[k], watched[k]) for k in unwatched),
              "drawing samples leaves training exactly as it was: the same adapter comes out")


def failed_round() -> None:
    with workspace() as (tmp, store, art):
        with mock.patch.object(ProgressSampler, "draw", side_effect=RuntimeError("XPU out of memory")) as draw:
            _, failed, trace = execute(store, art, sampled(tmp))
        said = [f["message"] for s, f in trace.frames if s == "warning" and "Training Samples" in f.get("message", "")]
        check(failed.ok and draw.call_count == 1 and len(said) == 1 and "Draw smaller" in said[0] and trace.steps() == 4,
              f"a round the card cannot draw ends the samples, not the run, and says why ({failed.error}, {draw.call_count} tries, {said})")


def stop_request() -> None:
    with workspace() as (tmp, store, art):
        _, stopped, _ = execute(store, art, sampled(tmp), stop_after=1)
        check(stopped.ok and stopped.stopped, f"a stop request during a run with samples ends it cleanly ({stopped.error})")


if __name__ == "__main__":
    run(files_and_frames, training_unchanged, failed_round, stop_request)
