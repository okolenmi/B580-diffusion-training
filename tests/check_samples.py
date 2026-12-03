"""Acceptance: Training Samples, the same prompts drawn while a model trains and kept side by side.

    python -m tests.check_samples

The parts (the grid and its sheet, the decoder that falls back to tiles) and then a tiny training graph on the CPU with the node in it:
what it writes, what the page is told, that training is not changed by being looked at, and that a failed round never ends the run.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from unittest import mock

import torch
from PIL import Image as PILImage

from data.store import DatasetStore
from engine.generate.artifacts import ArtifactFolder
from engine.generate.decoding import LatentDecoder
from engine.generate.progress import ProgressBoard, ProgressSampler
from engine.generate.recipe import ImageStore
from .check_data import make_images
from .check_pipeline import execute as pipeline_execute, graph
from .pipeline_nodes import TinyFamily
from .support import check, raises, run

PROMPTS = "a red fox|a blue cat"


def grid() -> None:
    def pixels(value: int) -> torch.Tensor:
        return torch.full((3, 16, 24), value, dtype=torch.uint8)

    board = ProgressBoard(["a red fox · seed 0", "a blue cat · seed 0"])
    board.add(0, [pixels(10), pixels(20)], ["n/s0_0.jpg", "n/s0_1.jpg"])
    board.add(5, [pixels(30), pixels(40)], ["n/s5_0.jpg", "n/s5_1.jpg"])
    board.add(5, [pixels(31), pixels(41)], ["n/s5_0b.jpg", "n/s5_1b.jpg"])
    payload = board.payload()
    check(payload["columns"] == [0, 5] and [r["label"] for r in payload["rows"]] == ["a red fox · seed 0", "a blue cat · seed 0"],
          f"a column for every step and a row for every subject ({payload['columns']})")
    check([r["cells"] for r in payload["rows"]] == [["n/s0_0.jpg", "n/s5_0b.jpg"], ["n/s0_1.jpg", "n/s5_1b.jpg"]],
          "a step drawn again replaces its column instead of adding one")
    sheet = board.sheet()
    gap, head, wide = board.GAP, board.HEAD, board.LABEL_WIDTH
    check(sheet.size == (wide + 2 * (24 + gap) + gap, head + 2 * (16 + gap) + gap), f"the sheet holds every picture ({sheet.size})")
    check(sheet.getpixel((wide + gap + 1, head + gap + 1)) == (10, 10, 10) and sheet.getpixel((wide + 2 * gap + 24 + 1, head + 2 * gap + 16 + 1)) == (41, 41, 41),
          "each picture sits where its step and subject say")


def decoder() -> None:
    seen: list[tuple[int, int]] = []
    room = {"made": False}

    def decode(latents: torch.Tensor) -> torch.Tensor:
        seen.append(tuple(latents.shape[-2:]))
        if latents.shape[-1] > 64 and not room["made"]:
            raise RuntimeError("XPU out of memory")
        return torch.zeros(1, 3, latents.shape[-2] * 8, latents.shape[-1] * 8, dtype=torch.uint8)

    big = torch.zeros(1, 4, 16, 128)
    check(LatentDecoder(decode)(torch.zeros(1, 4, 8, 8)).shape[-1] == 64 and seen == [(8, 8)], "a picture that fits is decoded whole")
    seen.clear()
    tiled = LatentDecoder(decode)(big)
    check(tiled.shape[-2:] == (128, 1024) and seen[0] == (16, 128) and all(w <= 64 for _, w in seen[1:]),
          f"one that does not fit is decoded in tiles when nothing can make room ({len(seen)} calls)")
    seen.clear()
    LatentDecoder(decode, make_room=lambda: False)(big)
    check(len(seen) > 2, "room that could not be made leaves the tiles")
    seen.clear()

    def make_room() -> bool:
        room["made"] = True
        return True

    whole = LatentDecoder(decode, make_room)(big)
    check(seen == [(16, 128), (16, 128)] and whole.shape[-1] == 1024, f"with room made the whole picture is tried once more ({seen})")
    raises(ValueError, lambda: LatentDecoder(mock.Mock(side_effect=ValueError("bad latents")))(big), "an error that is not about memory is not hidden by tiles", "bad latents")


def execute(store: DatasetStore, art: ArtifactFolder, doc, stop_after: int | None = None):
    return pipeline_execute(store, doc, stop_after=stop_after, services={"artifacts": art})


def training_run() -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        library.close()
        art = ArtifactFolder(tmp / "art")
        samples = dict(samples_every=2, samples_prompts=PROMPTS, samples_seeds=2, samples_steps=2)
        doc = graph(tmp, 4, **samples)
        check(sum(n.class_name == "EncodePromptNode" for n in doc.nodes) == 2, "the starter makes one Encode Prompt for each sample prompt")
        validation, outcome, trace = execute(store, art, doc)
        check(validation.ok and outcome.ok and not outcome.stopped, f"the graph with Training Samples validates and runs ({[i.message for i in validation.errors][:2]}, {outcome.error})")
        folder = tmp / "out" / "samples" / "toy"
        pngs = sorted(p.name for p in folder.glob("step*.png"))
        check(len(pngs) == 3 * 4 and pngs[0].startswith("step000000_00_seed0") and pngs[-1].startswith("step000004_03_seed1"),
              f"the start, step 2 and step 4 are drawn, four pictures each, as files ({len(pngs)}: {pngs[:2]} ... {pngs[-1:]})")
        meta = ImageStore.read_meta(folder / pngs[0])
        check(meta["step"] == 0 and meta["recipe"]["prompt"] == "a red fox" and meta["recipe"]["seed"] == 0, "a picture carries the step and the recipe that made it")
        sheet = PILImage.open(folder / "sheet.png")
        check(sheet.size[0] > ProgressBoard.LABEL_WIDTH + 3 * 64, f"the sheet holds the three columns ({sheet.size})")
        frames = [f for s, f in trace.frames if s.startswith("node:") and "grid" in f]
        last = frames[-1]["grid"]
        check([f["step"] for f in frames] == [0, 2, 4] and last["columns"] == [0, 2, 4] and len(last["rows"]) == 4 and all(len(r["cells"]) == 3 for r in last["rows"]),
              f"the page is told the whole grid after every round ({[f['step'] for f in frames]}, {last['columns']})")
        check(all((tmp / "art" / path).is_file() for r in last["rows"] for path in r["cells"]), "every cell of the grid is a picture the page can fetch")
        check(frames[0]["grid"]["columns"] == [0] and frames[1]["grid"]["columns"] == [0, 2], "an earlier frame holds only the rounds drawn by then")

        shutil.rmtree(tmp / "out", ignore_errors=True)
        plain = execute(store, art, graph(tmp, 4))[1]
        unwatched, _ = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors"))
        shutil.rmtree(tmp / "out", ignore_errors=True)
        execute(store, art, doc)
        watched, _ = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors"))
        check(plain.ok and unwatched.keys() == watched.keys() and all(torch.equal(unwatched[k], watched[k]) for k in unwatched),
              "drawing samples leaves training exactly as it was: the same adapter comes out")

        shutil.rmtree(tmp / "out", ignore_errors=True)
        with mock.patch.object(ProgressSampler, "draw", side_effect=RuntimeError("XPU out of memory")) as draw:
            _, failed, trace = execute(store, art, doc)
        said = [f["message"] for s, f in trace.frames if s == "warning" and "Training Samples" in f.get("message", "")]
        check(failed.ok and draw.call_count == 1 and len(said) == 1 and "Draw smaller" in said[0] and trace.steps() == 4,
              f"a round the card cannot draw ends the samples, not the run, and says why ({failed.error}, {draw.call_count} tries, {said})")

        shutil.rmtree(tmp / "out", ignore_errors=True)
        _, stopped, _ = execute(store, art, doc, stop_after=1)
        check(stopped.ok and stopped.stopped, f"a stop request during a run with samples ends it cleanly ({stopped.error})")


if __name__ == "__main__":
    run(grid, decoder, training_run)
