"""Acceptance: Training Samples, the same prompts drawn while a model trains and kept side by side.

    python -m tests.check_samples

By part: the grid and its sheet, the decoder that falls back to tiles, the order in which the card is cleared for a round. Then a tiny training
graph on the CPU with the node in it: what it writes, what the page is told, that training is not changed by being looked at, that a failed
round never ends the run, and that a stop ends it cleanly.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image as PILImage

from data.store import DatasetStore
from engine.generate.artifacts import ArtifactFolder, Shown
from engine.generate.decoding import LatentDecoder
from engine.generate.grid import ImageGrid, SheetPainter
from engine.generate.progress import ProgressSampler, Subject
from engine.generate.recipe import Image, ImageStore, Recipe
from .check_data import make_images
from .check_pipeline import execute as pipeline_execute, graph
from .pipeline_nodes import TinyFamily
from .support import check, raises, run

PROMPTS = "a red fox|a blue cat"


def filled(value: int) -> torch.Tensor:
    return torch.full((3, 16, 24), value, dtype=torch.uint8)


def grid_columns() -> None:
    board = ImageGrid(["a red fox · seed 0", "a blue cat · seed 0"], ["a red fox, whole prompt · seed 0", "a blue cat, whole prompt · seed 0"])
    shown = lambda name: Shown(f"n/{name}.jpg", f"n/{name}_full.jpg")  # noqa: E731
    board.add(0, [filled(10), filled(20)], [shown("s0_0"), shown("s0_1")])
    board.add(5, [filled(30), filled(40)], [shown("s5_0"), shown("s5_1")])
    board.add(5, [filled(31), filled(41)], [shown("s5_0b"), shown("s5_1b")])
    payload = board.payload()
    check(payload["columns"] == [0, 5] and [r["label"] for r in payload["rows"]] == ["a red fox · seed 0", "a blue cat · seed 0"],
          f"a column for every step and a row for every subject ({payload['columns']})")
    check([r["title"] for r in payload["rows"]] == ["a red fox, whole prompt · seed 0", "a blue cat, whole prompt · seed 0"], "a row carries its whole prompt next to the cut label")
    check([r["cells"] for r in payload["rows"]] == [[asdict(shown("s0_0")), asdict(shown("s5_0b"))], [asdict(shown("s0_1")), asdict(shown("s5_1b"))]],
          "a step drawn again replaces its column instead of adding one")


def shown_pictures() -> None:
    """The page gets a small picture for the grid and the whole one for the click, and both are pruned together."""
    with tempfile.TemporaryDirectory() as raw:
        folder = ArtifactFolder(raw)
        shown = folder.put_shown("n", "step000010_00", torch.randint(0, 255, (3, 1024, 768), dtype=torch.uint8))
        small, full = (PILImage.open(Path(raw) / name).size for name in (shown.path, shown.full))
        check(small == (384, 512) and full == (768, 1024), f"a grid cell is fitted into 512 and a click opens the whole picture ({small}, {full})")
        with mock.patch.object(ArtifactFolder, "THUMB_KEEP", 2):
            for index in range(1, 4):
                folder.put_shown("n", f"step{index:06d}_00", torch.full((3, 8, 8), index * 20, dtype=torch.uint8))
        names = sorted(p.name for p in (Path(raw) / "n").iterdir())
        check(len(names) == 4 and sum(n.endswith("_full.jpg") for n in names) == 2, f"the small and the whole pictures are kept in the same number ({names})")


def sheet_layout() -> None:
    board = ImageGrid(["a red fox · seed 0", "a blue cat · seed 0"])
    board.add(0, [filled(10), filled(20)], [None, None])
    board.add(5, [filled(30), filled(41)], [None, None])
    sheet = SheetPainter().paint(board)
    gap, head, wide = SheetPainter.GAP, SheetPainter.HEAD, SheetPainter.LABEL_WIDTH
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


class RecordingResidency:
    """Stands in for the residency: says when the card is cleared for a visit and when it is given back."""

    def __init__(self, log: list[str]):
        self.log = log

    @contextmanager
    def aside(self, why: str, *, lend: bool) -> Iterator[list[str]]:
        self.log.append(f"aside {why} lend={lend}")
        try:
            yield []
        finally:
            self.log.append(f"back {why}")

    def after_side_passes(self, why: str) -> None:
        self.log.append("settled")


def visit_order() -> None:
    """The model leaves the card before the VAE is loaded and returns after it is released, whatever happens in between."""
    log: list[str] = []

    class Vae:
        def decode(self, latents: torch.Tensor) -> torch.Tensor:
            log.append("decode")
            return torch.zeros(1, 3, 16, 16, dtype=torch.uint8)

        def release(self) -> None:
            log.append("release")

    def load_vae() -> Vae:
        log.append("load vae")
        return Vae()

    def latents(denoiser, encoding, recipes) -> torch.Tensor:
        log.append("denoise")
        return torch.zeros(1, 4, 2, 2)

    stopped = mock.Mock(return_value=False)
    denoising = mock.Mock(device="cpu", should_stop=stopped, latents=mock.Mock(side_effect=latents))
    subjects = [Subject(mock.Mock(), Recipe(prompt="a red fox", seed=1))]
    model = mock.MagicMock()
    sampler = ProgressSampler(denoising, subjects, load_vae, RecordingResidency(log))
    images = sampler.draw(model, 3)
    check(images is not None and images[0].meta["step"] == 3 and images[0].pixels.shape == (3, 16, 16), "a round gives one picture for every subject")
    check(log == ["aside drawing training samples lend=False", "denoise", "aside decoding training samples lend=True", "load vae", "decode", "release",
                  "back decoding training samples", "back drawing training samples", "settled"],
          f"the VAE is loaded only once the model has left the card, and everything is back after it is gone ({log})")

    log.clear()
    denoising.latents.side_effect = InterruptedError()
    check(sampler.draw(model, 4) is None and log[-2:] == ["back drawing training samples", "settled"], f"a stop gives no round and still gives the card back ({log})")
    log.clear()
    denoising.latents.side_effect = latents
    stopped.side_effect = lambda: "denoise" in log  # asked for while the picture is being drawn: the VAE must not be loaded
    said: list[str] = []
    check(ProgressSampler(denoising, subjects, load_vae, RecordingResidency(log), said.append).draw(model, 6) is None and "load vae" not in log,
          f"a stop asked for after the denoising skips the VAE ({log})")
    check(len(said) == 1 and log[-2:] == ["back drawing training samples", "settled"], f"and says it is putting the card back ({said}, {log})")
    stopped.side_effect = None
    log.clear()
    vae_failure = mock.Mock(side_effect=RuntimeError("no vae"))
    raises(RuntimeError, lambda: ProgressSampler(denoising, subjects, vae_failure, RecordingResidency(log)).draw(model, 5), "a failing decode is passed on", "no vae")
    check(log[-3:] == ["back decoding training samples", "back drawing training samples", "settled"], f"and the card is given back all the same ({log})")


def strength_rows() -> None:
    """A round can draw every picture at several adapter strengths: one subject each, the gate set to that strength while it is drawn."""
    seen: list[list[float] | None] = []
    gate = SimpleNamespace(value=None)

    @contextmanager
    def override(value):
        gate.value = value
        try:
            yield
        finally:
            gate.value = None

    class Vae:
        def decode(self, latents):
            return torch.zeros(1, 3, 16, 16, dtype=torch.uint8)

        def release(self) -> None:
            pass

    denoising = mock.Mock(device="cpu", should_stop=lambda: False,
                          latents=mock.Mock(side_effect=lambda denoiser, encoding, recipes: seen.append(None if gate.value is None else gate.value.tolist()) or torch.zeros(1, 4, 2, 2)))
    encoding = SimpleNamespace(prompt="a red fox", negative_prompt="")
    subjects = Subject.lineup([encoding], Recipe(prompt="", seed=1), 2, (-1.0, 0.0, 1.0))
    check([(s.recipe.seed, s.strength) for s in subjects] == [(1, -1.0), (1, 0.0), (1, 1.0), (2, -1.0), (2, 0.0), (2, 1.0)], "a prompt gives a row for every seed and strength")
    check(subjects[0].label.endswith("seed 1 · strength -1"), f"the row says its strength ({subjects[0].label})")
    check(Subject.lineup([encoding], Recipe(prompt="", seed=1), 1)[0].label.endswith("seed 1") and Subject.lineup([encoding], Recipe(prompt="", seed=1), 1)[0].strength is None,
          "without strengths a row is the adapter as saved")
    model = mock.MagicMock()
    model.gate.override = override
    ProgressSampler(denoising, subjects, lambda: Vae(), None).draw(model, 1)
    check(seen == [[-1.0], [0.0], [1.0], [-1.0], [0.0], [1.0]], f"each picture is drawn with the gate at its strength ({seen})")


def distinct_pictures() -> None:
    """Pictures made from one recipe (held-out crops, equal prompts) are written to files of their own, so a page shows each of them."""
    with tempfile.TemporaryDirectory() as raw:
        images = [Image(Recipe(prompt="same"), torch.full((3, 8, 8), 40 * k, dtype=torch.uint8), {}) for k in range(3)]
        paths = ArtifactFolder(Path(raw)).put("node", images)
        check(len(set(paths)) == 3 and all((Path(raw) / p).is_file() for p in paths), f"three pictures of one recipe give three files ({paths})")
        again = ArtifactFolder(Path(raw)).put("node", images)
        check(again == paths, "the same pictures keep their names")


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
        unwatched, _ = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors"))
        shutil.rmtree(tmp / "out", ignore_errors=True)
        execute(store, art, sampled(tmp))
        watched, _ = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors"))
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
    run(grid_columns, shown_pictures, sheet_layout, decoder, visit_order, strength_rows, distinct_pictures, files_and_frames, training_unchanged, failed_round, stop_request)
