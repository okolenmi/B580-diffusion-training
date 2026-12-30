"""The Compare API over real picture folders written by the node's own store: rows match by prompt, seed and strength, and a vote stays with its pictures."""

from __future__ import annotations

import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlencode

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.bootstrap import build_container
from backend.config import Settings
from backend.presentation.app import create_app
from backend.tests.support import asgi_request, check, finish
from engine.generate.recipe import Image, ImageStore, Recipe


def write(folder: Path, rounds: dict, shade: int, cfg: float = 6.0) -> None:
    """A run's samples: for every step one picture of each (prompt, strength)."""
    store = ImageStore(folder)
    for step, subjects in rounds.items():
        for index, (prompt, strength) in enumerate(subjects):
            recipe = Recipe(prompt=prompt, seed=5, strength=strength, cfg=cfg)
            pixels = torch.full((3, 16, 16), (shade + step + index) % 255, dtype=torch.uint8)
            store.save(Image(recipe, pixels, {"step": step, "model": "base.safetensors", "recipe": asdict(recipe)}), f"step{step:06d}_{index:02d}")


def main() -> None:
    root = Path(tempfile.mkdtemp())
    subjects = [("a cat", 1.0), ("a dog", 1.0), ("a cat", -1.0)]
    write(root / "output" / "samples" / "first", {0: subjects, 100: subjects}, 10)
    write(root / "output" / "samples" / "second", {0: subjects, 100: subjects[:2]}, 60, cfg=5.0)
    (root / "output" / "other").mkdir()
    (root / "output" / "other" / "index.json").write_text('{"not": "a picture list"}')
    app = create_app(build_container(Settings(project_root=root, db_path=root / "b.db")).services)

    def call(path: str, method: str = "GET", body: dict | None = None, **query):
        url = "/api/v1/compare" + path + ("?" + urlencode(query, doseq=True) if query else "")
        status, headers, payload = asgi_request(app, url, method=method, json_body=body)
        return status, payload, headers

    status, found, _ = call("/folders", root="output")
    check(status == 200 and found == {"folders": ["samples/first", "samples/second"]}, f"the picture folders under a root are listed ({found})")
    check(call("/folders", root="nowhere")[1] == {"folders": []} and call("/folders", root=" ")[0] == 422, "a missing root has none, an empty name is refused")

    both = {"root": "output", "folder": ["samples/first", "samples/second"]}
    status, view, _ = call("/pictures", **both)
    rows = {(r["prompt"], r["strength"]): r for r in view["rows"]}
    check(status == 200 and [c["step"] for c in view["columns"]] == [100, 100] and view["columns"][0]["steps"] == [0, 100], "each run shows its latest round")
    check(set(rows) == set(subjects) and rows[("a cat", -1.0)]["pictures"][1] is None and all(rows[("a cat", 1.0)]["pictures"]),
          "a row for every prompt, seed and strength, with a gap where a run has no picture")
    check(view["differing"] == ["cfg"], f"settings that differ besides the run are named ({view['differing']})")
    check([c["step"] for c in call("/pictures", **both, step=0)[1]["columns"]] == [0, 0], "an earlier round can be chosen")
    check(call("/pictures", root="output", folder=["samples/first", "samples/first"])[0] == 422, "a folder cannot be compared with itself")

    row = rows[("a cat", 1.0)]
    first, second = (p["id"] for p in row["pictures"])
    check(row["vote"] is None, "nothing is voted yet")
    check(call("/votes", "POST", {"pair": [first, second], "better": second})[0] == 204, "a vote is taken")

    def voted(folders: list[str]) -> dict:
        return {r["prompt"]: r["vote"] for r in call("/pictures", root="output", folder=folders)[1]["rows"] if r["strength"] == 1.0}

    check(voted(both["folder"]) == {"a cat": second, "a dog": None} and voted(both["folder"][::-1])["a cat"] == second, "it is kept, in either order of the runs")
    check(call("/votes", "POST", {"pair": [first, second], "better": "x"})[0] == 422 and call("/votes", "POST", {"pair": [first, first]})[0] == 422,
          "a vote that is not about these two pictures is refused")

    write(root / "output" / "samples" / "second", {100: subjects[:2]}, 90)
    check(voted(both["folder"])["a cat"] is None, "a picture made again is a new picture: the old vote does not follow it")
    call("/votes", "POST", {"pair": [first, second], "better": None})

    picture = row["pictures"][0]
    status, _, headers = call("/picture", root="output", folder=picture["folder"], file=picture["file"])
    check(status == 200 and headers.get("content-type") == "image/png", "a listed picture is served")
    check(all(call("/picture", root="output", folder=f, file=name)[0] == 404 for f, name in
              (("samples/first", "index.json"), ("samples/first", "../second/" + picture["file"]), ("..", picture["file"]), ("samples/ghost", picture["file"]))),
          "nothing but a listed picture inside the root is served")
    finish()


if __name__ == "__main__":
    main()
