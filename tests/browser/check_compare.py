"""The Compare page in a real browser: find two runs' pictures, put them side by side, vote on them blind with the keyboard and see the score."""

from __future__ import annotations

import os
from dataclasses import asdict

import torch

from engine.generate.recipe import Image, ImageStore, Recipe
from tests.support import check, finish

from .server import TestServer
from .session import Chromium


def runs(root) -> None:
    for name, shade in (("first", 60), ("second", 190)):
        store = ImageStore(root / "samples" / name)
        for index, prompt in enumerate(("a cat", "a dog", "a fox")):
            recipe = Recipe(prompt=prompt, seed=1)
            store.save(Image(recipe, torch.full((3, 64, 64), shade + index * 20, dtype=torch.uint8), {"step": 100, "recipe": asdict(recipe)}),
                       f"step000100_{index:02d}")


def compare_runs(server, browser) -> None:
    root = server.home / "output"
    runs(root)
    page = browser.new_page()
    page.goto("/compare")
    p = page.page
    p.fill(".cmp-root", str(root))
    p.get_by_role("button", name="Find runs").click()
    check(page.wait_text(".cmp-folders", "samples/second"), "the picture folders under the root are offered")
    for folder in ("samples/first", "samples/second"):
        p.check(f"input[value='{folder}']")
    p.wait_for_selector(".xy-picture img")
    p.wait_for_function("() => [...document.querySelectorAll('.xy-picture img')].filter(i => i.complete && i.naturalWidth).length === 6")
    check(p.locator(".xy-head-x").count() == 2 and p.locator(".xy-head-y").count() == 3, "a column for each run, a row for each prompt, every picture loaded")
    if os.environ.get("SHOT"):
        p.screenshot(path=os.environ["SHOT"] + "-grid.png")

    p.get_by_role("button", name="Blind vote").click()
    p.wait_for_selector(".cmp-pair img")
    seen = p.locator(".cmp-blind").inner_text()
    check("samples/" not in seen and "1 of 3" in seen, "the blind round names no run")
    p.keyboard.press("ArrowLeft")
    check(page.wait_text(".cmp-blind", "2 of 3"), "a key votes and moves on")
    if os.environ.get("SHOT"):
        p.screenshot(path=os.environ["SHOT"] + "-blind.png")
    p.get_by_role("button", name="Stop").click()
    check("1 of 3 voted" in page.text(".cmp-score") and "samples/" not in page.text(".cmp-score"), "a part-done vote keeps the score back")

    p.get_by_role("button", name="Blind vote").click()
    p.locator(".cmp-side[data-side='Right']").click()
    check(page.wait_text(".cmp-blind", "3 of 3"), "a click on a picture votes for it")
    p.get_by_role("button", name="No difference").click()
    check(page.wait_text(".cmp-score", "3 of 3 voted") and "neither: 1" in page.text(".cmp-score") and "chance" in page.text(".cmp-score"),
          "when every pair is voted the score is shown with what it is worth")
    page.goto("/compare")
    check(page.wait_text(".cmp-score", "3 of 3 voted"), "the choice and the votes are there after a reload")
    p.get_by_role("button", name="Forget these votes").click()
    p.wait_for_selector(".cmp-score", state="detached")
    check(p.locator(".xy-picture img").count() == 6, "forgetting the votes leaves the grid")


def main() -> None:
    with TestServer() as server, Chromium(server.url) as browser:
        compare_runs(server, browser)
        problems = [p for p in browser.problems() if "409" not in p]
        check(not problems, "no script errors or server errors on any page" + (f": {problems[:4]}" if problems else ""))
    finish()


if __name__ == "__main__":
    main()
