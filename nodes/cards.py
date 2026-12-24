"""Pictures on a node's card: stored where the monitor can fetch them, and listed for an image display."""

from __future__ import annotations

from collections.abc import Sequence

from engine.generate.recipe import Image
from graph import Node


def card_pictures(node: Node, images: Sequence[Image]) -> list[dict]:
    """The entries of ``node``'s image display for ``images``; none when the run has no folder for pictures."""
    if not images or not node.context.env.has("artifacts"):
        return []
    paths = node.context.env.service("artifacts").put(node.uid, list(images))
    return [{"path": path, "seed": image.recipe.seed, "width": image.pixels.shape[-1], "height": image.pixels.shape[-2], "prompt": image.recipe.prompt}
            for path, image in zip(paths, images, strict=True)]
