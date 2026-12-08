"""The pictures of a run kept side by side: what is drawn, and how it is shown."""

from __future__ import annotations

import textwrap
from dataclasses import asdict
from typing import Any

import torch

from .artifacts import Shown


class ImageGrid:
    """A column for every step and a row for every subject. It keeps small copies only, and the pictures as the page asks for them."""

    THUMB = 256

    def __init__(self, labels: list[str], titles: list[str] | None = None):
        self.labels = labels
        self.titles = titles or labels  # what a header shows in full when its label is cut short
        self.steps: list[int] = []
        self.thumbs: list[list[Any]] = []  # per column, per row
        self.shown: list[list[Shown | None]] = []

    def add(self, step: int, pixels: list[torch.Tensor], shown: list[Shown | None]) -> None:
        """The column of ``step``; drawn again, it replaces the one it had."""
        from PIL import Image as PILImage

        thumbs = []
        for one in pixels:
            thumb = PILImage.fromarray(one.permute(1, 2, 0).numpy())
            thumb.thumbnail((self.THUMB, self.THUMB))
            thumbs.append(thumb)
        if step in self.steps:
            at = self.steps.index(step)
            self.thumbs[at], self.shown[at] = thumbs, shown
            return
        self.steps.append(step)
        self.thumbs.append(thumbs)
        self.shown.append(shown)

    def payload(self) -> dict:
        """The grid as the ``compare`` display reads it: the steps and, for every row, its label and one picture (``{path, full}``) per step."""
        return {"columns": list(self.steps),
                "rows": [{"label": label, "title": self.titles[row], "cells": [asdict(column[row]) if column[row] else None for column in self.shown]} for row, label in enumerate(self.labels)]}


class SheetPainter:
    """One picture of an ``ImageGrid``: steps across, subjects down, the subject's label at the left."""

    LABEL_WIDTH = 190
    GAP, HEAD = 6, 22
    BACKGROUND, STEP_INK, LABEL_INK = (24, 24, 28), (235, 235, 235), (200, 200, 200)

    def paint(self, grid: ImageGrid) -> Any:
        from PIL import Image as PILImage, ImageDraw

        gap, head = self.GAP, self.HEAD
        cell_w, cell_h = grid.thumbs[0][0].size
        width = self.LABEL_WIDTH + len(grid.steps) * (cell_w + gap) + gap
        height = head + len(grid.labels) * (cell_h + gap) + gap
        sheet = PILImage.new("RGB", (width, height), self.BACKGROUND)
        pen = ImageDraw.Draw(sheet)
        for column, step in enumerate(grid.steps):
            left = self.LABEL_WIDTH + gap + column * (cell_w + gap)
            pen.text((left, 6), f"step {step}", fill=self.STEP_INK)
            for row, thumb in enumerate(grid.thumbs[column]):
                sheet.paste(thumb, (left, head + gap + row * (cell_h + gap)))
        for row, label in enumerate(grid.labels):
            pen.multiline_text((gap, head + gap + row * (cell_h + gap)), "\n".join(textwrap.wrap(label, 26)[:6]), fill=self.LABEL_INK)
        return sheet
