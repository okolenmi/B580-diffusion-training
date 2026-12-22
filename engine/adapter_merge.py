"""Baking saved adapters into a loaded denoiser, for every node that loads one for something other than training them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

from families.api.parts import AdapterMerge


def apply_merges(family: Any, denoiser: Any, merges: Sequence[AdapterMerge], models: Callable[[], Any], task: Any = None) -> None:
    """Merges each adapter in order; ``models`` fetches the model-library service when the first file is needed, ``task`` opens a named
    stretch of work (``context.task``)."""
    for merge in merges:
        try:
            family.scheme(merge.format)  # before any file is read
            with task(f"Merging {merge.file}") if task is not None else nullcontext():
                weights = merge.weights or family.read_adapter(str(models().resolve("loras", merge.file)))
                report = family.merge_adapter(denoiser.module(), weights, merge.format, merge.strength)
        except ValueError as error:
            raise ValueError(f"Merge Adapter: {error}") from error
        if report.merged == 0:
            raise ValueError(f"Merge Adapter: nothing in {merge.file} matches this network (wrong family or key format?)")
