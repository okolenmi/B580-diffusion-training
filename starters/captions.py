"""Captioning a dataset: its images through captioners one after another, each writing its own channel."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from graph import GraphDoc

from .builder import Builder


@dataclass(frozen=True)
class CaptionStep:
    """One captioner node class with its settings, writing into ``channel``; ``title`` is what the run calls the step."""

    title: str
    node: str
    channel: str
    params: dict = field(default_factory=dict)


def caption_graph(dataset: str, steps: Sequence[CaptionStep], *, set: str = "all", only: str = "", overwrite: bool = False, limit: int = 0,  # noqa: A002
                  settings: dict | None = None) -> GraphDoc:
    """Dataset Library, then each step in turn; a model leaves the card before the next one loads."""
    if not steps:
        raise ValueError("choose at least one captioner")
    channels = [step.channel for step in steps]
    shared = sorted({c for c in channels if channels.count(c) > 1})
    if shared:
        raise ValueError(f"two captioners cannot write into one channel ({', '.join(shared)}): give each its own caption channel")
    b = Builder()
    b.add("library", "DatasetLibraryNode", dataset=dataset, set=set, only=only)
    last = "library"
    for number, step in enumerate(steps, 1):
        label = f"{number}. {step.title}"  # a label of its own, also when one captioner is used twice
        b.add(label, step.node, **step.params, channel=step.channel, overwrite=overwrite, limit=limit)
        b.wires.append((last, "dataset", label, "dataset"))
        last = label
    return b.doc(settings or {})
