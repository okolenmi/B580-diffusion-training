"""Captioning a dataset: its images through the tagger and the describer, filling only what is empty."""

from __future__ import annotations

from dataclasses import dataclass

from graph import GraphDoc

from .builder import Builder, Starter


@dataclass(frozen=True)
class CaptionOptions:
    """The choices of the caption starter. A model folder left empty leaves that step out."""

    dataset: str = ""
    set: str = "all"
    only: str = ""  # image ids: caption just these of the set
    tags_folder: str = ""
    describe_folder: str = ""
    tags_channel: str = "tags"  # the caption channel each step writes; the dataset gets it if it has none by that name
    describe_channel: str = "desc"
    limit: int = 0
    overwrite: bool = False
    threshold: float = 0.4
    strict: str = ""
    exclude: str = ""
    tag_batch: int = 8
    style: str = "descriptive"
    describe_batch: int = 4
    max_new_tokens: int = 384
    quantize_head: bool = False


def _caption_dataset(o: CaptionOptions, *, settings: dict | None = None) -> GraphDoc:
    """Dataset Library, then Auto Tag when ``tags_folder`` is given, then Auto Describe when ``describe_folder`` is: each fills its own caption channel
    and a model leaves the card before the next one loads."""
    b = Builder()
    if not o.tags_folder.strip() and not o.describe_folder.strip():
        raise ValueError("give the folder of the tagger, of the describer, or both")
    tags_channel, describe_channel = o.tags_channel.strip() or "tags", o.describe_channel.strip() or "desc"
    if o.tags_folder.strip() and o.describe_folder.strip() and tags_channel == describe_channel:
        raise ValueError(f"the tagger and the describer cannot both write into {tags_channel!r}: give each its own caption channel")
    b.add("library", "DatasetLibraryNode", dataset=o.dataset, set=o.set, only=o.only)
    last = "library"
    common = {"limit": o.limit, "overwrite": o.overwrite}
    if o.tags_folder.strip():
        b.add("tags", "AutoTagNode", channel=tags_channel, folder=o.tags_folder.strip(), threshold=o.threshold, strict=o.strict, exclude=o.exclude, batch_size=o.tag_batch, **common)
        b.wires.append((last, "dataset", "tags", "dataset"))
        last = "tags"
    if o.describe_folder.strip():
        b.add("describe", "AutoDescribeNode", channel=describe_channel, folder=o.describe_folder.strip(), style=o.style, batch_size=o.describe_batch, max_new_tokens=o.max_new_tokens,
              quantize_head=o.quantize_head, **common)
        b.wires.append((last, "dataset", "describe", "dataset"))
    return b.doc(settings or {})


caption_dataset = Starter(CaptionOptions, _caption_dataset)
