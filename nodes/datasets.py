"""How nodes reach the datasets on disk."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from data.library import ImageSet
from graph import ExecutionContext, Node


def datasets_of(context: ExecutionContext) -> Any:
    """The service that knows where every dataset and what belongs to it (library, caches, hex pictures) is."""
    return context.env.service("datasets")


def dataset_of(node: Node, images: ImageSet) -> str:
    """The name of the dataset ``images`` came from, for a node that reads or writes there."""
    if not images.dataset:
        raise node.error("the items do not say which dataset they came from; wire them from Dataset Library")
    return images.dataset


@contextmanager
def library_of(context: ExecutionContext, name: str) -> Iterator[Any]:
    """The dataset's library, open for the block."""
    library = datasets_of(context).library(name)
    try:
        yield library
    finally:
        library.close()
