"""Markdown tables for every lab report (perf, accept, lab), so none of them writes its own header and separator rows."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

_SEPARATOR = {"l": "---", "r": "---:", "c": ":---:"}


def row(cells: Iterable[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(headers: Sequence[str], rows: Iterable[Iterable[object]], align: str = "") -> list[str]:
    """The lines of a table. ``align`` is one letter per column (``l``, ``r``, ``c``); missing letters mean left."""
    letters = (align + "l" * len(headers))[: len(headers)]
    return [row(headers), "|" + "|".join(_SEPARATOR[a] for a in letters) + "|", *(row(r) for r in rows)]
