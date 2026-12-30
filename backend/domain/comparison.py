"""Pictures of several runs put side by side: the same prompt, seed and strength make one row, one picture from each run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Picture:
    """One saved picture and what made it."""

    id: str  # changes when the file does, so that what was said about a picture never moves to its replacement
    folder: str
    file: str
    prompt: str
    negative: str
    seed: int
    strength: float
    step: int | None  # the training step it shows; None for a picture that belongs to no run in progress
    settings: tuple[tuple[str, object], ...]  # what else shapes a picture: steps, guidance, sampler, size
    model: str = ""

    @property
    def subject(self) -> tuple[str, str, int, float]:
        """What must be equal for two pictures to be comparable."""
        return self.prompt, self.negative, self.seed, self.strength


@dataclass(frozen=True, slots=True)
class Column:
    folder: str
    steps: tuple[int, ...]  # every step it has pictures of
    step: int | None  # the one shown


@dataclass(frozen=True, slots=True)
class Row:
    prompt: str
    negative: str
    seed: int
    strength: float
    pictures: tuple[Picture | None, ...]  # one for every column


@dataclass(frozen=True, slots=True)
class Comparison:
    columns: tuple[Column, ...]
    rows: tuple[Row, ...]
    differing: tuple[str, ...]  # settings that are not the same within some row: those pictures differ by more than the run


def compare(folders: Mapping[str, Sequence[Picture]], step: int | None = None) -> Comparison:
    """Columns in the order of ``folders``, rows in the order their subjects first appear. Each column shows its pictures of ``step``, or its latest."""
    columns, shown = [], []
    for folder, saved in folders.items():
        steps = tuple(sorted({p.step for p in saved if p.step is not None}))
        chosen = step if step is not None else (steps[-1] if steps else None)
        columns.append(Column(folder, steps, chosen))
        shown.append({p.subject: p for p in saved if p.step is None or p.step == chosen})
    rows = []
    differing: dict[str, None] = {}
    for subject in dict.fromkeys(s for column in shown for s in column):
        pictures = tuple(column.get(subject) for column in shown)
        prompt, negative, seed, strength = subject
        rows.append(Row(prompt, negative, seed, strength, pictures))
        settings = [dict(p.settings) for p in pictures if p is not None]
        for name in dict.fromkeys(n for s in settings for n in s):
            if len({repr(s.get(name)) for s in settings}) > 1:
                differing[name] = None
    return Comparison(tuple(columns), tuple(rows), tuple(differing))
