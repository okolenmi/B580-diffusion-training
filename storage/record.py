"""The plain form of things (what goes into JSON): one converter, and one base class for dataclasses whose plain form is their fields."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Self, TypeGuard

HIDDEN = {"plain": False}  # field metadata: the field is not part of the plain form


def is_int(value: Any) -> TypeGuard[int]:
    """A whole number that is not a truth value: ``True`` is an ``int`` to Python, never to a file or a caller."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> TypeGuard[int | float]:
    """``is_int`` or a float."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def short_repr(value: Any) -> str:
    return repr(value)[:80]


@dataclass(frozen=True)
class Plain:
    """Turns a value into JSON material: records become dicts, tuples lists, paths and classes their names.

    ``max_depth``, ``max_items`` (of a list or dict) and ``max_top_items`` (of the outermost dict, when it differs) bound what is shown of a large value. ``unknown``
    describes a value that has no plain form; without it the value is passed on, so that writing it fails loudly and no description is ever saved in its place.
    """

    max_depth: int | None = None
    max_items: int | None = None
    max_top_items: int | None = None
    unknown: Callable[[Any], Any] | None = None

    def __call__(self, value: Any, depth: int = 0) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if self.max_depth is not None and depth > self.max_depth:
            return self._unknown(value)
        if isinstance(value, Record):
            return self(value.as_dict(), depth)
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, type):
            return value.__name__
        if isinstance(value, (list, tuple)):
            return [self(v, depth + 1) for v in value[: self.max_items]]
        if isinstance(value, Mapping):
            limit = self.max_top_items if depth == 0 and self.max_top_items is not None else self.max_items
            return {str(k): self(v, depth + 1) for k, v in list(value.items())[:limit]}
        return self._unknown(value)

    def _unknown(self, value: Any) -> Any:
        return value if self.unknown is None else self.unknown(value)


_EXACT = Plain()


def is_plain(value: Any, max_depth: int = 16) -> bool:
    """Whether ``value`` is JSON material as it stands, with nothing to convert: what to ask of data that came from a file or a caller."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if max_depth <= 0:
        return False
    if isinstance(value, (list, tuple)):
        return all(is_plain(v, max_depth - 1) for v in value)
    return isinstance(value, dict) and all(isinstance(k, str) and is_plain(v, max_depth - 1) for k, v in value.items())


class Record:
    """Base of a dataclass whose plain form is its fields, so a field added later cannot be forgotten in it. Override ``as_dict`` only for what differs."""

    __slots__ = ()

    def as_dict(self) -> dict[str, Any]:
        return {f.name: _EXACT(getattr(self, f.name)) for f in fields(self) if f.metadata.get("plain", True)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """The record ``as_dict`` came from: unknown keys are ignored (an older or newer file), a list is given back as a tuple."""
        known = {f.name for f in fields(cls) if f.init}
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in known})
