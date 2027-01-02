"""The saved captioners and the graph that runs them."""

from __future__ import annotations

from abc import ABC, abstractmethod


class CaptionerBook(ABC):
    """The captioners a person keeps: ``{name, node, params}``, a captioner node class with its settings under a name of their own."""

    @abstractmethod
    def entries(self) -> list[dict]:
        """Every saved captioner, by name."""
        raise NotImplementedError

    @abstractmethod
    def save(self, entry: dict, *, replaces: str = "") -> None:
        """Keep ``entry`` under its name; ``replaces`` is the name it had before. Refuses a name another entry has."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, name: str) -> None:
        """Forget one captioner; an unknown name is an ``InvalidQueryError``."""
        raise NotImplementedError


class CaptionGraphs(ABC):
    @abstractmethod
    def build(self, run: dict, steps: list[dict]) -> dict:
        """The graph document that captions ``run`` (``{dataset, set, only, overwrite, limit}``) with ``steps`` (``{name, node, channel, params}``),
        one after another. A refused value is an ``InvalidQueryError``."""
        raise NotImplementedError
