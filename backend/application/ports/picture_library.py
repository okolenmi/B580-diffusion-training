"""PictureLibrary -- the folders of saved pictures that can be compared. VoteBook -- which of two pictures a person preferred."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path

from ...domain.comparison import Picture


class PictureLibrary(ABC):
    """``root`` is a folder the person names (relative to the project); ``folder`` is one below it, as ``folders`` lists it."""

    @abstractmethod
    def folders(self, root: str) -> list[str]:
        """Every picture folder under ``root``, sorted; empty when there is no such root."""

    @abstractmethod
    def pictures(self, root: str, folder: str) -> list[Picture]:
        """The pictures of one folder that are still there; empty when it is not a picture folder."""

    @abstractmethod
    def file(self, root: str, folder: str, file: str) -> Path | None:
        """A listed picture's file, or None. Never raises for a bad path."""


class VoteBook(ABC):
    @abstractmethod
    def votes(self) -> Mapping[frozenset[str], str]:
        """For each voted pair of picture ids, the preferred one, or "" for neither."""

    @abstractmethod
    def cast(self, pair: tuple[str, str], better: str | None) -> None:
        """Records the preference for a pair ("" for neither); None takes the vote back."""
