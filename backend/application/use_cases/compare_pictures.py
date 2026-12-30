"""Put the pictures of several runs side by side, and keep which of two a person preferred."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ...domain.comparison import Picture, compare
from ..errors import ArtifactNotFoundError, InvalidQueryError
from ..ports.picture_library import PictureLibrary, VoteBook

MAX_COLUMNS = 8


class ListPictureFolders:
    def __init__(self, library: PictureLibrary) -> None:
        self._library = library

    def execute(self, root: str) -> list[str]:
        if not root.strip():
            raise InvalidQueryError("name the folder your runs write their pictures under")
        return self._library.folders(root)


class ComparePictures:
    def __init__(self, library: PictureLibrary, votes: VoteBook) -> None:
        self._library, self._votes = library, votes

    def execute(self, root: str, folders: Sequence[str], step: int | None = None) -> dict:
        """With exactly two folders every row also says which of its pictures was voted the better one."""
        if not 1 <= len(folders) <= MAX_COLUMNS or len(set(folders)) != len(folders):
            raise InvalidQueryError(f"choose 1 to {MAX_COLUMNS} different folders")
        found = compare({folder: self._library.pictures(root, folder) for folder in folders}, step)
        votes = self._votes.votes() if len(folders) == 2 else {}
        return {
            "columns": [{"folder": c.folder, "steps": list(c.steps), "step": c.step} for c in found.columns],
            "rows": [{"prompt": r.prompt, "negative": r.negative, "seed": r.seed, "strength": r.strength,
                      "pictures": [_document(p) for p in r.pictures], "vote": _vote(votes, r.pictures)} for r in found.rows],
            "differing": list(found.differing),
        }


def _document(picture: Picture | None) -> dict | None:
    return None if picture is None else {"id": picture.id, "folder": picture.folder, "file": picture.file, "model": picture.model}


def _vote(votes, pictures: Sequence[Picture | None]) -> str | None:
    present = [p.id for p in pictures if p is not None]
    return votes.get(frozenset(present)) if len(present) == 2 == len(pictures) else None


class FindPicture:
    def __init__(self, library: PictureLibrary) -> None:
        self._library = library

    def execute(self, root: str, folder: str, file: str) -> Path:
        path = self._library.file(root, folder, file)
        if path is None:
            raise ArtifactNotFoundError(f"no picture {file!r} in {folder!r}")
        return path


class CastVote:
    def __init__(self, votes: VoteBook) -> None:
        self._votes = votes

    def execute(self, pair: tuple[str, str], better: str | None) -> None:
        """``better`` is one of the pair, "" for neither, or None to take the vote back."""
        if len(set(pair)) != 2 or not all(pair):
            raise InvalidQueryError("a vote is about two different pictures")
        if better not in (None, "", *pair):
            raise InvalidQueryError("the preferred picture is not one of the two")
        self._votes.cast(pair, better)
