"""Paths that came from outside (a request, a file's own index): used only when they stay inside the folder they are relative to."""

from __future__ import annotations

from pathlib import Path, PurePosixPath


def plain_relative(relative: str) -> PurePosixPath:
    """``relative`` as a path that only goes down from a folder; ValueError for one that is absolute, has ``..`` or a drive.

    Backslashes separate, whatever the platform, so the same request means the same thing everywhere.
    """
    if not relative or not relative.strip() or "\x00" in relative:
        raise ValueError(f"{relative!r} is not a path")
    pure = PurePosixPath(relative.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or (pure.parts and ":" in pure.parts[0]):
        raise ValueError(f"{relative!r} is not a path inside the folder")
    return pure


def inside(root: Path, relative: str) -> Path:
    """The real path ``relative`` names inside ``root``, which need not exist; ValueError when it is not one.

    Links are followed, so one that leads out of the folder is refused.
    """
    pure = plain_relative(relative)
    try:
        base = root.resolve()
        target = (base / pure).resolve()
    except (OSError, RuntimeError) as exc:  # RuntimeError: how a loop of links is reported
        raise ValueError(f"{relative!r} cannot be resolved ({exc})") from exc
    if not target.is_relative_to(base):
        raise ValueError(f"{relative!r} leads out of the folder")
    return target
