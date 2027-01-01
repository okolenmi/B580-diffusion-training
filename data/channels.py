"""The name of a channel: a caption channel or a score channel of a dataset."""

from __future__ import annotations

import re

_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")


def channel_name(name: str) -> str:
    """``name``, or ValueError when it cannot name a channel."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"a channel is a lowercase name of letters, digits and _ (up to 32), got {name!r}")
    return name


def is_channel_name(name: str) -> bool:
    return bool(_NAME.fullmatch(name))
