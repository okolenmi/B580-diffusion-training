"""Text that holds a list, as a person types it into a field."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any


WORDS = ", \t\r\n"  # separators of a list of single words: numbers, ids


def items(text: str | None, convert: Callable[[str], Any] = str, separators: str = ",\n") -> tuple:
    """The entries of ``text``: split at any of ``separators``, stripped, empty ones left out, each passed through ``convert``."""
    parts = (part.strip() for part in re.split(f"[{re.escape(separators)}]", text or ""))
    return tuple(convert(part) for part in parts if part)
