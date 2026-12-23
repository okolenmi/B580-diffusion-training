"""Names of files made from free text."""

from __future__ import annotations

import re

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def clean_name(text: str) -> str:
    """A file name part: letters, digits and ``._-`` only, no leading dot."""
    return re.sub(r"\.{2,}", ".", _UNSAFE.sub("_", text)).strip("._") or "file"
