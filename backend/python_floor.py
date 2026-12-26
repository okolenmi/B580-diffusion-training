"""The Python this code is written for, checked before it runs.

The quality tools are configured for the same floor, which says nothing to the person running the code, so it is enforced at both
process entry points, where the message can still be useful.
"""

from __future__ import annotations

import sys

#: The oldest interpreter this code runs on. Kept as a tuple so the
#: comparison is a version comparison and not a string one.
MIN_PYTHON: tuple[int, int] = (3, 13)

#: One line, so the two entry points cannot drift apart in what they say.
MESSAGE: str = (
    "This project needs Python {major}.{minor} or newer; this is Python {actual}. "
    "It was run on 3.13 and 3.14; older versions were not tried."
)


def require_python() -> None:
    """Exit with a readable message if the interpreter is too old.

    Raises `SystemExit` rather than returning a bool, because every caller
    is a `main()` whose only sensible response is to stop: there is no
    reduced-functionality mode to fall back to, and continuing would fail
    later and further away.
    """
    require_python_at_least(MIN_PYTHON)


def require_python_at_least(floor: tuple[int, int]) -> None:
    """The check itself, against a stated floor.

    Split out so the refusal path can be tested on a machine that satisfies
    the real one. A guard whose every branch returns on the interpreter it
    runs on has never been observed to refuse anything, which is not the
    same as knowing it would.
    """
    if sys.version_info >= floor:
        return
    actual = ".".join(str(part) for part in sys.version_info[:3])
    major, minor = floor
    sys.exit(MESSAGE.format(major=major, minor=minor, actual=actual))