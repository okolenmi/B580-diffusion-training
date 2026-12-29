"""Host (CPU) memory from ``/proc`` -- what the machine can still give, and what one process holds.

A platform without ``/proc`` answers None; callers treat that as "cannot tell", never as zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

_KB_PER_MB = 1024.0


def _kb_fields(text: str) -> dict[str, float]:
    """``Key:   123 kB`` lines as ``{"Key": 123.0}`` (other lines are skipped)."""
    fields: dict[str, float] = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        parts = rest.split()
        if sep and len(parts) >= 1:
            try:
                fields[key.strip()] = float(parts[0])
            except ValueError:
                continue
    return fields


class Meminfo(NamedTuple):
    total_mb: float
    available_mb: float  # what a new process can take without pushing others to swap (the kernel's own estimate, not "free")


def parse_meminfo(text: str) -> Meminfo | None:
    fields = _kb_fields(text)
    total, available = fields.get("MemTotal"), fields.get("MemAvailable")
    if not total or available is None:
        return None
    return Meminfo(total / _KB_PER_MB, available / _KB_PER_MB)


def parse_held_mb(status_text: str) -> float | None:
    """What a process holds that the kernel cannot simply drop: private and shared anonymous memory.

    File-backed pages (a memory-mapped checkpoint) are left out because they are reclaimable and would count a model file
    twice; a kernel that does not split the resident set falls back to the whole of it.
    """
    fields = _kb_fields(status_text)
    if "RssAnon" in fields:
        return (fields["RssAnon"] + fields.get("RssShmem", 0.0)) / _KB_PER_MB
    if "VmRSS" in fields:
        return fields["VmRSS"] / _KB_PER_MB
    return None


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="ascii", errors="replace")
    except OSError:
        return None


def meminfo() -> Meminfo | None:
    text = _read("/proc/meminfo")
    return None if text is None else parse_meminfo(text)


def available_mb() -> float | None:
    found = meminfo()
    return None if found is None else found.available_mb


def process_held_mb(pid: int | str = "self") -> float | None:
    text = _read(f"/proc/{pid}/status")
    return None if text is None else parse_held_mb(text)
