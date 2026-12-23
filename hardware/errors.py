"""Telling an out-of-memory failure from any other. No torch import needed."""

from __future__ import annotations

OOM_MARKERS = ("out of memory", "out_of_resources", "out_of_device_memory", "out of device memory")


def is_out_of_memory(error: BaseException) -> bool:
    """True for the allocator's error and for the driver's own refusals, which arrive as plain runtime errors."""
    return isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError" or \
        (isinstance(error, RuntimeError) and any(marker in str(error).lower() for marker in OOM_MARKERS))
