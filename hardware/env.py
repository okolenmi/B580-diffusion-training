"""SYCL and oneDNN environment variables for Intel GPUs. Call before the first step runs; no torch import needed.

The measurements behind the values are in docs/internals/memory.md.
"""

from __future__ import annotations

import logging
import os

CACHE_VAR = "ONEDNN_PRIMITIVE_CACHE_CAPACITY"
# A ceiling, not an allocation (measured memory is identical from 1024 to 262144 entries), so one large value serves any
# dataset. It is in place when the process starts, before oneDNN can have read it, and a child process inherits it.
DEFAULT_CACHE_CAPACITY = 65536

_log = logging.getLogger(__name__)


def set_perf_env() -> None:
    """Idempotent. An exported ``ONEDNN_PRIMITIVE_CACHE_CAPACITY`` is kept."""
    os.environ["SYCL_IN_MEM_CACHE_EVICTION_THRESHOLD"] = "0"
    os.environ["SYCL_CACHE_IN_MEM"] = "1"
    os.environ["UR_L0_USE_RELAXED_ALLOCATION_LIMITS"] = "1"
    os.environ["SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"] = "1"
    os.environ["IGC_EnableDPEmulation"] = "1"  # noqa: SIM112 - the driver's own spelling
    if "PYTORCH_ALLOC_CONF" not in os.environ and "PYTORCH_XPU_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"  # no stuck free pieces between live blocks; export your own value to change it
    _set_capacity()


def cache_capacity_note() -> str:
    """What this process was started with, for a run's log."""
    return f"oneDNN primitive cache: {os.environ.get(CACHE_VAR, 'library default')} entries ({CACHE_VAR})"


def _set_capacity() -> None:
    raw = os.environ.get(CACHE_VAR)
    try:
        value = DEFAULT_CACHE_CAPACITY if raw is None else int(raw.strip())
    except ValueError:
        value = 0
    if value < 1:
        _log.warning("ignoring %s=%r: oneDNN reads it with strtol, so an unusable value becomes a cache of zero entries; "
                     "using %d", CACHE_VAR, raw, DEFAULT_CACHE_CAPACITY)
        value = DEFAULT_CACHE_CAPACITY
    os.environ[CACHE_VAR] = str(value)
