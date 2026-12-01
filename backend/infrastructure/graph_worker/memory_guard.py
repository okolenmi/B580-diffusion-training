"""What the child checks and sets before a run loads anything: the card must really have what was granted, and the allocator is capped."""

from __future__ import annotations

import logging
import math

from ..admission.graph_memory import CHECK_UNKNOWN
from ..device_probe import DeviceProbe

logger = logging.getLogger(__name__)

#: Allocator-backstop outcomes (MEM-05 #3). ``enforced`` is the only one
#: that capped anything; the rest are the honest names for "could not",
#: each logged once per run and recorded in the telemetry so the UI
#: can say which happened -- never nothing.
BACKSTOP_ENFORCED = "enforced"
BACKSTOP_UNAVAILABLE = "unavailable"
BACKSTOP_UNKNOWN_BUDGET = "unknown_budget"
BACKSTOP_UNKNOWN_TOTAL = "unknown_total"


#: Head-room an adaptive run leaves below the card's free memory: the
#: allocator's fragmentation and the driver's own bookkeeping are not in
#: the free reading's accounting, and a run sized to the last megabyte
#: dies on the first spike.
ADAPTIVE_MARGIN_MB = 256.0

#: The least an adaptive run will start with when the graph states no
#: floor of its own. Below this nothing in this project's graphs does
#: useful work, and "ran in 600 MB" is a worse report than a refusal.
ADAPTIVE_FLOOR_MB = 1024.0


def physical_check_or_refuse(
    memory, writer, *, device="xpu", device_ctx=None,
    adaptive=False, vram_min_mb=0.0,
) -> bool:
    """MEM-05 #2: can the card really give what admission granted?

    The child's check, run after ``GraphMemory`` is built and before
    the graph runs anything: admission's ledger counts this project's
    own claims plus a fixed foreign reserve, and neither knows ComfyUI
    or the desktop -- the driver's real free memory is the only number
    that sees what they took. ``device`` is the graph file's device
    (``MemorySettings.device``); ``device_ctx`` is injectable for the
    scripted tests, which otherwise get a real ``DeviceContext``.

    The child's alone on purpose: an in-process run lives inside the
    admission process, where the ledger's own check just answered, and
    MEM-05 scopes this to the child -- where "exit cleanly" means
    something. True = proceed. A shortfall *becomes the run's outcome*
    (both numbers plus the party the ledger cannot see) and the child
    returns 1: the supervisor finalises from the outcome record alone
    and never reads the exit code, so this is the worker's normal
    error-outcome exit, not a crash. Unknowns -- the grant never
    travelled, or the backend cannot report free memory -- are logged
    and continue: when the question cannot be asked, say so rather than
    refuse on a zero or pretend it passed.
    """
    if device_ctx is None:
        device_ctx = DeviceProbe.for_device(device)

    check = memory.physical_check(device_ctx)
    if check.refused and adaptive:
        # The run asked for "auto": its grant is the most the ledger could
        # give, not a number the user chose, and the card has less free
        # than that (the ledger cannot see ComfyUI or the desktop).
        # Refusing here is what made every default run fail on a shared
        # card. Shrink to the real free memory, minus head-room, as long
        # as that still clears the graph's own floor.
        target = float(check.free_mb) - ADAPTIVE_MARGIN_MB
        floor = max(float(vram_min_mb or 0.0), ADAPTIVE_FLOOR_MB)
        if target >= floor:
            logger.warning(
                "memory 'auto': %.0f MB granted but only %.0f MB is free; "
                "running inside %.0f MB",
                check.grant_mb, check.free_mb, target,
            )
            memory.shrink_to(target)
            return True
        message = (
            f"memory: only {check.free_mb:.0f} MB is free on the card "
            f"({target:.0f} MB after {ADAPTIVE_MARGIN_MB:.0f} MB head-room), "
            f"below the {floor:.0f} MB this graph needs to start "
            f"(a foreign process such as ComfyUI or the desktop holds the rest)"
        )
        logger.warning("physical memory check refused the run: %s", message)
        writer.outcome(error=message, results_count=0)
        return False
    if check.refused:
        message = check.refusal_message()
        logger.warning("physical memory check refused the run: %s", message)
        writer.outcome(error=message, results_count=0)
        return False
    if check.status == CHECK_UNKNOWN:
        logger.warning(
            "physical memory check could not be performed: %s", check.reason
        )
    return True


def apply_allocator_backstop(memory, device) -> str:
    """MEM-05 #3: cap this process's allocator at ``budget / total``.

    The grant is what admission held on the device; the budget is what
    this process may hand out; the fraction is the one lever the
    allocator itself gives. Best-effort by design: a backstop that
    cannot be applied -- no budget stated, no total to divide by, no
    ``set_per_process_memory_fraction`` on this torch build -- is one
    warning and a continue, never a refusal. The physical check is the
    refusal; this is the belt to its braces.

    ``device`` is anything with ``total_memory_mb()`` and (on a real
    backend) ``set_per_process_memory_fraction()`` -- a
    ``DeviceContext`` or a fake -- mirroring ``GraphMemory``'s own
    duck-typed ``physical_check``.

    Returns the case, which the caller records in the telemetry: the
    UI says "enforced" or names why not, never nothing.
    """
    budget = memory.budget_mb
    if budget is None:
        logger.warning(
            "budget not enforced by the allocator: no budget was stated "
            "for this run"
        )
        return BACKSTOP_UNKNOWN_BUDGET
    total = device.total_memory_mb()
    if total is None or not math.isfinite(total) or total <= 0:
        logger.warning(
            "budget not enforced by the allocator: the device total is "
            "unknown"
        )
        return BACKSTOP_UNKNOWN_TOTAL
    # A budget above the total is a misconfiguration, not a license to
    # over-subscribe: the fraction is capped at "everything" and the
    # over-reach is left for the physical check to refuse (it compares
    # the grant against what is free, and the grant is the budget plus
    # overhead).
    fraction = budget / total
    if fraction > 1.0:
        logger.warning(
            "budget %.0f MB exceeds the device total %.0f MB; capping the "
            "allocator fraction at 1.0",
            budget,
            total,
        )
        fraction = 1.0
    if not hasattr(device, "set_per_process_memory_fraction"):
        logger.warning("budget not enforced by the allocator")
        return BACKSTOP_UNAVAILABLE
    if not device.set_per_process_memory_fraction(fraction):
        logger.warning("budget not enforced by the allocator")
        return BACKSTOP_UNAVAILABLE
    return BACKSTOP_ENFORCED


class OwnedMemoryDevice:
    """A device that counts what this process already holds as free: a worker reused for a next run keeps its models on the card,
    and the physical check must not take them for somebody else's."""

    def __init__(self, device) -> None:
        self._device = device

    def free_memory_mb(self):
        free = self._device.free_memory_mb()
        stats = self._device.memory_stats()
        return free if free is None or stats is None else float(free) + float(stats["reserved_mb"])

    def __getattr__(self, name):
        return getattr(self._device, name)
