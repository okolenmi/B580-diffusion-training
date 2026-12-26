"""RunDevice -- what the graph child and the physical memory check ask the card while a run is on it.

A few numbers and one lever (the allocator cap) over the engine's ``Accelerator``; nothing about how the engine moves memory around. Built per
run, inside the child or a run thread, because the engine's device module imports torch and the Intel shader-cache variables must be set before
that happens. (``application.ports.environment.DeviceProbe`` is the other question: what this machine has, asked from outside any run.)
"""

from __future__ import annotations


class RunDevice:
    """Every answer is ``None`` (or ``False``) when the backend cannot give it: unknown is never a zero."""

    def __init__(self, accelerator) -> None:
        self._accel = accelerator

    @classmethod
    def for_device(cls, name: str) -> RunDevice:
        from hardware.accelerator import Accelerator, resolve_device  # noqa: PLC0415 - imports torch

        return cls(Accelerator(resolve_device(name)))

    def empty_cache(self) -> None:
        self._accel.empty_cache()

    def total_memory_mb(self) -> float | None:
        card = self._accel.free_total_mb()
        return None if card is None else card[1]

    def free_memory_mb(self) -> float | None:
        card = self._accel.free_total_mb()
        return None if card is None else card[0]

    def memory_stats(self) -> dict[str, float] | None:
        """The allocator's current and peak numbers in MB; ``None`` on the CPU."""
        numbers = self._accel.memory()
        if "allocated" not in numbers:
            return None
        return {
            "allocated_mb": numbers["allocated"],
            "reserved_mb": numbers.get("reserved", 0.0),
            "peak_allocated_mb": numbers.get("peak_allocated", numbers["allocated"]),
            "peak_reserved_mb": numbers.get("peak_reserved", numbers.get("reserved", 0.0)),
        }

    def forget_peaks(self) -> None:
        self._accel.forget_peaks()

    def cap_allocator(self, mb: float) -> bool:
        return self._accel.cap_allocator(mb)
