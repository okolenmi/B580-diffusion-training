"""RunDevice: the card readings the child and the physical memory check rely on. Every reading the backend cannot give is None or False,
never a zero that reads as "full".

A scripted torch-like module stands in for the card under the engine's real ``Accelerator``.

Run directly: python backend/tests/test_run_device.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.infrastructure.run_device import RunDevice
from backend.tests.support import check, finish
from hardware.accelerator import Accelerator

MB = 1024 ** 2


class _Module:
    """What ``torch.xpu`` offers, as far as the readings ask."""

    def __init__(self, *, free_fails=False, stats=None):
        self.free_fails = free_fails
        self.fraction = None
        for name, value in (stats or {}).items():
            setattr(self, name, lambda value=value: value * MB)

    def mem_get_info(self):
        if self.free_fails:
            raise RuntimeError("driver said no")
        return 9000 * MB, 12000 * MB

    def set_per_process_memory_fraction(self, fraction):
        self.fraction = fraction


def _device(module) -> RunDevice:
    accelerator = Accelerator("cpu")
    accelerator.module = module
    return RunDevice(accelerator)


def test_readings_in_megabytes() -> None:
    module = _Module()
    device = _device(module)
    check(device.total_memory_mb() == 12000.0 and device.free_memory_mb() == 9000.0, "total and free are read in MB")
    check(device.cap_allocator(6000.0) and module.fraction == 0.5, "the allocator is capped at that share of the card")
    check(device.cap_allocator(20000.0) and module.fraction == 1.0, "and never above the whole card")


def test_unknown_is_not_zero() -> None:
    cpu = _device(None)
    check(cpu.total_memory_mb() is None and cpu.free_memory_mb() is None, "no backend module: unknown")
    check(cpu.memory_stats() is None and not cpu.cap_allocator(100.0), "and no stats, no cap")
    broken = _device(_Module(free_fails=True))
    check(broken.free_memory_mb() is None and not broken.cap_allocator(100.0), "a failing driver query is unknown, not a full card")


def test_stats_use_the_telemetry_names() -> None:
    device = _device(_Module(stats={"memory_allocated": 4000, "memory_reserved": 5000, "max_memory_allocated": 4500}))
    stats = device.memory_stats()
    check(stats == {"allocated_mb": 4000.0, "reserved_mb": 5000.0, "peak_allocated_mb": 4500.0, "peak_reserved_mb": 5000.0},
          f"stats carry the *_mb names the telemetry reads, a missing peak falling back to the current value (got {stats})")


def main() -> None:
    for test in (test_readings_in_megabytes, test_unknown_is_not_zero, test_stats_use_the_telemetry_names):
        test()
    finish()


if __name__ == "__main__":
    main()
