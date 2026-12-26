"""Turning setting values (``xpu``, ``bf16``, ``auto``) into torch devices and dtypes."""

from __future__ import annotations

import gc
import logging

import contextlib

import torch

from .driver_memory import DriverMemory

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


logger = logging.getLogger(__name__)

def resolve_device(name: str) -> str:
    """``auto`` picks an Intel GPU when present, then CUDA, then the CPU."""
    if name != "auto":
        return name
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(name: str, default: torch.dtype) -> torch.dtype:
    if name == "auto":
        return default
    if name not in DTYPES:
        raise ValueError(f"unknown precision {name!r}; choose from auto, {', '.join(DTYPES)}")
    return DTYPES[name]


def part_dtype(own: str, setting: str, default: torch.dtype) -> torch.dtype:
    """What a Load Model part asked for wins over the graph setting; either may be ``auto``."""
    return resolve_dtype(own if own != "auto" else setting, default)


_high_water_mb = 0.0


def mixed_precision(setting: str, device: str | torch.device) -> torch.dtype | None:
    """The ``precision.autocast`` setting on ``device`` as a dtype for ``autocast``: None when it is off or the device is the CPU."""
    if setting == "off" or torch.device(device).type == "cpu":
        return None
    return resolve_dtype(setting, torch.bfloat16)


def autocast(device: str | torch.device, dtype: torch.dtype | None):
    """Mixed precision in ``dtype`` on ``device``; None leaves the operations in their own precision."""
    return torch.autocast(torch.device(device).type, dtype=dtype, enabled=dtype is not None)


def high_water_mb() -> float:
    """The most the allocator held in this process at any time, including stretches whose peak counters were reset since."""
    return _high_water_mb


@contextlib.contextmanager
def seeded(device: str | torch.device, seed: int):
    """What is drawn from torch's global generators inside comes from ``seed``; afterwards they are where they were."""
    device = torch.device(device)
    module = getattr(torch, device.type, None) if device.type != "cpu" else None
    cards = [] if module is None or not module.is_available() else [module.current_device() if device.index is None else device.index]
    with torch.random.fork_rng(devices=cards, device_type=device.type if cards else "cuda"):
        torch.manual_seed(seed)
        yield


class Accelerator:
    """Synchronize and memory statistics for whichever backend the device uses (all no-ops on the CPU)."""

    def __init__(self, device: str):
        self.device = device
        self.module = getattr(torch, device.split(":")[0], None) if device != "cpu" else None
        self._driver = DriverMemory()
        self._card_unreadable = False

    def synchronize(self) -> None:
        if self.module is not None and hasattr(self.module, "synchronize"):
            self.module.synchronize()

    def empty_cache(self) -> None:
        if self.module is not None and hasattr(self.module, "empty_cache"):
            self.module.empty_cache()

    def release(self) -> None:
        """Give the device back the memory of what was just dropped: collect the objects, then empty the allocator's cache."""
        gc.collect()
        self.empty_cache()

    def peak_mb(self) -> float | None:
        """Peak of live tensors; understates what the card holds (see ``memory``)."""
        if self.module is not None and hasattr(self.module, "max_memory_allocated"):
            return self.module.max_memory_allocated() / 2**20
        return None

    def reset_peak(self) -> None:
        global _high_water_mb
        if self.module is not None and hasattr(self.module, "reset_peak_memory_stats"):
            for name in ("max_memory_allocated", "max_memory_reserved"):
                if hasattr(self.module, name):
                    _high_water_mb = max(_high_water_mb, getattr(self.module, name)() / 2**20)
            self.module.reset_peak_memory_stats()

    def forget_peaks(self) -> None:
        """A new measuring window in a process that outlives its runs: the next peak is the next run's own."""
        global _high_water_mb
        if self.module is not None and hasattr(self.module, "reset_peak_memory_stats"):
            try:
                self.module.reset_peak_memory_stats()
            except Exception:  # noqa: BLE001 - a build without the counters (or without the card) simply keeps counting
                pass
        _high_water_mb = 0.0

    def free_total_mb(self) -> tuple[float, float] | None:
        """The driver's free and total memory of the whole card, or None when it cannot say (the CPU, a build without the call)."""
        if self.module is None or not hasattr(self.module, "mem_get_info"):
            return None
        try:
            free, total = self.module.mem_get_info()
        except Exception as exc:  # noqa: BLE001 - older builds lack the call for some devices
            if not self._card_unreadable:
                logger.warning("mem_get_info could not be read: %s", exc)
                self._card_unreadable = True  # said once: a check that could not run must not look like one that passed
            return None
        return free / 2**20, total / 2**20

    def cap_allocator(self, mb: float) -> bool:
        """Limit what the caching allocator may hold to ``mb``. At the limit it gives back its free blocks before it
        fails, which is what keeps cached memory from starving the driver's own allocations. False when unsupported."""
        card = self.free_total_mb()
        if card is None or not hasattr(self.module, "set_per_process_memory_fraction"):
            return False
        try:
            self.module.set_per_process_memory_fraction(min(max(mb / card[1], 0.01), 1.0))
        except Exception:  # noqa: BLE001 - a build that cannot cap simply runs uncapped
            return False
        return True

    def memory(self) -> dict[str, float]:
        """Megabytes, by what each number counts (missing values are omitted):

        ``allocated``/``peak_allocated``: live tensors now and since the last reset. ``reserved``: held by the caching
        allocator, ``active`` of it in blocks in use and ``split_free`` in free pieces between them (those stay
        while a neighbour lives; only whole free segments can be returned). ``process``: everything this process holds
        on the card, the allocator included. ``device_used``: the driver's view of the whole card, other programs
        included; it is what runs out, so it is what predicts an out-of-memory error.
        Call it before ``empty_cache``, while the step's blocks are still held.
        """
        if self.module is None:
            return {}
        return {**self._allocator_memory(), **self._card_memory()}

    def _allocator_memory(self) -> dict[str, float]:
        """What the caching allocator says about this process's tensors."""
        out: dict[str, float] = {}
        for key, name in (("peak_allocated", "max_memory_allocated"), ("peak_reserved", "max_memory_reserved"),
                          ("reserved", "memory_reserved"), ("allocated", "memory_allocated")):
            if hasattr(self.module, name):
                out[key] = round(getattr(self.module, name)() / 2**20, 1)
        if hasattr(self.module, "memory_stats"):
            try:
                stats = self.module.memory_stats()
                for key, name in (("active", "active_bytes.all.current"), ("split_free", "inactive_split_bytes.all.current")):
                    if name in stats:
                        out[key] = round(stats[name] / 2**20, 1)
                for key, name in (("segments", "segment.all.current"), ("alloc_retries", "num_alloc_retries")):
                    if name in stats:
                        out[key] = float(stats[name])
            except Exception:  # noqa: BLE001 - statistics are optional detail
                pass
        return out

    def _card_memory(self) -> dict[str, float]:
        """What the driver says about the whole card, and this process's share of it."""
        out: dict[str, float] = {}
        card = self.free_total_mb()
        if card is not None:
            free, total = card
            out["device_used"] = round(total - free, 1)
            out["device_total"] = round(total, 1)
        process = self._driver.resident_mb()
        if process is not None and "device_used" in out:
            out["process"] = min(process, out["device_used"])
        return out
