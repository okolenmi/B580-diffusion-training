"""The server's view of host memory (``hardware.host_memory``) for its admission check."""

from __future__ import annotations

from hardware.host_memory import meminfo

from ...application.ports.host_memory import HostMemory, HostRam


class ProcHostMemory(HostMemory):
    def snapshot(self) -> HostRam | None:
        found = meminfo()
        return None if found is None else HostRam(total_mb=found.total_mb, available_mb=found.available_mb)
