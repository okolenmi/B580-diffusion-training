"""ListDevices: the accelerators on this machine, for the installer's first step.

Enumerating the card runs the same subprocess as the readiness probe, so it is admitted on the same terms. A refusal is a 409
``memory_unavailable`` carrying the breakdown: an API caller learns who holds the device, where the wizard degrades to "not checked".
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from ..memory_admission import LedgerSource, admit
from ..ports.environment import DeviceProbe, DeviceReport


@dataclass(frozen=True, slots=True)
class DeviceListing:
    devices: tuple[DeviceReport, ...]
    #: Why there are none, when there are none.
    reason: str | None
    #: Whether the probe looked at every card; "looked and found none" and "could not look" both send an empty list.
    enumerated: bool
    backend: str


@dataclass(frozen=True, slots=True)
class ListDevices:
    probe: DeviceProbe
    ledger: LedgerSource

    def execute(self, *, refresh: bool = False) -> DeviceListing:
        if refresh:
            self.probe.invalidate()
        ledger = self.ledger()
        if ledger is None:
            rows, reason = self.probe.devices_with_reason()
        else:
            owner = f"probe:{uuid4().hex}"
            try:
                admit(ledger, owner, ledger.process_overhead_mb, exploratory=False, what="device enumeration")
                rows, reason = self.probe.devices_with_reason()
            finally:
                ledger.release(owner)
        return DeviceListing(
            devices=rows,
            reason=reason,
            enumerated=bool(self.probe.enumerate_all) and reason is None,
            backend=getattr(self.probe, "backend", "xpu"),
        )
