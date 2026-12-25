"""Environment port -- what this machine can actually do.

`DeviceProbe` needs torch, which can fail in several ways that are all data (not installed, no such backend, no card), so it returns a `DeviceReport`
rather than raising. What is installed and what could be installed are the package installer port's questions.

The implementations are in `backend.infrastructure.environment`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class DeviceReport:
    """What the accelerator turned out to be.

    Every field is optional because every one of them can be unknown:
    torch may be absent, may lack the `xpu` attribute, may report no
    device, and the property query may raise on a driver this torch build
    does not understand. `present` is the one that decides whether a run
    can start; the rest is detail for the user who has just been told no.
    """

    present: bool
    backend: str | None = None
    name: str | None = None
    total_memory_mb: float | None = None
    #: Why it is not present, in the user's terms. None when it is.
    reason: str | None = None
    #: Set when the probe itself could not run, as distinct from running
    #: and finding nothing. The installer says different things about
    #: those two.
    detail: str | None = None


class DeviceProbe(ABC):
    """Ask the accelerator what it is. Imports torch, so it can fail."""

    @abstractmethod
    def report(self) -> DeviceReport:
        raise NotImplementedError

    def invalidate(self) -> bool:
        """Drop anything remembered and ask again; whether the card was asked. A probe that remembers nothing has nothing to drop."""
        return False

    def devices(self) -> tuple[DeviceReport, ...]:
        """Every device, not just the current one.

        Separate from `report()` because they are asked for different
        reasons and at different costs. `report()` answers "can a run start
        here", which is one boolean and is asked on every render.
        This answers "which card should the torch wheel be built for", which
        is only meaningful on a machine with more than one, and which has to
        enumerate before it can answer.

        The base implementation returns the single current device, so a port
        that only knows how to report one still works -- and a caller cannot
        mistake the default for "this machine has exactly one card", because
        `enumerate_all` says whether it actually looked.
        """
        rows, _ = self.devices_with_reason()
        return rows

    def devices_with_reason(self) -> tuple[tuple[DeviceReport, ...], str | None]:
        """The devices, *and* why there are none if there are none.

        On the ABC rather than only on the real probe, because a caller
        that cannot get both has to choose between inventing a reason and
        guessing from an empty list -- and the caller here renders the two
        differently ("no cards" versus "we could not look"). `TorchDeviceProbe`
        overrides this with a real enumeration.

        The default reports the current device, which is all a port that
        does not enumerate can honestly claim, and carries `report()`'s own
        reason when there is nothing.
        """
        single = self.report()
        if single.present:
            return (single,), None
        return (), single.reason

    @property
    def enumerate_all(self) -> bool:
        """Whether `devices()` really looked, rather than falling back.

        Sent to the client so a one-card answer and an unchecked one do not
        render identically. The distinction is the same one
        `ReadinessReport.device_checked` exists for.
        """
        return False
