"""Environment port -- what this machine can actually do.

`DeviceProbe` needs torch, which can fail in several ways that are all data (not installed, no such backend, no card), so it answers with a
`DeviceSurvey` rather than raising. What is installed and what could be installed are the package installer port's questions.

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


@dataclass(frozen=True, slots=True)
class DeviceSurvey:
    """One look at the machine."""

    #: The device a run would start on, or why there is none.
    current: DeviceReport
    #: Every device, the current one included: what the torch build is chosen for.
    devices: tuple[DeviceReport, ...] = ()
    #: Why the list is empty because it could not be made; None when it was (an empty list then means there are none).
    reason: str | None = None
    backend: str = "xpu"
    #: The torch version that answered, when one did.
    runtime: str | None = None


class DeviceProbe(ABC):
    """Ask the accelerator what it is. Imports torch, so it can fail."""

    @abstractmethod
    def survey(self) -> DeviceSurvey:
        raise NotImplementedError

    def report(self) -> DeviceReport:
        """Whether a run can start here, and on what."""
        return self.survey().current

    def invalidate(self) -> bool:
        """Drop anything remembered and ask again; whether the card was asked. A probe that remembers nothing has nothing to drop."""
        return False

