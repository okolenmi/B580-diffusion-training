"""The torch device probe: a throwaway process, so the server never pays the torch import and a torch build that crashes cannot take it down."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from ...application.ports.environment import DeviceProbe, DeviceReport, DeviceSurvey
from ...application.ports.system_cards import SystemCards
from .python_child import ask_python

#: ``__BACKEND__`` is replaced with a string literal; ``str.format`` would need every brace of the source doubled.
_SURVEY_CHILD = """
import json
def say(**answer):
    print(json.dumps(answer))
    raise SystemExit(0)
backend = __BACKEND__
try:
    import torch
except Exception as exc:
    say(ok=False, torch_missing=isinstance(exc, ImportError),
        reason="torch is not importable in this interpreter (%s: %s)" % (type(exc).__name__, exc))
module = getattr(torch, backend, None)
if module is None:
    say(ok=False, torch=torch.__version__, reason="this torch build has no %r backend" % backend)
devices, current = [], 0
try:
    if module.is_available():
        for index in range(int(module.device_count())):
            row = {}
            try:
                props = module.get_device_properties(index)
                row["name"] = getattr(props, "name", None)
                total = getattr(props, "total_memory", None)
                if total:
                    row["total_memory_mb"] = round(total / (1024 ** 2))
            except Exception as exc:
                row["error"] = "%s: %s" % (type(exc).__name__, exc)
            devices.append(row)
        current = int(module.current_device()) if devices else 0
except Exception as exc:
    say(ok=False, torch=torch.__version__, reason="asking torch about %s raised %s: %s" % (backend, type(exc).__name__, exc))
say(ok=True, torch=torch.__version__, devices=devices, current=current)
"""


def _server_python() -> str:
    """The interpreter the server runs under. When that environment has been deleted (a new one is being built over it) its python is gone;
    the base interpreter then answers "no torch" and the cards are listed from the system."""
    if Path(sys.executable).exists():
        return sys.executable
    return getattr(sys, "_base_executable", None) or sys.executable


@dataclass(slots=True)
class TorchDeviceProbe(DeviceProbe):
    """torch's own XPU or CUDA reporting, asked of the server's interpreter or of ``interpreter`` (another environment's)."""

    backend: str = "xpu"
    timeout: float = 60.0
    interpreter: str | None = None
    #: Names the cards by what the system lists when torch is not installed yet.
    system_cards: SystemCards = field(default_factory=SystemCards, repr=False)

    def survey(self) -> DeviceSurvey:
        source = _SURVEY_CHILD.replace("__BACKEND__", repr(self.backend))
        answer = ask_python(self.interpreter or _server_python(), source, self.timeout, isolated=self.interpreter is not None)
        if answer.payload is None:
            current = DeviceReport(present=False, reason=answer.problem, detail=answer.detail or None)
            return DeviceSurvey(current, reason=answer.failure, backend=self.backend)
        return self.read(answer.payload)

    def read(self, payload: dict) -> DeviceSurvey:
        """What the child's answer says."""
        runtime = payload.get("torch")
        if not payload.get("ok"):
            reason = payload.get("reason") or "no device"
            current = DeviceReport(present=False, reason=reason)
            seen = self._seen_by_system() if payload.get("torch_missing") else ()
            return DeviceSurvey(current, seen, None if seen else reason, self.backend, runtime)
        rows = tuple(self._row(row) for row in payload.get("devices") or ())
        if not rows:
            current = DeviceReport(present=False, reason=f"torch {runtime} is installed but sees no {self.backend} device")
            return DeviceSurvey(current, backend=self.backend, runtime=runtime)
        return DeviceSurvey(rows[payload.get("current") or 0], rows, backend=self.backend, runtime=runtime)

    def _row(self, row: dict) -> DeviceReport:
        # A device that answers but not about itself is still there: reporting it absent would tell the user their card is missing.
        error = row.get("error")
        return DeviceReport(present=True, backend=self.backend, name=row.get("name"), total_memory_mb=row.get("total_memory_mb"),
                            detail=None if error is None else f"device is present but its properties could not be read ({error})")

    def _seen_by_system(self) -> tuple[DeviceReport, ...]:
        """Torch is not installed yet (the setup page asks before it is): the adapters the system sees, which is not "torch can use it"."""
        note = "seen by the system; torch checks it after the install"
        return tuple(DeviceReport(present=True, backend=self.backend, name=card.name, detail=note) for card in self.system_cards.list())
