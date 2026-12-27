"""The environment port: what the card is, asked in a child process, and the cache in front of that question."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.ports.environment import DeviceProbe, DeviceReport, DeviceSurvey
from backend.infrastructure.environment.cached_probe import CachedDeviceProbe
from backend.infrastructure.environment.python_child import ask_python, last_answer
from backend.infrastructure.environment.torch_probe import TorchDeviceProbe, _server_python
from backend.tests.support import check, finish

print("-- the answer in a noisy stream --")
banner = ("Rusticl warning: Patched Mesa libclc not detected.\n"
          '{"ok": true, "name": "Intel(R) Arc(TM) B580 Graphics"}\n')
check(last_answer(banner)["name"].startswith("Intel"), "a banner before the answer does not hide it")
check(last_answer("") is None and last_answer("not json at all") is None, "no output and prose have no answer")
check(last_answer('{"name": "x"}') is None, 'a JSON object with no "ok" is not an answer')
check(last_answer('{"ok": true}\n{"ok": false, "reason": "later"}')["reason"] == "later", "of two answers the last one counts")

print("\n-- a child that does not answer says why --")
silent = ask_python(sys.executable, "pass", 60)
check(silent.payload is None and "gave no answer" in silent.problem, f"printing nothing ({silent.problem})")
failed = ask_python(sys.executable, "import sys; sys.exit('boom')", 60)
check("status 1" in failed.problem and "boom" in failed.detail, f"a failing child ({failed.failure})")
missing = ask_python("/nonexistent/python", "pass", 60)
check("could not be run" in missing.problem, f"no interpreter ({missing.problem})")
slow = ask_python(sys.executable, "import time; time.sleep(30)", 0.5)
check("did not answer within" in slow.problem, f"a hang ends at the time limit ({slow.problem})")

print("\n-- the real probe (needs the card) --")
if torch.xpu.is_available():
    survey = TorchDeviceProbe(backend="xpu").survey()
    check(survey.current.present, f"the current device is present ({survey.current.reason!r})")
    check(survey.current in survey.devices and survey.reason is None, f"and is one of the listed devices ({survey.devices})")
else:
    print("  SKIP: no xpu here")

with mock.patch.object(sys, "executable", "/nonexistent/venv/bin/python"):
    check(Path(_server_python()).exists(), "a deleted server environment does not stop the probe (the base interpreter answers)")

print("\n-- a backend with nothing behind it --")
cuda = TorchDeviceProbe(backend="cuda").survey()
check(not cuda.current.present and cuda.current.reason, f"no cuda device ({cuda.current.reason!r})")
check(cuda.devices == () and cuda.reason is None, f"the list was made and is empty, so it carries no reason ({cuda.reason!r})")
unknown = TorchDeviceProbe(backend="nonesuch").survey()
check(unknown.devices == () and unknown.reason, f"a backend torch does not have is a reason, not an exception ({unknown.reason!r})")

print("\n-- the cache: one look answers many questions --")


class _Counting(DeviceProbe):
    def __init__(self, gate: threading.Event | None = None) -> None:
        self.calls, self.gate = 0, gate

    def survey(self) -> DeviceSurvey:
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(10)
        card = DeviceReport(present=True, name=f"look {self.calls}")
        return DeviceSurvey(card, (card,))


clock = [0.0]
inner = _Counting()
cached = CachedDeviceProbe(inner, ttl=30.0, refresh_floor=5.0, now=lambda: clock[0])
check(cached.report().name == "look 1" and cached.survey().devices[0].name == "look 1" and inner.calls == 1,
      "the current device and the list come from the same look")
clock[0] = 31.0
check(cached.report().name == "look 2", "an old answer is asked again")
check(cached.invalidate() and cached.report().name == "look 3", "a refresh asks now")
check(not cached.invalidate() and inner.calls == 3, "a second refresh inside the floor does not")

gate = threading.Event()
inner = _Counting(gate)
cached = CachedDeviceProbe(inner)
answers: list[str] = []
threads = [threading.Thread(target=lambda: answers.append(cached.report().name)) for _ in range(8)]
for thread in threads:
    thread.start()
gate.set()
for thread in threads:
    thread.join(10)
check(inner.calls == 1 and answers == ["look 1"] * 8, f"eight requests at once make one look ({inner.calls}, {answers})")

busy = CachedDeviceProbe(_Counting(), is_busy=lambda: True)
report = busy.report()
check(not report.present and "deliberate" in report.reason and busy.probes_run == 0, "while a run is active the card is left alone")

finish()
