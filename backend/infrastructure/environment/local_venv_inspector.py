"""Virtual environments read from disk and by running their interpreter."""

from __future__ import annotations

import os

from ...application.ports.venv_inspection import VenvDevice, VenvInventory, VenvInspector, find_interpreter
from .python_child import ask_python
from .torch_probe import TorchDeviceProbe

_INVENTORY_CHILD = """
import json, sys
import importlib.metadata as md
seen, out = set(), []
for dist in md.distributions():
    try:
        name, version = dist.metadata["Name"], dist.version
    except Exception:
        continue
    if name and name.lower() not in seen:
        seen.add(name.lower())
        out.append([name, version or ""])
print(json.dumps({"ok": True, "python": "%d.%d.%d" % sys.version_info[:3], "packages": out}))
"""


class LocalVenvInspector(VenvInspector):
    def __init__(self, timeout: float = 60.0, device_timeout: float = 180.0) -> None:
        self.timeout = timeout
        #: Longer: the first torch import of a freshly installed environment compiles its caches.
        self.device_timeout = device_timeout

    def inspect(self, venv_dir: str) -> VenvInventory:
        interpreter = find_interpreter(venv_dir) if venv_dir.strip() else None
        if interpreter is None:
            where = "bin/python" if os.name != "nt" else "Scripts\\python.exe"
            return VenvInventory(None, error=f"no Python found in {venv_dir or 'that folder'}: expected {where} in a virtualenv folder")
        answer = ask_python(interpreter, _INVENTORY_CHILD, self.timeout, isolated=True)
        if answer.payload is None or not answer.payload.get("ok"):
            return VenvInventory(interpreter, error=f"no package list: {answer.failure or interpreter}")
        packages = tuple((str(n), str(v)) for n, v in answer.payload.get("packages", ()))
        return VenvInventory(interpreter, answer.payload.get("python"), packages)

    def device(self, venv_dir: str) -> VenvDevice:
        interpreter = find_interpreter(venv_dir) if venv_dir.strip() else None
        if interpreter is None:
            return VenvDevice(False, reason="no Python found in that folder")
        survey = TorchDeviceProbe(backend="xpu", timeout=self.device_timeout, interpreter=interpreter).survey()
        found = survey.current
        # The wizard shows the card's name and size, so one that cannot say them does not count as seen.
        present = found.present and found.name is not None
        memory_mb = None if found.total_memory_mb is None else round(found.total_memory_mb)
        return VenvDevice(present, found.name, memory_mb, survey.runtime, None if present else found.reason or found.detail)
