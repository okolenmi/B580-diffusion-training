"""The run-wide runtime a composition root hands to ``GraphRunner(runtime_factory=...)``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hardware.accelerator import Accelerator, resolve_device
from .determinism import Determinism
from .memory import ResidencyManager
from .policy import MemoryPolicy


@dataclass
class Runtime:
    """What nodes reach as ``context.runtime``. Nodes must work when it is ``None`` (no residency management)."""

    residency: ResidencyManager
    determinism: Determinism
    denoisers: Any = None  # the generation nodes' shelf of kept denoisers (engine.generate.shelf), made by the first Sampler
    warm: Any = None  # what a process that outlives its run keeps for the next one (engine.generate.warm); None = nothing is kept


def make_runtime(context, warm: Any = None) -> Runtime:
    settings = context.settings
    if warm is not None:
        warm.begin_run()
    manager = ResidencyManager(Accelerator(resolve_device(settings.get("device.default"))), MemoryPolicy.from_settings(settings),
                               report=lambda frame: context.report("memory", frame))
    return Runtime(manager, Determinism.from_settings(settings).apply(), warm=warm)
