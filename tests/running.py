"""Running a graph the way the checks do: on the host, with the reported frames kept, optionally stopped part way."""

from __future__ import annotations

import threading

from console import NodeTrace
from engine.runtime.factory import make_runtime
from graph import GraphDoc, GraphRunner, NodeRegistry
from graph.node import Environment
from hardware.accelerator import Accelerator

REGISTRY = NodeRegistry(packages=("nodes", "tests.pipeline_nodes"))


class Trace:
    """Collects reporter frames. ``stop(trace, stream, frame)`` answering true ends the run; ``on_step(n)`` hears every finished training step."""

    def __init__(self, cancel: threading.Event, stop=None, on_step=None):
        self.frames: list[tuple[str, dict]] = []
        self.cancel, self.stop, self.on_step = cancel, stop, on_step

    def report(self, stream, frame):
        self.frames.append((stream, frame))
        if self.on_step is not None and frame.get("name") == "step_finished":
            self.on_step(self.steps())
        if self.stop is not None and self.stop(self, stream, frame):
            self.cancel.set()

    def steps(self) -> int:
        return sum(1 for _, f in self.frames if f.get("name") == "step_finished")


def run_document(doc: GraphDoc, services: dict, *, stop=None, on_step=None, commands=None):
    """Validate and run ``doc`` with ``services``; returns ``(validation, outcome, trace)``."""
    cancel = threading.Event()
    trace = Trace(cancel, stop, on_step)
    runner = GraphRunner(REGISTRY, reporter=trace, env=Environment(services=services), runtime_factory=make_runtime,
                         observer=NodeTrace(doc, Accelerator("cpu"), None), commands=commands)
    validation = runner.validate(doc)
    return validation, runner.run(doc, cancel), trace
