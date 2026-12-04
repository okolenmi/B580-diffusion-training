"""Running a validated graph (docs/contracts/runs.md)."""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from collections.abc import Callable

from .commands import ActionDispatcher
from .addons import GRAPH, SLOT_PREFIX, Addon, AddonBuilder, HostContext, end_of, split_port
from .document import GraphDoc
from .events import EventError, EventHub, RunStopped, Reporter, Wire
from .node import COMPLETE, Completion, Environment, ExecutionContext, Node
from .registry import NodeRegistry
from .settings import SettingsRegistry
from .schedule import BUILD
from .validate import Validation, validate

logger = logging.getLogger(__name__)

RUN_STREAM = "graph:run"


@dataclass(frozen=True)
class NodeResult:
    uid: str
    ok: bool
    outputs: dict
    error: str | None
    duration_ms: float
    state: str


@dataclass(frozen=True)
class RunOutcome:
    results: tuple[NodeResult, ...]
    error: str | None
    stopped: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


class RunObserver(Protocol):
    def node_state(self, uid: str, state: str, detail: dict) -> None: ...
    def node_done(self, result: NodeResult) -> None: ...
    def run(self, state: str, error: str | None) -> None: ...


def describe(value: Any, depth: int = 0) -> Any:
    """JSON-safe view of an output. The real object only ever feeds the next node."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth < 3 and isinstance(value, (list, tuple)):
        return [describe(v, depth + 1) for v in list(value)[:20]]
    if depth < 3 and isinstance(value, dict):
        return {str(k): describe(v, depth + 1) for k, v in list(value.items())[:20]}
    return {"_type": type(value).__name__, "_repr": repr(value)[:200]}


def _default_releaser() -> None:
    gc.collect()


@dataclass
class GraphRunner:
    registry: NodeRegistry
    settings_registry: SettingsRegistry | None = None
    reporter: Reporter | None = None
    observer: RunObserver | None = None
    app_defaults: dict = field(default_factory=dict)
    releaser: Callable[[], None] = _default_releaser
    runtime_factory: Callable[[ExecutionContext], Any] | None = None
    env: Environment | None = None
    #: Where a page's commands come from while a run is live (graph/commands.py); bound to each run's hub.
    commands: ActionDispatcher | None = None

    def validate(self, doc: GraphDoc) -> Validation:
        return validate(doc, self.registry, self._settings(), self.env)

    def _settings(self) -> SettingsRegistry:
        if self.settings_registry is None:
            self.settings_registry = self.registry.settings_registry()
        return self.settings_registry

    def run(self, doc: GraphDoc, cancel_event: threading.Event | None = None) -> RunOutcome:
        cancel = cancel_event or threading.Event()
        doc = doc.for_run()
        validation = self.validate(doc)
        if not validation.ok:
            first = validation.errors[0]
            extra = f" (+{len(validation.errors) - 1} more)" if len(validation.errors) > 1 else ""
            return RunOutcome((), f"graph invalid: {first.message}{extra}")
        execution = _Execution(self, doc, validation, cancel)
        execution.announce("run_started")
        try:
            steps = (validation.steps or []) if execution.start() else []
            for step in steps:
                if not (execution.build(step.uid) if step.kind == BUILD else execution.run(step.uid)):
                    break
            return execution.finish()
        finally:
            execution.close()

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _wire_events(doc: GraphDoc, classes: dict, addon_classes: dict, hub: EventHub) -> None:
        for edge in doc.event_edges:
            _, target_cls, _ = end_of(doc, edge.to_node, classes, addon_classes)
            handler = target_cls.EVENTS_IN[edge.to_port].handler
            hub.connect(Wire(edge.from_node, edge.from_port, edge.to_node, edge.to_port), handler)

    @staticmethod
    def _gather(doc: GraphDoc, uid: str, validation: Validation, outputs_by: dict,
                addon_ports: dict | None = None) -> tuple[dict, dict[str, dict], dict[str, list]]:
        """What a node is built with, split three ways: its own inputs, the wired parameters of its addons by addon id,
        and the objects wired into its addon slots."""
        spec = doc.node(uid)
        resolution = validation.resolutions[uid]
        inputs = dict(spec.params)
        wired: dict[str, list] = {}
        addon_wired: dict[str, dict] = {}
        slot_wired: dict[str, list] = {}
        for edge in doc.edges_to(uid):
            value = outputs_by[edge.from_node][edge.from_port]
            if edge.to_port.startswith(SLOT_PREFIX):
                slot_wired.setdefault(edge.to_port, []).append(value)
            elif split_port(edge.to_port):
                addon_id, param = split_port(edge.to_port)
                addon_wired.setdefault(addon_id, {})[param] = value
            else:
                wired.setdefault(edge.to_port, []).append(value)
        for name, values in wired.items():
            inputs[name] = values if resolution.inputs[name].multi else values[0]
        for name, port in resolution.inputs.items():
            if name in inputs:
                continue
            if port.multi:
                inputs[name] = []
            elif port.default is not None:
                inputs[name] = port.default
        for socket in [n for n in inputs if n.startswith(SLOT_PREFIX)]:
            del inputs[socket]
        return inputs, addon_wired, slot_wired

    @staticmethod
    def _check_outputs(uid: str, validation: Validation, outputs: dict, when: str) -> None:
        expected = {name for name, port in validation.resolutions[uid].outputs.items() if port.when == when}
        missing = expected - set(outputs)
        if missing:
            raise ValueError(f"{'build' if when == 'live' else 'run'}() did not produce declared output(s) {sorted(missing)}")

    @staticmethod
    def _runs_after_stop(cls: type[Node], edges_in, upstream: dict, outputs_by: dict) -> bool:
        if not cls.ACCEPTS_UNFINISHED or not any(c.unfinished for c in upstream.values()):
            return False
        return all(e.from_node in outputs_by for e in edges_in)

    # Frames carry the wall clock: this stream also carries the memory readings, which are stamped with it by the process that took them,
    # and a chart draws one x axis from all the frames of a stream.
    def _state(self, uid: str, state: str, detail: dict) -> None:
        frame = {"kind": "node_state", "uid": uid, "state": state, "t": round(time.time(), 4),
                 "detail": detail}
        if self.reporter is not None:
            self.reporter.report(RUN_STREAM, frame)
        if self.observer is not None:
            try:
                self.observer.node_state(uid, state, detail)
            except Exception:  # noqa: BLE001 -- observers never abort a run
                logger.exception("observer.node_state failed")

    def _done(self, result: NodeResult) -> None:
        if self.observer is not None:
            try:
                self.observer.node_done(result)
            except Exception:  # noqa: BLE001
                logger.exception("observer.node_done failed")

    def _run_frame(self, state: str, error: str | None) -> None:
        frame = {"kind": "run", "state": state, "t": round(time.time(), 4), "error": error}
        if self.reporter is not None:
            self.reporter.report(RUN_STREAM, frame)
        if self.observer is not None:
            try:
                self.observer.run(state, error)
            except Exception:  # noqa: BLE001
                logger.exception("observer.run failed")


class _Execution:
    """One run of a validated graph: the nodes built so far, what they produced, and how the run ends."""

    def __init__(self, runner: GraphRunner, doc: GraphDoc, validation: Validation, cancel: threading.Event) -> None:
        self.runner, self.doc, self.validation, self.cancel = runner, doc, validation, cancel
        self.classes, _ = runner.registry.load()
        order = validation.order or []
        self.hub = EventHub(runner.reporter, ranks={uid: i for i, uid in enumerate(order)})
        self.hub.set_stop_callback(lambda ev: cancel.set())
        self.addon_classes = runner.registry.addons()
        runner._wire_events(doc, self.classes, self.addon_classes, self.hub)
        settings = runner._settings().snapshot(doc.settings, runner.app_defaults)
        self.context = ExecutionContext(cancel_event=cancel, reporter=runner.reporter, settings=settings,
                                        events=self.hub, env=runner.env)
        if runner.runtime_factory is not None:
            self.context.runtime = runner.runtime_factory(self.context)
        self.outputs_by: dict[str, dict] = {}
        self.completion_by: dict[str, Completion] = {}
        self.long: dict[str, tuple[Node, ExecutionContext, float]] = {}  # built nodes whose run is still to come
        self.retained: dict[str, Node] = {}  # nodes that listen to events stay alive until the run ends
        self.addons = AddonBuilder(self.addon_classes, self.hub)
        if runner.commands is not None:
            runner.commands.bind(self.hub, {n.uid: self.classes[n.class_name] for n in doc.nodes if n.class_name in self.classes})
        self.addons_built: list[Addon] = []
        self.results: list[NodeResult] = []
        self.error: str | None = None

    def start(self) -> bool:
        """Build the graph's own addons before any node; False when one fails."""
        try:
            _, made = self.addons.build(HostContext(GRAPH, self.context, GRAPH), None, self.doc.addons, {}, {})
        except Exception as exc:  # noqa: BLE001 -- a failing addon is a normal outcome
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        self.addons_built.extend(made)
        return True

    def live_consumers(self, uid: str, kind: str) -> tuple[str, ...]:
        """The nodes below ``uid`` whose class takes live frames of ``kind``."""
        return tuple(n for n in self.doc.downstream(uid) if kind in getattr(self.classes.get(self.doc.node(n).class_name), "LIVE_FRAMES", ()))

    def announce(self, state: str) -> None:
        self.runner._run_frame(state, self.error)

    def build(self, uid: str) -> bool:
        """Build one node; False when the run has to stop here (the node failed). A node with a ``run`` waits for it to be recorded."""
        runner = self.runner
        cls = self.classes[self.doc.node(uid).class_name]
        edges_in = self.doc.edges_to(uid)
        upstream = {e.to_port: self.completion_by.get(e.from_node, COMPLETE) for e in edges_in}
        if self.cancel.is_set():
            self.hub.mark_stopped()
            if not runner._runs_after_stop(cls, edges_in, upstream, self.outputs_by):
                runner._state(uid, "skipped", {})
                self.results.append(NodeResult(uid, True, {}, None, 0.0, "skipped"))
                return True
        inputs, addon_wired, slot_wired = runner._gather(self.doc, uid, self.validation, self.outputs_by)
        node_context = self.context.scoped(uid, cls.READS_SETTINGS, cls.__name__, upstream,
                                           consumers=lambda kind, uid=uid: self.live_consumers(uid, kind))
        runner._state(uid, "running", {})
        started = time.monotonic()
        try:
            node = cls(node_context)
            node.addons, made = self.addons.build(HostContext(uid, node_context, cls.__name__), cls,
                                                  self.doc.node(uid).addons, addon_wired, slot_wired)
            self.addons_built.extend(made)
            outputs = node.build(**inputs)
            runner._check_outputs(uid, self.validation, outputs, "live")
            if cls.EVENTS_IN:
                self.retained[uid] = node
                self.hub.attach(uid, node)
            self.hub.drain()
        except Exception as exc:  # noqa: BLE001 -- a failing node is a normal outcome
            return self._failed(uid, started, exc)
        self.outputs_by[uid] = outputs
        self.completion_by[uid] = node_context.reported_completion or node_context.any_upstream_unfinished() or COMPLETE
        if cls.runs():
            self.long[uid] = (node, node_context, started)
            return True
        self._done(uid, started, outputs)
        return True

    def run(self, uid: str) -> bool:
        """Run the node that was built for it (its final outputs appear); False when the run has to stop here."""
        entry = self.long.pop(uid, None)
        if entry is None:
            return True  # never built: skipped
        node, node_context, started = entry
        runner = self.runner
        cls = type(node)
        if self.cancel.is_set() and not cls.ACCEPTS_UNFINISHED:
            runner._state(uid, "skipped", {})
            self.results.append(NodeResult(uid, True, {}, None, 0.0, "skipped"))
            return True
        try:
            finals = node.run()
            runner._check_outputs(uid, self.validation, finals, "final")
            self.hub.drain()
        except Exception as exc:  # noqa: BLE001 -- a failing node is a normal outcome
            return self._failed(uid, started, exc)
        outputs = {**self.outputs_by[uid], **finals}
        self.outputs_by[uid] = outputs
        self.completion_by[uid] = node_context.reported_completion or node_context.any_upstream_unfinished() or COMPLETE
        self._done(uid, started, outputs)
        return True

    def _done(self, uid: str, started: float, outputs: dict) -> None:
        duration = (time.monotonic() - started) * 1000
        result = NodeResult(uid, True, {k: describe(v) for k, v in outputs.items()}, None, duration, "done")
        self.results.append(result)
        self.runner._state(uid, "done", {"duration_ms": round(duration, 1)})
        self.runner._done(result)

    def _failed(self, uid: str, started: float, exc: Exception) -> bool:
        message = f"{type(exc).__name__}: {exc}"
        result = NodeResult(uid, False, {}, message, (time.monotonic() - started) * 1000, "failed")
        self.results.append(result)
        self.runner._state(uid, "failed", {"error": message})
        self.runner._done(result)
        self.error = message
        return False

    def finish(self) -> RunOutcome:
        stopped = self.cancel.is_set()
        if stopped and self.error is None:
            self.hub.mark_stopped()
            try:
                self.hub.emit("run", "run_stopped", RunStopped())
            except EventError as exc:
                self.error = str(exc)
        self.announce("run_failed" if self.error else ("run_stopped" if stopped else "run_finished"))
        return RunOutcome(tuple(self.results), self.error, stopped)

    def close(self) -> None:
        """Close the retained nodes, last built first, then let the process give back what the run held."""
        if self.runner.commands is not None:
            self.runner.commands.unbind()
        for addon in reversed(self.addons_built):
            try:
                addon.close()
            except Exception:  # noqa: BLE001
                logger.exception("closing addon %s failed", addon.address)
        for uid in reversed(list(self.retained)):
            try:
                self.retained[uid].close()
            except Exception:  # noqa: BLE001 -- cleanup must not lose results
                logger.exception("closing node %s failed", uid)
        try:
            self.runner.releaser()
        except Exception:  # noqa: BLE001
            logger.exception("memory release after a run failed")
