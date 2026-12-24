"""The Node base class, the per-run ExecutionContext and the Completion side channel."""

from __future__ import annotations

import copy
import dataclasses
import threading
import time
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from storage.digest import Digest
from storage.record import Record

from .addons import AddonSet, AddonSlot
from .element import GraphElement
from .events import EventHub, Reporter
from .inputs import Inputs
from .modules import ActionModule, DisplayModule
from .ports import DynamicShape, Port
from .settings import Settings, SettingSpec, SettingsRegistry, SettingsView

@dataclass(frozen=True)
class Completion(Record):
    """How finished a node's outputs are (docs/contracts/runs.md)."""

    state: str = "complete"
    step: int | None = None
    total: int | None = None
    reason: str | None = None

    COMPLETE_STATE: ClassVar[str] = "complete"
    UNFINISHED_STATE: ClassVar[str] = "unfinished"

    def __post_init__(self) -> None:
        if self.state not in (self.COMPLETE_STATE, self.UNFINISHED_STATE):
            raise ValueError(f"Completion.state must be 'complete' or 'unfinished', got {self.state!r}")

    @property
    def unfinished(self) -> bool:
        return self.state == self.UNFINISHED_STATE

    @classmethod
    def unfinished_at(cls, step: int | None = None, total: int | None = None,
                      reason: str | None = "stopped") -> Completion:
        return cls(cls.UNFINISHED_STATE, step=step, total=total, reason=reason)


COMPLETE = Completion()


@dataclass(frozen=True)
class Environment:
    """What the machine offers, supplied by the composition root: named services such as the model
    library. Graph code never looks inside; nodes ask for a service by name."""

    services: dict = field(default_factory=dict, hash=False, compare=False)

    def service(self, name: str) -> Any:
        try:
            return self.services[name]
        except KeyError:
            raise LookupError(f"no {name!r} service is configured") from None

    def has(self, name: str) -> bool:
        return name in self.services


class Task:
    """A stretch of work worth a name: ``with context.task("Encoding latents", total=n) as task: task.update(done)``.

    The reporter gets ``task`` frames (started, progress, finished), so any monitor can show what a long node is doing
    without the node knowing how it is shown. Progress frames are throttled; the first and last always go out.
    """

    INTERVAL_S = 0.5

    def __init__(self, context: ExecutionContext, title: str, total: int | None):
        self.context, self.title, self.total, self.done = context, title, total, 0
        self._started = self._last = 0.0

    def _frame(self, state: str, **extra: Any) -> None:
        self.context.report("task", {"node": self.context.uid, "title": self.title, "state": state, "done": self.done,
                                     "total": self.total, **extra})

    def __enter__(self) -> Task:
        self._started = self._last = time.monotonic()
        self._frame("started")
        return self

    def update(self, done: int, total: int | None = None) -> None:
        self.done = done
        if total is not None:
            self.total = total
        now = time.monotonic()
        if now - self._last >= self.INTERVAL_S:
            self._last = now
            self._frame("progress", seconds=round(now - self._started, 2))

    def __exit__(self, kind, error, trace) -> bool:
        self._frame("finished", seconds=round(time.monotonic() - self._started, 2), ok=kind is None)
        return False


class ExecutionContext:
    """Run-wide infrastructure handed to every node. ``scoped`` gives one node its own copy."""

    def __init__(self, *, cancel_event: threading.Event | None = None, reporter: Reporter | None = None,
                 settings: Settings | None = None, events: EventHub | None = None, runtime: Any = None,
                 env: Environment | None = None):
        self.cancel_event = cancel_event
        self.reporter = reporter
        self.events = events
        self.runtime = runtime
        self.env = env or Environment()
        self._settings = settings if settings is not None else SettingsRegistry().snapshot()
        self.settings: SettingsView | Settings = self._settings
        self.uid: str = ""
        self._upstream: dict[str, Completion] = {}
        self._reported: Completion | None = None
        self._consumers: Callable[[str], tuple[str, ...]] = lambda kind: ()

    def should_cancel(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def scoped(self, uid: str, reads: tuple[str, ...], owner: str,
               upstream: dict[str, Completion] | None = None,
               consumers: Callable[[str], tuple[str, ...]] | None = None) -> ExecutionContext:
        clone = copy.copy(self)
        clone._consumers = consumers or (lambda kind: ())
        clone.uid = uid
        clone.settings = self._settings.view(reads, owner)
        clone._upstream = dict(upstream or {})
        clone._reported = None
        return clone

    def upstream_completion(self, port: str) -> Completion:
        return self._upstream.get(port, COMPLETE)

    def any_upstream_unfinished(self) -> Completion | None:
        for completion in self._upstream.values():
            if completion.unfinished:
                return completion
        return None

    def report_completion(self, completion: Completion) -> None:
        if not isinstance(completion, Completion):
            raise TypeError(f"report_completion needs a Completion, got {type(completion).__name__}")
        self._reported = completion

    @property
    def reported_completion(self) -> Completion | None:
        return self._reported

    def report(self, stream: str, frame: dict) -> None:
        if self.reporter is not None:
            self.reporter.report(stream, frame)

    def note(self, sender: str, stream: str, message: str | None = None, **fields: Any) -> None:
        """A frame on a stream every node shares (``warning``, ``notes``, ...), signed with who sent it."""
        self.report(stream, {"node": sender, **({} if message is None else {"message": message}), **fields})

    def live_consumers(self, kind: str) -> tuple[str, ...]:
        """The nodes anywhere downstream of this one (by any chain of wires) that show live frames of ``kind`` (their class's ``LIVE_FRAMES``)."""
        return self._consumers(kind)

    def send_live(self, kind: str, frame: dict) -> int:
        """Report a live frame on the display stream of every consumer of ``kind``; how many there were. A frame is for a display, never a result."""
        targets = self.live_consumers(kind)
        for uid in targets:
            self.report(f"node:{uid}", frame)
        return len(targets)

    def task(self, title: str, total: int | None = None) -> Task:
        return Task(self, title, total)


@dataclass(frozen=True)
class Resolution:
    """The answer to 'given these params, what does this node look like?'
    (docs/contracts/resolve.md)."""

    state: str
    inputs: dict[str, Port]
    outputs: dict[str, Port]
    choices: dict[str, tuple[str, ...]] = field(default_factory=dict)
    info: str = ""
    message: str | None = None
    focus: str | None = None
    detail: dict = field(default_factory=dict)

    STATES: ClassVar[tuple[str, ...]] = ("ready", "needs_choice", "error")

    def __post_init__(self) -> None:
        if self.state not in self.STATES:
            raise ValueError(f"Resolution.state must be one of {self.STATES}, got {self.state!r}")

    @property
    def ok(self) -> bool:
        return self.state == "ready"


class Node(GraphElement, base=True):
    """Declare ports as class data; do the work in ``make``."""

    OUTPUTS: ClassVar[dict[str, Port]] = {}
    #: Connectors a dynamic node may have once its params are set. The editor lists them apart from the certain ones
    #: when it suggests nodes for a wire; they cannot be wired before the node resolves.
    POSSIBLE_INPUTS: ClassVar[dict[str, Port]] = {}
    POSSIBLE_OUTPUTS: ClassVar[dict[str, Port]] = {}
    ADDON_SLOTS: ClassVar[tuple[AddonSlot, ...]] = ()
    #: Addon kinds the editor adds to a new node of this class (the person can turn them off or remove them). A graph file lists its addons explicitly,
    #: so this changes nothing for graphs that exist.
    DEFAULT_ADDONS: ClassVar[tuple[str, ...]] = ()
    #: Kinds of live frames this node's display takes from producers upstream (``context.send_live``): a node that shows pictures says ``("image",)``.
    LIVE_FRAMES: ClassVar[tuple[str, ...]] = ()
    MODULES: ClassVar[tuple[DisplayModule, ...]] = ()
    ACTIONS: ClassVar[tuple[ActionModule, ...]] = ()
    READS_SETTINGS: ClassVar[tuple[str, ...]] = ()
    #: Params that change the memory peak of a run; the server fingerprints a run by them (docs/contracts/runs.md).
    MEMORY_FIELDS: ClassVar[tuple[str, ...]] = ()
    SETTINGS: ClassVar[tuple[SettingSpec, ...]] = ()
    DYNAMIC: ClassVar[DynamicShape | None] = None
    CATEGORY: ClassVar[str] = "Other"
    #: An experiment that is not proven (``docs/research/``): offered by the editor and accepted by validation only in a graph whose Research mode is on.
    RESEARCH: ClassVar[bool] = False
    ACCEPTS_UNFINISHED: ClassVar[bool] = False

    def __init__(self, context: ExecutionContext | None = None):
        self.context = context or ExecutionContext()
        self.addons = AddonSet(self.ADDON_SLOTS)

    @property
    def uid(self) -> str:
        return self.context.uid

    @property
    def address(self) -> str:
        return self.uid

    @property
    def hub(self) -> EventHub | None:
        return self.context.events

    @classmethod
    def resolve(cls, params: dict, env: Environment | None = None, wired: dict[str, list[str]] | None = None) -> Resolution:  # noqa: ARG003 -- the hook's signature
        """Editing-time shape. Default: the static ports. Dynamic nodes override.

        ``wired`` maps each input named in ``DYNAMIC.wired`` to the output-port names of the wires that feed it, in wire order."""
        return Resolution("ready", dict(cls.INPUTS), dict(cls.OUTPUTS))

    @classmethod
    def runs(cls) -> bool:
        """True when the node does long work after it is built, in ``run``, and hands out its ``final`` outputs then."""
        return cls.run is not Node.run

    def run(self) -> dict[str, Any]:
        """The work that outlasts ``build``: called once, after every node that does not wait for this node's result has been built, so
        the observers of a long run exist before it starts. Returns the node's ``final`` outputs."""
        return {}

    @abstractmethod
    def make(self, inp: Inputs) -> dict[str, Any]:
        """Produce every output key. Optional ports hold their declared default; multi ports are lists in wire order."""

    def diagnostics(self, inp: Inputs) -> dict[str, list[str]]:
        """Optional advice about the inputs as they are being edited (defaults filled in, nothing checked), keyed by input name."""
        return {}

    def upstream_completion(self, port: str) -> Completion:
        return self.context.upstream_completion(port)

    def derived_seed(self, value: int | None) -> int:
        """A node's own seed when set; otherwise one derived from ``seed.base`` and this node's id, so one number
        reproduces a whole graph while no two nodes share a stream. Without a base the derived seed is 0."""
        if value is not None:
            return int(value)
        base = int(self.context.settings.get("seed.base"))
        if base < 0:
            return 0
        return int.from_bytes(Digest().add_text(f"{base}:{self.uid}").raw()[:4], "big")

    def show(self, frame: dict) -> None:
        """What the monitor draws for this node: its display modules read the frame's keys."""
        self.context.report(f"node:{self.uid}", frame)

    def show_status(self, text: str, step: int = 1, *, images: list | None = None, **values: Any) -> None:
        """A frame whose ``status`` line says what the node is doing or did, with the pictures to put under it."""
        self.show({"step": step, "status": text, **({"images": images} if images else {}), **values})

    def note(self, stream: str, message: str | None = None, **fields: Any) -> None:
        """A frame on a stream every node shares, signed with this node's id."""
        self.context.note(self.uid, stream, message, **fields)

    def warn(self, message: str) -> None:
        self.note("warning", message)

    def report_completion(self, completion: Completion) -> None:
        self.context.report_completion(completion)

    def listen_now(self) -> None:
        """Register this node's event handlers with the run now rather than after ``build`` returns. A node whose build is the
        long part of its run (a trainer) calls this first so a page's action can reach it while it works."""
        hub = self.context.events
        if hub is not None and self.EVENTS_IN:
            hub.attach(self.uid, self)

    @classmethod
    def _check_declaration(cls) -> None:
        super()._check_declaration()
        name = cls.__name__
        cls._check_ports("OUTPUTS", cls.OUTPUTS)
        for label, ports, certain in (("POSSIBLE_INPUTS", cls.POSSIBLE_INPUTS, cls.INPUTS), ("POSSIBLE_OUTPUTS", cls.POSSIBLE_OUTPUTS, cls.OUTPUTS)):
            if ports and cls.DYNAMIC is None:
                raise TypeError(f"{name}.{label} only makes sense on a DYNAMIC node: a static node's ports are all certain")
            cls._check_ports(label, ports)
            for key in ports:
                if key in certain:
                    raise TypeError(f"{name}.{label}[{key!r}] repeats a port the node already declares")
        if not cls.OUTPUTS and cls.DYNAMIC is None:
            raise TypeError(f"{name} is concrete but declares no OUTPUTS (and is not DYNAMIC)")
        if cls.DYNAMIC is not None:
            for dep in cls.DYNAMIC.depends_on:
                if dep not in cls.INPUTS:
                    raise TypeError(f"{name}.DYNAMIC depends on unknown port {dep!r}")
            if cls.resolve.__func__ is Node.resolve.__func__:
                raise TypeError(f"{name} is DYNAMIC but does not override resolve()")
        slot_names = [s.name for s in cls.ADDON_SLOTS]
        if not all(isinstance(s, AddonSlot) for s in cls.ADDON_SLOTS) or len(set(slot_names)) != len(slot_names) \
                or "events" in slot_names:
            raise TypeError(f"{name}.ADDON_SLOTS must be unique AddonSlot objects ('events' is every host's own)")
        if not isinstance(cls.MODULES, tuple) or not all(isinstance(m, DisplayModule) for m in cls.MODULES):
            raise TypeError(f"{name}.MODULES must be a tuple of DisplayModule")
        if len({m.name for m in cls.MODULES}) != len(cls.MODULES):
            raise TypeError(f"{name}.MODULES has duplicate names")
        if not isinstance(cls.ACTIONS, tuple) or not all(isinstance(a, ActionModule) for a in cls.ACTIONS):
            raise TypeError(f"{name}.ACTIONS must be a tuple of ActionModule")
        if len({a.name for a in cls.ACTIONS}) != len(cls.ACTIONS):
            raise TypeError(f"{name}.ACTIONS has duplicate names")
        for action in cls.ACTIONS:
            ev = cls.EVENTS_IN.get(action.event)
            if ev is None:
                raise TypeError(f"{name}.ACTIONS[{action.name!r}] names event {action.event!r}, which is not in EVENTS_IN")
            try:
                ev.payload(**action.defaults)
            except TypeError as exc:
                raise TypeError(f"{name}.ACTIONS[{action.name!r}].defaults do not build a {ev.payload.__name__}: {exc}") from exc
        if not isinstance(cls.READS_SETTINGS, tuple) or not all(isinstance(k, str) for k in cls.READS_SETTINGS):
            raise TypeError(f"{name}.READS_SETTINGS must be a tuple of keys")
        unknown = [f for f in cls.MEMORY_FIELDS if f not in cls.INPUTS]
        if unknown:
            raise TypeError(f"{name}.MEMORY_FIELDS names {unknown}, which are not inputs")
        if cls.SETTINGS:
            cls.SETTINGS = tuple(dataclasses.replace(s, contributed_by=name) for s in cls.SETTINGS)
