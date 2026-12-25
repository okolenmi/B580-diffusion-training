"""What a node and an addon have in common: parameters, groups and events declared as class data, checked when the class is
declared, and a ``make`` that receives the completed inputs."""

from __future__ import annotations

import inspect
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

from .events import EventType
from .inputs import Inputs
from .ports import SLOT_PREFIX, EventIn, EventOut, Group, Port, is_field

MAX_UNGROUPED_FIELDS = 8


class GraphElement(ABC):
    """A thing a person places in a graph and configures."""

    INPUTS: ClassVar[dict[str, Port]] = {}
    GROUPS: ClassVar[tuple[Group, ...]] = ()
    EVENTS_IN: ClassVar[dict[str, EventIn]] = {}
    EVENTS_OUT: ClassVar[dict[str, EventOut]] = {}
    DISPLAY_NAME: ClassVar[str | None] = None

    def __init_subclass__(cls, base: bool = False, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._base = base
        if not cls.is_base():
            cls._check_declaration()

    @classmethod
    def is_base(cls) -> bool:
        """A class others build on: it declares shared behaviour, not something a person can add."""
        return inspect.isabstract(cls) or cls.__dict__.get("_base", False)

    @classmethod
    def title(cls) -> str:
        if cls.DISPLAY_NAME:
            return cls.DISPLAY_NAME
        name = cls.__name__.removesuffix("Node") or cls.__name__
        return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)

    @classmethod
    def summary(cls) -> str:
        """The first paragraph of the class's docstring."""
        return (cls.__doc__ or "").strip().split("\n\n")[0]

    @classmethod
    def _check_declaration(cls) -> None:
        cls._check_ports("INPUTS", cls.INPUTS)
        if cls.build is not GraphElement.build:
            raise TypeError(f"{cls.__name__} overrides build(); implement make(inp) instead")
        cls._check_groups()
        cls._check_events("EVENTS_IN", cls.EVENTS_IN, EventIn)
        cls._check_events("EVENTS_OUT", cls.EVENTS_OUT, EventOut)

    @classmethod
    def _check_ports(cls, label: str, ports: Any) -> None:
        if not isinstance(ports, dict):
            raise TypeError(f"{cls.__name__}.{label} must be a dict")
        for key, port in ports.items():
            if not isinstance(port, Port) or port.name != key:
                raise TypeError(f"{cls.__name__}.{label}[{key!r}] must be a Port named {key!r}")
            # a dot names an addon's parameter on its host, the prefix names a slot's socket
            if "." in key or key.startswith(SLOT_PREFIX):
                raise TypeError(f"{cls.__name__}.{label}[{key!r}]: a port name may not contain '.' or start with {SLOT_PREFIX!r}")

    @classmethod
    def _check_groups(cls) -> None:
        name = cls.__name__
        ids = [g.id for g in cls.GROUPS if isinstance(g, Group)]
        if len(ids) != len(cls.GROUPS) or len(set(ids)) != len(ids):
            raise TypeError(f"{name}.GROUPS must be unique Group objects")
        for group in cls.GROUPS:
            if group.visible_when is not None and group.visible_when[0] not in cls.INPUTS:
                raise TypeError(f"{name}: group {group.id!r} visible_when names unknown port {group.visible_when[0]!r}")
        for key, port in cls.INPUTS.items():
            if port.visible_when is not None and port.visible_when[0] not in cls.INPUTS:
                raise TypeError(f"{name}.INPUTS[{key!r}].visible_when names unknown port {port.visible_when[0]!r}")
            if port.group and port.group not in ids:
                raise TypeError(f"{name}.INPUTS[{key!r}] is in unknown group {port.group!r}")
        fields = sum(is_field(p) for p in cls.INPUTS.values())
        if fields > MAX_UNGROUPED_FIELDS and not cls.GROUPS:
            raise TypeError(f"{name} has {fields} fields; declare GROUPS (limit {MAX_UNGROUPED_FIELDS} without)")

    @classmethod
    def _check_events(cls, label: str, ports: dict, kind: type) -> None:
        for key, ev in ports.items():
            if not isinstance(ev, kind) or not (isinstance(ev.payload, type) and issubclass(ev.payload, EventType)):
                raise TypeError(f"{cls.__name__}.{label}[{key!r}] needs an {kind.__name__} with an EventType payload")
            if kind is EventIn and not callable(getattr(cls, ev.handler, None)):
                raise TypeError(f"{cls.__name__}.{label}[{key!r}] handler {ev.handler!r} is not a method")

    @property
    @abstractmethod
    def address(self) -> str:
        """Where the element sits in the scope tree: what its events come from."""

    @property
    @abstractmethod
    def hub(self) -> Any:
        """The run's event hub, or None outside a run."""

    def build(self, **given) -> Any:
        """What the runner calls; an element implements ``make``, not this: checks and completes the inputs against the declaration,
        then ``make``s."""
        return self.make(Inputs(type(self).__name__, self.INPUTS, given))

    @abstractmethod
    def make(self, inp: Inputs) -> Any:
        """What the element contributes to the run."""

    def emit(self, port: str, event: EventType) -> None:
        """Emit on one of the declared event outputs (run thread only)."""
        if port not in self.EVENTS_OUT:
            raise KeyError(f"{type(self).__name__} declares no event output {port!r}")
        if self.hub is not None:
            self.hub.emit(self.address, port, event)

    def error(self, message: str) -> ValueError:
        """The exception for a problem the person can fix, named after this element: ``raise self.error("the size must ...")``."""
        return ValueError(f"{self.DISPLAY_NAME or type(self).__name__}: {message}")

    @contextmanager
    def refusing(self, *errors: type[Exception]) -> Iterator[None]:
        """What inside raises one of ``errors`` (``ValueError`` without any) is this element refusing, said under its name."""
        caught = errors or (ValueError,)
        try:
            yield
        except caught as error:
            raise self.error(str(error)) from error

    def close(self) -> None:  # noqa: B027 - an optional hook: most elements hold nothing to release
        """Called once when the run ends, for elements the runtime retained."""
