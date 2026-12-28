"""Port, Group and the other declarations a node class carries.

Everything here is pure data: nodes declare, the catalog serialises, the editor draws,
the validator checks. Nothing in this module runs a node.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from storage.record import Record, is_number

FIELD_TYPES = (bool, int, float, str, Path, list, dict, tuple)
SLOT_PREFIX = "slot:"  # a slot's socket on its host, so a wire can fill the slot like an addon would


#: An output is ``live`` when the node's ``build`` makes it, ``final`` when its ``run`` does: nodes wired to a final output wait for the run.
WHEN = ("live", "final")


@dataclass(frozen=True)
class Port:
    """One named input or output slot.

    A port with a primitive type and no wire is a *field*: its value lives in the
    node's params. Presentation hints (``label`` .. ``ui``) never affect execution.
    """

    name: str
    type: Any
    required: bool = True
    default: Any = None
    doc: str = ""
    choices: tuple[str, ...] | None = None
    visible_when: tuple[str, Any] | None = None
    widget_only: bool = False
    multi: bool = False
    when: str = "live"
    picker: str | None = None
    label: str = ""
    group: str = ""
    advanced: bool = False
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    ui: dict = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        if self.when not in WHEN:
            raise ValueError(f"Port {self.name!r}: when must be one of {WHEN}, got {self.when!r}")
        self._check_numbers()
        if self.multi and self.widget_only:
            raise ValueError(f"Port {self.name!r}: a multi port needs a wire socket")
        if self.choices is not None:
            self._check_choices()
        if self.visible_when is not None:
            if not (isinstance(self.visible_when, tuple) and len(self.visible_when) == 2
                    and isinstance(self.visible_when[0], str)):
                raise TypeError(f"Port {self.name!r}: visible_when must be (port_name, value)")

    def _check_numbers(self) -> None:
        for bound in ("minimum", "maximum", "step"):
            value = getattr(self, bound)
            if value is not None and not is_number(value):
                raise TypeError(f"Port {self.name!r}: {bound} must be a number, got {value!r}")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"Port {self.name!r}: minimum {self.minimum} exceeds maximum {self.maximum}")
        if self.step is not None and self.step <= 0:
            raise ValueError(f"Port {self.name!r}: step must be positive")

    def _check_choices(self) -> None:
        if self.type is not str:
            raise TypeError(f"Port {self.name!r}: choices need a str port")
        if not isinstance(self.choices, tuple) or not self.choices or not all(isinstance(c, str) for c in self.choices):
            raise TypeError(f"Port {self.name!r}: choices must be a non-empty tuple of str")
        if self.default is not None and self.default not in self.choices:
            raise ValueError(f"Port {self.name!r}: default {self.default!r} is not in choices")


@dataclass(frozen=True)
class Group(Record):
    """A named section of fields on a node. Ports opt in with ``Port.group``."""

    id: str
    label: str
    collapsed: bool = False
    advanced: bool = False
    visible_when: tuple[str, Any] | None = None
    doc: str = ""


@dataclass(frozen=True)
class DynamicShape(Record):
    """Marks a node whose ports depend on its params, and on what feeds the input ports named in ``wired``; ``resolve`` computes them.

    ``check``: the editor resolves when the person presses the node's Check button (and when the document opens), not
    while a param is being typed. For params that are typed text, where every half-typed value would be an error."""

    depends_on: tuple[str, ...] = ()
    debounce_ms: int = 300
    wired: tuple[str, ...] = ()
    check: bool = False

    def __post_init__(self) -> None:
        if not (self.depends_on or self.wired) or not all(isinstance(n, str) for n in (*self.depends_on, *self.wired)):
            raise TypeError("DynamicShape needs depends_on or wired: a tuple of port names")
        if self.debounce_ms < 0:
            raise ValueError("DynamicShape.debounce_ms must not be negative")


@dataclass(frozen=True)
class EventIn:
    """``scoped`` lets the event reach this node without a wire: when an emitter's scope chain (its host, a frame, the
    graph) contains this node's scope, the node hears the event (docs/internals/addons.md)."""

    payload: type
    handler: str
    doc: str = ""
    label: str = ""
    scoped: bool = False


@dataclass(frozen=True)
class EventOut:
    payload: type
    doc: str = ""
    label: str = ""


def type_name(t: Any) -> str:
    return getattr(t, "__name__", None) or str(t)


def is_field(port: Port) -> bool:
    """A port a person fills in rather than wires: a primitive type."""
    return isinstance(port.type, type) and port.type in FIELD_TYPES


def is_resource(t: Any) -> bool:
    """A live object with one owner (``RESOURCE = True`` on its class), not a value that never changes after the node that made it."""
    return bool(getattr(t, "RESOURCE", False))


def is_incorporated(t: Any) -> bool:
    """A part of its host's mechanism (``INCORPORATED = True`` on its class): the host drives it while it works, so one output
    feeds one host, and the host reads the part's settings when it uses them, not once."""
    return bool(getattr(t, "INCORPORATED", False))


def type_mro_names(t: Any) -> list[str]:
    mro = getattr(t, "__mro__", None)
    return [c.__name__ for c in mro] if mro else [type_name(t)]


def types_compatible(out_type: Any, in_type: Any) -> bool:
    """True when a value of ``out_type`` may feed a port of ``in_type``."""
    if in_type is Any or out_type is Any:
        return True
    if isinstance(out_type, type) and isinstance(in_type, type):
        return issubclass(out_type, in_type)
    return True
