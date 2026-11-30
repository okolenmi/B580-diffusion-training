"""What a node is given when it builds: every declared port present, checked against its declaration."""

from __future__ import annotations

from typing import Any

from .ports import Port


class Inputs:
    """The resolved inputs of one ``build``.

    A port that was not given, or was given ``None``, holds its declared default, so a node reads ``inp.rank`` and never restates the
    default. Reading a name the node does not declare is an error rather than a silent ``None``: a typo fails the first run.
    Ports that only exist once the node resolves (a dynamic node's) are kept as given and read with ``get`` or ``inp["name"]``.
    ``strict=False`` is for params still being edited (``Node.diagnostics``): defaults are filled in, nothing is refused.
    """

    __slots__ = ("_owner", "_ports", "_values")

    def __init__(self, owner: str, ports: dict[str, Port], given: dict[str, Any], strict: bool = True) -> None:
        values: dict[str, Any] = {}
        for name, port in ports.items():
            value = given.get(name)
            if value is None:
                if strict and port.required and port.default is None and not port.multi:
                    raise ValueError(f"{owner}: missing required input {name!r}")
                value = [] if port.multi else port.default
            elif port.multi:
                if strict and not isinstance(value, list):
                    raise TypeError(f"{owner}.{name} is a multi port and must arrive as a list")
            elif port.type is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if strict and port.choices is not None and value is not None and value not in port.choices:
                raise ValueError(f"{owner}: {name}={value!r} is not one of {port.choices}")
            values[name] = value
        for name, value in given.items():
            values.setdefault(name, value)
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_ports", ports)
        object.__setattr__(self, "_values", values)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(f"{self._owner} has no input {name!r}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{self._owner}: inputs are read-only")

    def __getitem__(self, name: str) -> Any:
        return self._values[name]

    def __contains__(self, name: str) -> bool:
        return name in self._values

    def get(self, name: str, default: Any = None) -> Any:
        value = self._values.get(name)
        return default if value is None else value

    def as_dict(self) -> dict[str, Any]:
        return dict(self._values)
