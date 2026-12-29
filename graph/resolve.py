"""Editing-time shape resolution (docs/contracts/resolve.md)."""

from __future__ import annotations

from .addons import part_sockets
from .catalog import port_info
from .inputs import Inputs
from .node import Environment, ExecutionContext, Node, Resolution
from .registry import NodeRegistry


def resolution_dict(cls: type[Node], res: Resolution) -> dict:
    return {
        "state": res.state,
        "inputs": [port_info(p) for p in {**res.inputs, **part_sockets(cls)}.values()],
        "outputs": [port_info(p) for p in res.outputs.values()],
        "choices": {k: list(v) for k, v in res.choices.items()},
        "info": res.info,
        "message": res.message,
        "focus": res.focus,
        "detail": res.detail,
    }


def resolve_node(registry: NodeRegistry, class_name: str, params: dict, env: Environment | None = None, wired: dict | None = None) -> dict:
    """The JSON answer for one node. Raises KeyError for an unknown class; never for bad params."""
    classes, _ = registry.load()
    cls = classes[class_name]
    try:
        res = cls.resolve(dict(params), env, wired)
    except Exception as exc:  # noqa: BLE001 -- editing in progress must not crash the server
        res = Resolution("error", dict(cls.INPUTS), dict(cls.OUTPUTS),
                         message=f"{type(exc).__name__}: {exc}")
    return resolution_dict(cls, res)


def diagnose_node(registry: NodeRegistry, class_name: str, params: dict, env: Environment | None = None) -> dict[str, list[str]]:
    """A node's advice about the params being edited, keyed by input name (``Node.diagnostics``).

    Raises KeyError for an unknown class. What the node itself raises is its answer for params that cannot be read yet
    (a path that does not resolve): the caller decides how to show it."""
    classes, _ = registry.load()
    cls = classes[class_name]
    return cls(ExecutionContext(env=env)).diagnostics(Inputs(cls.__name__, cls.INPUTS, dict(params), strict=False))
