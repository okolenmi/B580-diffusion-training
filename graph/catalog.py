"""Serialising node classes for the editor (docs/contracts/catalog.md). Never instantiates a node."""

from __future__ import annotations

from typing import Any
from collections.abc import Iterable

from storage.record import Plain, short_repr

from .addons import Addon, part_sockets, slots_of
from .element import GraphElement
from .node import Node
from .ports import EventIn, EventOut, Port, is_field, is_incorporated, is_resource, type_mro_names, type_name
from .registry import NodeRegistry
from .settings import SettingsRegistry

CATALOG_FORMAT = 1


_json_value = Plain(unknown=short_repr)


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def port_info(port: Port) -> dict:
    return {
        "name": port.name, "label": port.label or _label(port.name), "type": type_name(port.type),
        "type_mro": type_mro_names(port.type), "required": port.required, "default": _json_value(port.default),
        "doc": port.doc, "group": port.group, "advanced": port.advanced, "unit": port.unit,
        "minimum": port.minimum, "maximum": port.maximum, "step": port.step,
        "choices": list(port.choices) if port.choices else None, "picker": port.picker,
        "visible_when": [port.visible_when[0], _json_value(port.visible_when[1])] if port.visible_when else None,
        "widget_only": port.widget_only, "multi": port.multi, "when": port.when, "resource": is_resource(port.type), "incorporated": is_incorporated(port.type), "field": is_field(port),
        "ui": _json_value(dict(port.ui)),
    }


def event_port_info(name: str, port: EventIn | EventOut) -> dict:
    return {"name": name, "label": port.label or _label(name), "doc": port.doc,
            "payload": type_name(port.payload), "payload_mro": type_mro_names(port.payload),
            "scoped": bool(getattr(port, "scoped", False))}


def has_diagnostics(cls: type[Node]) -> bool:
    return cls.diagnostics is not Node.diagnostics


def _element_info(cls: type[GraphElement]) -> dict:
    return {
        "doc": cls.summary(),
        "inputs": [port_info(p) for p in cls.INPUTS.values()],
        "groups": [_json_value(g) for g in cls.GROUPS],
        "events_in": [event_port_info(n, p) for n, p in cls.EVENTS_IN.items()],
        "events_out": [event_port_info(n, p) for n, p in cls.EVENTS_OUT.items()],
    }


def node_info(cls: type[Node]) -> dict:
    return {
        "class_name": cls.__name__,
        "display_name": cls.title(),
        "category": cls.CATEGORY,
        "research": cls.RESEARCH,
        **_element_info(cls),
        "inputs": [port_info(p) for p in {**cls.INPUTS, **part_sockets(cls)}.values()],
        "outputs": [port_info(p) for p in cls.OUTPUTS.values()],
        "possible_inputs": [port_info(p) for p in cls.POSSIBLE_INPUTS.values()],
        "possible_outputs": [port_info(p) for p in cls.POSSIBLE_OUTPUTS.values()],
        "default_addons": list(cls.DEFAULT_ADDONS),
        "live_frames": list(cls.LIVE_FRAMES),
        "addon_slots": [_json_value(s) for s in slots_of(cls)],
        "modules": [m.as_dict() for m in cls.MODULES],
        "actions": [a.as_dict() for a in cls.ACTIONS],
        "reads_settings": list(cls.READS_SETTINGS),
        "settings": [s.as_dict() for s in cls.SETTINGS],
        "dynamic": _json_value(cls.DYNAMIC),
        "has_diagnostics": has_diagnostics(cls),
        "accepts_unfinished": cls.ACCEPTS_UNFINISHED,
    }


def handle_types(classes: Iterable[type[Node]]) -> dict[str, list[str]]:
    seen: dict[str, list[str]] = {}
    def add(t: Any) -> None:
        if isinstance(t, type):
            seen.setdefault(t.__name__, type_mro_names(t))
    for cls in classes:
        for port in (*cls.INPUTS.values(), *cls.OUTPUTS.values()):
            add(port.type)
        for ev in (*cls.EVENTS_IN.values(), *cls.EVENTS_OUT.values()):
            add(ev.payload)
    return seen


def addon_info(kind: str, cls: type[Addon]) -> dict:
    return {
        "kind": kind, "name": cls.title(), "slot": cls.SLOT,
        "fits": list(cls.FITS), "requires": list(cls.REQUIRES), "conflicts": list(cls.CONFLICTS),
        **_element_info(cls),
    }


def build_catalog(registry: NodeRegistry, settings: SettingsRegistry | None = None,
                  families: list[dict] | None = None) -> dict:
    classes, errors = registry.load()
    settings = settings or registry.settings_registry()
    ordered = sorted(classes.values(), key=lambda c: (c.CATEGORY, c.__name__))
    return {
        "catalog_format": CATALOG_FORMAT,
        "nodes": [node_info(c) for c in ordered],
        "addon_kinds": [addon_info(k, c) for k, c in sorted(registry.addons().items())],
        "settings": [s.as_dict() for s in settings.specs()],
        "handle_types": handle_types(ordered),
        "families": families or [],
        "load_errors": list(errors) + [{"module": "settings", "error": e} for e in settings.errors],
    }
