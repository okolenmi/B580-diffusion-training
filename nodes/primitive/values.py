"""Constant nodes: a literal as a real port, so one number, text or switch is set once and wired into several inputs."""

from __future__ import annotations

from typing import Any

from graph import Inputs, Node, Port


class _Constant(Node, base=True):
    CATEGORY = "Primitive"

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"value": inp.value}


class IntNode(_Constant):
    DISPLAY_NAME = "Integer"
    INPUTS = {"value": Port("value", int, required=False, default=0)}
    OUTPUTS = {"value": Port("value", int)}


class FloatNode(_Constant):
    DISPLAY_NAME = "Number"
    INPUTS = {"value": Port("value", float, required=False, default=0.0)}
    OUTPUTS = {"value": Port("value", float)}


class TextNode(_Constant):
    DISPLAY_NAME = "Text"
    INPUTS = {"value": Port("value", str, required=False, default="")}
    OUTPUTS = {"value": Port("value", str)}


class SwitchNode(_Constant):
    DISPLAY_NAME = "Switch"
    INPUTS = {"value": Port("value", bool, required=False, default=False)}
    OUTPUTS = {"value": Port("value", bool)}
