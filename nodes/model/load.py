"""Load: a file the Save node wrote, typed by what the file holds.

The node's one output, ``item``, appears once the file's kind is recognized from the path (or set in the ``kind``
field): a ``hex_vae`` for a Hex VAE Trainer's ``resume``, a ``hex_model`` for Hex Sampler's ``model``, any of them
for Save, so the editor lights only the sockets that kind fits. A path whose type cannot be recognized is an error
on the node, not a silent ``Any``.
"""

from __future__ import annotations

from typing import Any

from engine.savable import SaveError, Savable, peek_kind, read
from graph import DisplayModule, DynamicShape, Environment, Inputs, Node, Port, Resolution

_KIND_DOC = ("Which kind of saved thing to read; empty takes the file's own kind. The choices are the kinds known "
             "here (Savable.KINDS); a file of another kind is refused. The output appears once the kind is set or "
             "the file's kind is recognized.")


class LoadNode(Node):
    """Reads a safetensors file written by Save: checks its hash when the ``.sha256`` is beside it, that it holds a
    known kind (``Savable.KINDS``) and, when ``kind`` is set, that kind. The output is typed by that kind, so it wires
    only where such a thing belongs."""

    DISPLAY_NAME = "Load"
    CATEGORY = "Input"
    DYNAMIC = DynamicShape(depends_on=("path", "kind"), check=True)
    INPUTS = {
        "path": Port("path", str, doc="A .safetensors file written by Save."),
        "kind": Port("kind", str, required=False, default="", doc=_KIND_DOC),
    }
    OUTPUTS: dict[str, Port] = {}
    POSSIBLE_OUTPUTS = {"item": Port("item", Savable,
                                     doc="One saved thing; which kind it is follows the path/kind above once they are set.")}
    MODULES = (DisplayModule("status", "line", "File", value_key="status", size=(12, 1), group="files", doc="What was read."),)

    @classmethod
    def resolve(cls, params: dict, _env: Environment | None = None, _wired: dict | None = None) -> Resolution:
        kind = params.get("kind") or ""
        path = params.get("path") or ""
        inputs = dict(cls.INPUTS)
        inputs["kind"] = Port("kind", str, required=False, default="", choices=("", *sorted(Savable.KINDS)), doc=_KIND_DOC)
        known = Savable.KINDS.get(kind) if kind else None
        if kind and known is None:
            known_kinds = ", ".join(sorted(Savable.KINDS)) or "none loaded yet"
            return Resolution("error", inputs, {}, message=f"unknown kind {kind!r}; known kinds: {known_kinds}", focus="kind")
        held = peek_kind(path) if path else None
        if path and held is None:
            return Resolution("error", inputs, {}, focus="path",
                              message=f"file type can't be recognized: {path} (missing, or not a file written by Save)")
        if kind and held is not None and Savable.KINDS.get(held) is not known:
            return Resolution("error", inputs, {}, focus="kind",
                              message=f"the file holds {held!r}, not the kind chosen ({kind!r})")
        found = known or (Savable.KINDS.get(held) if held else None)
        if found is None and path:
            return Resolution("error", inputs, {}, focus="path",
                              message=f"file type can't be recognized: {path} holds kind {held!r}, which is not known here")
        if found is None:
            return Resolution("ready", inputs, {}, info="choose a file written by Save: its kind, and the output, appear once recognized")
        item = Port("item", found, label=found.__name__, doc="The saved thing, of the kind the file holds.")
        return Resolution("ready", inputs, {"item": item}, info=f"{found.__name__} ({found.KIND})")

    def make(self, inp: Inputs) -> dict[str, Any]:
        expect = None
        if inp.kind:
            expect = Savable.KINDS.get(inp.kind)
            if expect is None:
                raise self.error(f"unknown kind {inp.kind!r}; known: {sorted(Savable.KINDS)}")
        try:
            item = read(inp.path, expect)
        except SaveError as error:
            raise self.error(str(error)) from error
        self.context.report(f"node:{self.uid}", {"step": 1, "status": f"{item.KIND} from {inp.path}"})
        return {"item": item}
