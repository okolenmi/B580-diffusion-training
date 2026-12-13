"""Load: a file the Save node wrote."""

from __future__ import annotations

from typing import Any

from engine.savable import SaveError, Savable, read
from graph import DisplayModule, Inputs, Node, Port


class LoadNode(Node):
    """Reads a safetensors file written by Save: checks its hash when the ``.sha256`` is beside it, and that it holds a known kind of result (and the one named in ``kind``,
    when given). The kind decides what it can be wired to."""

    DISPLAY_NAME = "Load"
    CATEGORY = "Input"
    INPUTS = {
        "path": Port("path", str, doc="A .safetensors file written by Save."),
        "kind": Port("kind", str, required=False, default="", doc="Refuse any other kind, such as hex_model or hex_vae. Empty: whatever the file holds."),
    }
    OUTPUTS = {"item": Port("item", Any)}
    MODULES = (DisplayModule("status", "line", "File", value_key="status", size=(12, 1), group="files", doc="What was read."),)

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
