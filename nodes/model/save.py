"""Save: any result that is a ``Savable`` (engine/savable.py) to one safe file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from engine.savable import Savable, write
from graph import DisplayModule, Inputs, Node, Port


class SaveNode(Node):
    """Writes what a node produced (trained weights, say) as a safetensors file: no pickle, a clean file name, written whole or not at all.
    An existing file is kept unless ``overwrite`` is on. A SHA-256 beside the file is optional: Load checks it when it is there."""

    DISPLAY_NAME = "Save"
    CATEGORY = "Output"
    INPUTS = {
        "item": Port("item", Savable, doc="Any node's output that can be saved (Hex Trainer's model, for one)."),
        "directory": Port("directory", str, required=False, default="output/saved"),
        "name": Port("name", str, required=False, default="model", doc="File name stem; the item adds what identifies it (the step)."),
        "overwrite": Port("overwrite", bool, required=False, default=False),
        "sha256": Port("sha256", bool, required=False, default=False,
                       doc="Write a .sha256 file beside it. Load then refuses a file changed after it was written; reading the whole file to hash it takes time on a large one."),
    }
    OUTPUTS = {"path": Port("path", str, doc="The file written.")}
    MODULES = (DisplayModule("status", "line", "File", value_key="status", group="files", doc="The file written."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        path = write(inp.item, Path(inp.directory), inp.name, overwrite=inp.overwrite, hashed=inp.sha256)
        self.context.report(f"node:{self.uid}", {"step": 1, "status": str(path)})
        return {"path": str(path)}
