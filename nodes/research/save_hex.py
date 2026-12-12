"""Save Hex Model: writes the weights of a Hex Trainer to a file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graph import DisplayModule, Inputs, Port
from nodes.base import EngineNode
from research.hex.trainer import HexModel


class SaveHexModelNode(EngineNode):
    """Writes the averaged weights, the step and the settings that rebuild the network to ``<name>_step<N>.pt``."""

    DISPLAY_NAME = "Save Hex Model"
    CATEGORY = "Research"
    RESEARCH = True
    INPUTS = {
        "model": Port("model", HexModel, doc="From Hex Trainer."),
        "directory": Port("directory", str, required=False, default="output/hex"),
        "name": Port("name", str, required=False, default="hex", doc="File name stem; the step is appended."),
    }
    OUTPUTS = {"path": Port("path", str, doc="The file written.")}
    MODULES = (DisplayModule("status", "line", "File", value_key="status", size=(12, 1), group="files", doc="The file written."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        path = inp.model.save(Path(inp.directory) / f"{inp.name}_step{inp.model.step}.pt")
        self.context.report(f"node:{self.uid}", {"step": 1, "status": str(path)})
        return {"path": str(path)}
