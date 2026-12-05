"""Adapter EMA: which weight averages the trainer keeps while it trains, as a spec."""

from __future__ import annotations

from typing import Any

from engine.step.ema import EmaSpec
from graph import Inputs, Node, Port


class AdapterEmaNode(Node):
    DISPLAY_NAME = "Adapter EMA"
    CATEGORY = "Training"
    INPUTS = {
        "sigma_rel": Port("sigma_rel", str, required=False, default="0.05,0.1",
                          doc="Window widths, comma-separated, as a fraction of the run so far (0.05: about the last 5-10% of the steps). "
                              "One average is kept per width and Save Adapter writes a file for each; costs one extra copy of the adapter on the card per width."),
    }
    OUTPUTS = {"ema": Port("ema", EmaSpec, doc="Wire to the Trainer's `ema`.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"ema": EmaSpec(tuple(float(v) for v in inp.sigma_rel.split(",") if v.strip()))}
