"""Hex VAE Freeze: how firmly each growth's weights are held in a run."""

from __future__ import annotations

from typing import Any

from graph import DisplayModule, Group, Inputs, Port
from graph.node import Node
from research.hex.origin import WeightOrigin
from research.hex.scales import UpdateScales


class HexVAEFreezeNode(Node):
    """Turns the origin of a grown VAE into the update rules of a run. ``freeze`` lists, oldest growth first, how firmly each is held: 1 = frozen, 0.7 = it takes 30 % of
    each update, 0 = trained fully. One number holds every growth but the newest; a growth the list does not reach is trained fully. The usual order: a first run with the old
    weights frozen (`1`), then another from the saved result with `0.7`, then lower."""

    DISPLAY_NAME = "Hex VAE Freeze"
    CATEGORY = "Research"
    RESEARCH = True
    GROUPS = (Group("hold", "Hold"),)
    INPUTS = {
        "origin": Port("origin", WeightOrigin, doc="From Hex VAE Expander, or Load of a saved origin."),
        "freeze": Port("freeze", str, required=False, default="1.0", group="hold", doc="Numbers between 0 and 1, oldest growth first (`1` or `1.0 0.5`)."),
    }
    OUTPUTS = {"scales": Port("scales", UpdateScales, doc="The rules; wire them to Hex VAE Trainer.")}
    MODULES = (DisplayModule("status", "line", "Rules", value_key="status", size=(12, 1), group="overview", doc="How many weights are frozen, slowed and free."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        origin = inp.origin
        try:
            values = [float(part) for part in inp.freeze.replace(",", " ").split()]
        except ValueError as error:
            raise self.error(f"freeze: numbers between 0 and 1, oldest growth first (got {inp.freeze!r})") from error
        if not values or any(not 0.0 <= v <= 1.0 for v in values):
            raise self.error("freeze: one or more numbers between 0 and 1")
        if len(values) == 1 and origin.count > 1:
            values = values * (origin.count - 1)
        scales = origin.scales(values)
        total = sum(g.numel() for g in origin.generations.values())
        frozen = sum(int((m == 0).sum()) for m in scales.masks.values())
        slowed = sum(int(((m > 0) & (m < 1)).sum()) for m in scales.masks.values())
        self.context.report(f"node:{self.uid}", {"step": 1, "status": f"{origin.count} generations; of {total / 1e6:.2f}M weights {frozen / total:.0%} frozen, {slowed / total:.0%} slowed, the rest trained fully"})
        return {"scales": scales}
