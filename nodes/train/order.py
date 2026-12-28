"""Batch Order: the part of a trainer that says when each batch comes."""

from __future__ import annotations

from typing import Any

from data.order import BatchOrder
from graph import Inputs, Node, Port


class BatchOrderNode(Node):
    """Wired into the trainer's order socket. It changes when batches are served, never what is in them."""

    DISPLAY_NAME = "Batch Order"
    CATEGORY = "Training"
    INPUTS = {
        "sequence": Port("sequence", str, required=False, default="planned", choices=BatchOrder.SEQUENCES,
                         doc="planned: as the Batcher laid the epoch out. largest-first: the heaviest batches first, so a run that "
                             "will not fit in memory fails on its first steps."),
        "start_epoch": Port("start_epoch", int, required=False, default=0, minimum=0,
                            doc="Epoch to start from; captions and data order follow from it."),
        "skip": Port("skip", int, required=False, default=0, minimum=0,
                     doc="Batches already handed out, when a run is resumed (wire it from Resume Point): the data continues from there, "
                         "in the middle of an epoch if need be. Not together with start_epoch."),
    }
    OUTPUTS = {"order": Port("order", BatchOrder)}

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"order": BatchOrder(inp.sequence, inp.start_epoch, inp.skip)}
