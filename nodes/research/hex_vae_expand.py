"""Hex VAE Expander: a saved VAE grown wider or deeper, with the rules that keep its old weights while the new ones learn."""

from __future__ import annotations

from typing import Any

from graph import DisplayModule, Group, Inputs, Port
from graph.node import Node
from nodes.research.hex_trainer import numbers
from research.hex.expand import VAEExpander
from research.hex.origin import WeightOrigin
from research.hex.spec import VAESpec
from research.hex.vae import HexVAEModel


class HexVAEExpanderNode(Node):
    """Turns a trained VAE into a bigger one that does exactly what the old one did and has room to learn more: old weights are copied into the new tensors, new channels
    start unread by the old ones (zero weights) and in normalization groups of their own, added blocks start as the identity. ``origin`` records which weights are old;
    Hex VAE Freeze turns it into the rules for a run, so how firmly the old weights are held can be changed at any later run (save the origin beside the model)."""

    DISPLAY_NAME = "Hex VAE Expander"
    CATEGORY = "Research"
    RESEARCH = True
    GROUPS = (Group("grow", "Growth"),)
    INPUTS = {
        "model": Port("model", HexVAEModel, doc="The trained VAE to grow (Load, or a trainer's output)."),
        "origin": Port("origin", WeightOrigin, required=False, doc="The origin saved when this model was grown before: the new growth is added to it. Without it every weight counts as original."),
        "widths": Port("widths", str, required=False, default="", group="grow",
                       doc="New channels per level, one number per level of the saved network and none smaller than its own; empty keeps them. Each must be a multiple of the channels per group of its level (8 groups: width / 8)."),
        "blocks": Port("blocks", int, required=False, default=0, minimum=0, maximum=8, group="grow", doc="New number of blocks per level, not fewer than the saved network has; 0 keeps it."),
        "seed": Port("seed", int, required=False, default=0, minimum=0, group="grow", doc="Seed of the new weights."),
    }
    MODULES = (DisplayModule("status", "line", "Result", value_key="status", size=(12, 1), group="overview", doc="Widths, blocks and weight counts before and after."),)
    OUTPUTS = {"model": Port("model", HexVAEModel, doc="The grown network with the old weights in place; wire it to Hex VAE Trainer."),
               "origin": Port("origin", WeightOrigin, doc="Which growth added each weight; wire it to Hex VAE Freeze, and to Save to keep it.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        model = inp.model
        if not isinstance(model, HexVAEModel) or "vae" not in model.extra or "grid" not in model.extra:
            raise self.error("model needs a hex_vae file that says how its network is built (a Hex VAE Builder or Trainer output, or Load of one)")
        widths = numbers(inp.widths) if inp.widths.strip() else None
        try:
            grown, origin = VAEExpander(widths, inp.blocks or None, inp.seed).expand(model, inp.origin)
        except ValueError as error:
            raise self.error(str(error)) from error
        old, new = VAESpec.from_dict(model.extra["vae"]), VAESpec.from_dict(grown.extra["vae"])
        count = lambda m: sum(v.numel() for v in m.state.values())  # noqa: E731
        self.context.report(f"node:{self.uid}", {"step": 1, "status": f"widths {old.widths} -> {new.widths}, blocks {old.blocks} -> {new.blocks}: "
                                                                     f"{count(model) / 1e6:.1f}M -> {count(grown) / 1e6:.1f}M weights, {origin.count} generations"})
        return {"model": grown, "origin": origin}
