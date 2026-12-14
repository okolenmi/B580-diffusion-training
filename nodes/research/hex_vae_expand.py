"""Hex VAE Expander: a saved VAE grown wider or deeper, with the rules that keep its old weights while the new ones learn."""

from __future__ import annotations

from typing import Any

from graph import DisplayModule, Group, Inputs, Port
from graph.node import Node
from nodes.research.hex_trainer import numbers
from research.hex.expand import VAEExpander
from research.hex.scales import UpdateScales
from research.hex.spec import VAESpec
from research.hex.vae import HexVAEModel


class HexVAEExpanderNode(Node):
    """Turns a trained VAE into a bigger one that starts from what it learned: old weights are copied into the new tensors, the new ones start neutral (added blocks as the
    identity, new channels read by nothing the old ones feed on), and ``scales`` tells Hex VAE Trainer how firmly the old weights are held. Added blocks leave the picture as
    it was; wider levels change it a little (a normalization group then covers other channels), so look at the first reconstructions."""

    DISPLAY_NAME = "Hex VAE Expander"
    CATEGORY = "Research"
    RESEARCH = True
    GROUPS = (Group("grow", "Growth"),)
    INPUTS = {
        "model": Port("model", HexVAEModel, doc="The trained VAE to grow (Load, or a trainer's output)."),
        "widths": Port("widths", str, required=False, default="", group="grow", doc="New channels per level, one number per level of the saved network and none smaller than its own; empty keeps them."),
        "blocks": Port("blocks", int, required=False, default=0, minimum=0, maximum=8, group="grow", doc="New number of blocks per level, not fewer than the saved network has; 0 keeps it."),
        "freeze": Port("freeze", float, required=False, default=1.0, minimum=0.0, maximum=1.0, group="grow",
                       doc="How firmly the old weights are held while training goes on: 1 = frozen, 0.5 = they take half of each update, 0 = trained like the new ones."),
        "seed": Port("seed", int, required=False, default=0, minimum=0, group="grow", doc="Seed of the new weights."),
    }
    MODULES = (DisplayModule("status", "line", "Result", value_key="status", size=(12, 1), group="overview", doc="Widths, blocks and weight counts before and after."),)
    OUTPUTS = {"model": Port("model", HexVAEModel, doc="The grown network with the old weights in place; wire it to Hex VAE Trainer."),
               "scales": Port("scales", UpdateScales, doc="The freeze rules; wire them to the same trainer.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        model = inp.model
        if not isinstance(model, HexVAEModel) or "vae" not in model.extra or "grid" not in model.extra:
            raise self.error("model needs a hex_vae file that says how its network is built (a Hex VAE Builder or Trainer output, or Load of one)")
        widths = numbers(inp.widths) if inp.widths.strip() else None
        try:
            grown, scales = VAEExpander(widths, inp.blocks or None, inp.freeze, inp.seed).expand(model)
        except ValueError as error:
            raise self.error(str(error)) from error
        old, new = VAESpec.from_dict(model.extra["vae"]), VAESpec.from_dict(grown.extra["vae"])
        count = lambda m: sum(v.numel() for v in m.state.values())  # noqa: E731
        self.context.report(f"node:{self.uid}", {"step": 1, "status": f"widths {old.widths} -> {new.widths}, blocks {old.blocks} -> {new.blocks}: "
                                                                     f"{count(model) / 1e6:.1f}M -> {count(grown) / 1e6:.1f}M weights, old ones at {1 - inp.freeze:.0%} of an update"})
        return {"model": grown, "scales": scales}
