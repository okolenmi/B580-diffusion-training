"""Hex Sampler: pictures from a trained Hex Trainer model, without training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from engine.conditioner import Conditioner
from engine.devices import resolve_dtype
from families.api.parts import VAEPart
from graph import DisplayModule, Inputs, Port
from nodes.base import EngineNode
from nodes.research.hex_trainer import POOLED
from nodes.research.show import show_latents
from research.hex.flow import RectifiedFlow
from research.hex.trainer import HexModel, draw


class HexSamplerNode(EngineNode):
    """Draws pictures from a saved or just trained Hex Trainer model: noise on its grid, text from the Conditioner, the result decoded by the VAE the latents belong to."""

    DISPLAY_NAME = "Hex Sampler"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default", "precision.vae", "precision.autocast")
    INPUTS = {
        "model": Port("model", HexModel, doc="From Hex Trainer, or Load."),
        "conditioner": Port("conditioner", Conditioner),
        "vae": Port("vae", VAEPart, doc="The VAE the model's latents belong to."),
        "prompt": Port("prompt", str, required=False, default="", ui={"widget": "textarea", "rows": 3}),
        "count": Port("count", int, required=False, default=4, minimum=1, maximum=16),
        "steps": Port("steps", int, required=False, default=28, minimum=2),
        "guidance": Port("guidance", float, required=False, default=4.0, minimum=1.0),
        "seed": Port("seed", int, required=False, default=0, minimum=0),
        "directory": Port("directory", str, required=False, default="output/hex_samples"),
    }
    OUTPUTS = {"folder": Port("folder", str, doc="Where the pictures were written.")}
    MODULES = (DisplayModule("images", "image", "Pictures", value_key="images", size=(6, 6), group="pictures", doc="The pictures drawn."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        model = inp.model
        if not isinstance(model, HexModel):
            raise self.error(f"this needs a Hex Trainer model, not {type(model).__name__}")
        device = torch.device(self.device)
        grid, net = model.network()
        net.to(device).eval()
        autocast = self.context.settings.get("precision.autocast")
        dtype = None if autocast == "off" or device.type == "cpu" else resolve_dtype(autocast, torch.bfloat16)

        def text(prompts):
            c = inp.conditioner.encode(list(prompts))
            return c.ctx.to(device), c.y[:, :POOLED].to(device)

        prompts = [inp.prompt] * inp.count
        inp.conditioner.warm([inp.prompt, ""])
        flow = RectifiedFlow(model.config.get("shift", 1.0))
        context = torch.autocast(device.type, dtype) if dtype else torch.autocast("cpu", enabled=False)
        with self.context.task("Drawing", total=1):
            latents = draw(net, grid, flow, text, prompts, inp.seed, inp.steps, inp.guidance, device, context)
        shown = show_latents(self, inp.vae, latents, prompts, Path(inp.directory), f"seed{inp.seed}", inp.seed, {"step": model.step})
        self.context.report(f"node:{self.uid}", {"step": 1, "images": shown})
        return {"folder": str(Path(inp.directory))}
