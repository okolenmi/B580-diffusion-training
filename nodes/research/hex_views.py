"""Hex Views: the states of the teacher's paths read through a Hex VAE as six latents each (the second half of distillation data)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from hardware.accelerator import Accelerator, resolve_dtype
from engine.generate.decoding import LatentDecoder
from engine.generate.recipe import Image, ImageStore, Recipe
from families.api.parts import VAEPart
from graph import DisplayModule, Inputs, Port
from nodes.base import EngineNode
from nodes.generate.shelf_access import shelf_of
from research.distill.shards import FolderMismatch, ShardStore
from research.distill.teacher import KIND as TRAJECTORIES
from research.distill.views import KIND, SCALINGS, HexViewPass, fingerprint, weights_digest
from research.hex.sixview import SixViews
from research.hex.vae import HexVAEModel


class HexViewsNode(EngineNode):
    """Decodes every state of every trajectory with the teacher's VAE, reads the picture through the Hex VAE's six 60-degree turns (the pictures are mirrored outward so every
    turn has true content, converted to the lattice and encoded as one batch) and writes ``(trajectories, steps + 1, 6, C, 2, r, j)`` bfloat16 latents in shards that mirror
    the trajectory shards. The six latents of a state are left as they are (not turned back or averaged), so a student may take them in whichever way it is trained.
    Only the shards that have no hex shard yet are converted, so a stop loses one shard; a Hex VAE that has trained on is another folder. The pictures show the first path
    of the first shard: its decoded states above, the six-view reconstruction of their latents below, which is how much of a state the Hex VAE keeps."""

    DISPLAY_NAME = "Hex Views"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default", "precision.vae", "precision.autocast")
    INPUTS = {
        "trajectories": Port("trajectories", str, doc="The folder written by Teacher Trajectories."),
        "hex_vae": Port("hex_vae", HexVAEModel, doc="A trained Hex VAE (Load, or the Hex VAE Trainer's output)."),
        "vae": Port("vae", VAEPart, doc="The teacher's VAE, from Load Model: it turns a state into a picture."),
        "scaling": Port("scaling", str, required=False, default="network", choices=SCALINGS,
                        doc="network: decode the state divided by sqrt(sigma^2 + 1), what the teacher's network is given (unit-sized at every noise level). "
                            "state: decode the state itself, which at a noisy step is far larger than anything the picture decoder was made for."),
        "group": Port("group", int, required=False, default=7, minimum=1, maximum=64, doc="States decoded and encoded together: lower it when the card runs out."),
        "directory": Port("directory", str, required=False, default="output/distill/hex_views"),
    }
    OUTPUTS = {"folder": Port("folder", str, doc="The folder of hex shards.")}
    MODULES = (DisplayModule("status", "line", "Run", value_key="status", group="overview", doc="Trajectory shards converted, of those written."),
               DisplayModule("images", "image", "First path", value_key="images", group="pictures", doc="Decoded states, and below them the six-view reconstruction."))

    def make(self, inp: Inputs) -> dict[str, Any]:
        model = inp.hex_vae
        if not isinstance(model, HexVAEModel):
            raise self.error(f"hex_vae needs a Hex VAE, not {type(model).__name__}")
        try:
            source = ShardStore.existing(inp.trajectories, TRAJECTORIES)
        except FolderMismatch as error:
            raise self.error(str(error)) from error
        settings = source.fingerprint["settings"]
        device = torch.device(self.device)
        autocast = self.context.settings.get("precision.autocast")
        dtype = None if autocast == "off" or device.type == "cpu" else resolve_dtype(autocast, torch.bfloat16)
        try:
            views = SixViews(model, settings["height"], settings["width"], device, dtype)
        except ValueError as error:
            raise self.error(str(error)) from error
        part: VAEPart = inp.vae
        family = self.family(part.family_id)
        with self.context.task("Loading the VAE"):
            codec = family.load_vae(part, device=device, dtype=self.machine.dtype(part.dtype, "precision.vae", torch.float32))
        decoder = LatentDecoder(codec.decode, shelf_of(self.context, self.device).yield_room)
        try:
            store = ShardStore(inp.directory, KIND, fingerprint(source, views, inp.scaling, weights_digest(model.state))).open({"latent_scale": views.latent_scale,
                                                                                                                                  "views": list(views.latent_shape)})
        except FolderMismatch as error:
            raise self.error(str(error)) from error
        shown: list[dict] = []
        directory = Path(inp.directory)

        def show(pictures: torch.Tensor, rebuilt: torch.Tensor) -> None:
            shown[:] = self._pictures(pictures, rebuilt, directory)

        try:
            with self.context.task("Hex views", total=max(len(source.done()), 1)) as task:
                def progress(done: int, total: int) -> None:
                    task.update(done)
                    frame: dict[str, Any] = {"step": done, "total": total, "status": f"{done}/{total} shards converted in {inp.directory}"}
                    if shown:
                        frame["images"] = list(shown)
                    self.context.report(f"node:{self.uid}", frame)

                HexViewPass(source, store, views, decoder, inp.scaling, inp.group, progress, show).run()
        finally:
            del codec, decoder
            gc.collect()
            Accelerator(self.device).empty_cache()
        return {"folder": str(inp.directory)}

    def _pictures(self, pictures: torch.Tensor, rebuilt: torch.Tensor, directory: Path) -> list[dict]:
        """One strip of up to six states along the path: the decoded states above, their six-view reconstruction below."""
        picks = torch.linspace(0, len(pictures) - 1, min(6, len(pictures))).round().long()
        strip = torch.cat([torch.cat(list(pictures[picks]), dim=2), torch.cat(list(rebuilt[picks]), dim=2)], dim=1)
        image = Image(Recipe(prompt="decoded states | six-view reconstruction", width=strip.shape[-1], height=strip.shape[-2]), strip, {"picks": picks.tolist()})
        ImageStore(directory / "previews").save(image, stem="first_path")
        if not self.context.env.has("artifacts"):
            return []
        path = self.context.env.service("artifacts").put(self.uid, [image])[0]
        return [{"path": path, "seed": 0, "width": strip.shape[-1], "height": strip.shape[-2], "prompt": image.recipe.prompt}]
