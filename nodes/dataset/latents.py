"""Latent Cache: encode the images with the graph's VAE, once per VAE."""

from __future__ import annotations

from typing import Any

import torch

from data.ids import vae_identity
from data.images import CROP_MODES, SizePolicy
from data.latent_cache import LatentCache
from engine.devices import Accelerator
from engine.xpu_env import size_cache_for_shapes
from families.api.header import read_header
from families.api.parts import VAEPart
from graph import Group, Inputs, Port
from nodes.base import EngineNode
from .handles import ImageSet, LatentSet

_SERVICE = "datasets"


class LatentCacheNode(EngineNode):
    DISPLAY_NAME = "Latent Cache"
    CATEGORY = "Dataset"
    GROUPS = (Group("source", "Source"), Group("size", "Size policy"), Group("encode", "Encoding", collapsed=True))
    READS_SETTINGS = ("precision.vae",)
    MEMORY_FIELDS = ("base", "mode", "max_aspect", "step")
    INPUTS = {
        "images": Port("images", ImageSet),
        "vae": Port("vae", VAEPart),
        "dataset": Port("dataset", str, required=False, default="", picker="dataset", group="source",
                        doc="The dataset whose folder holds the caches. Empty: the one the images came from."),
        "base": Port("base", int, required=False, default=1024, minimum=64, step=64, unit="px", group="size",
                     doc="Short side of every image after resizing."),
        "mode": Port("mode", str, required=False, default="fit", choices=CROP_MODES, group="size",
                     doc="fit keeps aspect ratio (long images become several crops); the others make squares."),
        "max_aspect": Port("max_aspect", float, required=False, default=2.0, minimum=1.0, group="size",
                           visible_when=("mode", "fit"), doc="Longest allowed side as a multiple of the base."),
        "step": Port("step", int, required=False, default=8, minimum=8, step=8, unit="px", group="size",
                     doc="Every side is cut down to a multiple of this (8 loses at most 7 px). Prefer fewer distinct shapes through the "
                         "Bucketer, which pads and masks instead of cutting."),
        "batch_size": Port("batch_size", int, required=False, default=1, minimum=1, group="encode",
                           doc="Images encoded at once. One is usually fastest overall: the device is busy either way, and every "
                               "distinct batch size compiles its own kernels."),
        "device": Port("device", str, required=False, default="auto", choices=("auto", "cpu", "xpu"), group="encode"),
    }
    OUTPUTS = {"latents": Port("latents", LatentSet, doc="Latents for the images under this size policy.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        part: VAEPart = inp.vae
        family = self.family(part.family_id)
        spec = family.latent_spec
        policy = SizePolicy(base=inp.base, mode=inp.mode, multiple=inp.step, max_aspect=inp.max_aspect)
        required = int(getattr(spec, "pixel_multiple", spec.spatial_factor))
        if policy.multiple % required:
            raise self.error(f"step {policy.multiple} must be a multiple of {required} for {part.family_id} "
                             f"(the VAE's factor {spec.spatial_factor} times the network's patch grid); set step to {required}")
        images: ImageSet = inp.images
        header = read_header(part.source.path)
        identity = vae_identity(header, part.source.prefix, spec)
        cache = LatentCache(self.context.env.service(_SERVICE).caches(inp.dataset or images.dataset), identity, spec,
                            label=f"{part.family_id} VAE {part.source.path.rsplit('/', 1)[-1]}")
        todo = cache.missing(images, policy)
        skipped = False
        if todo:
            device = _device(inp.device)
            residency = getattr(self.context.runtime, "residency", None)
            if residency is not None:
                residency.ensure_started()
            dtype = self.machine.dtype(part.dtype, "precision.vae", torch.float32)
            with self.context.task("Loading the VAE"):
                codec = family.load_vae(part, device=device, dtype=dtype)
            accelerator = Accelerator(device)
            try:
                with self.context.task("Encoding latents", total=len(todo)) as task:
                    stats = cache.build(images, policy, codec, batch_size=fit_batch(inp.batch_size, policy.base, dtype, accelerator),
                                        recover=accelerator.empty_cache, progress=lambda done, total: task.update(done, total),
                                        should_stop=self.context.should_cancel)
            finally:
                codec.release()
                accelerator.empty_cache()
            if stats.stopped:
                raise RuntimeError("Latent Cache: stopped before every image was encoded; run again to continue")
            if stats.skipped:
                skipped = True
                self.context.report("warning", {"node": self.uid, "skipped": stats.skipped[:20]})
        view = cache.view(images, policy, skip_missing=skipped)
        size_cache_for_shapes(len(set(view.shapes.values())))
        return {"latents": view}


def fit_batch(wanted: int, base: int, dtype: torch.dtype, accelerator: Accelerator) -> int:
    """Images per encode that fit in the memory left: the encoder's activations take about 4 KB per pixel in fp32."""
    free = accelerator.memory()
    if "device_total" not in free:
        return wanted
    per_image = base * base * 4096 * dtype.itemsize / 4
    return max(1, min(wanted, int((free["device_total"] - free["device_used"]) * 2**20 * 0.7 // per_image)))


def _device(choice: str) -> str:
    if choice != "auto":
        return choice
    import torch

    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
