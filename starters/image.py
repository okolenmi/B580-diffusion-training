"""Text-to-image graphs for SDXL and Anima."""

from __future__ import annotations

from dataclasses import dataclass

from graph import GraphDoc

from .builder import Builder, Starter
from .models import LoadedModel, anima_model, sdxl_model


@dataclass(frozen=True)
class SdxlImageOptions:
    """The choices of the SDXL image starter."""

    prompt: str = ""
    negative: str = ""
    adapters: tuple = ()  # (file, strength) pairs or {file, strength, on} rows, under the loras folder
    seed: int = 0
    steps: int = 25
    cfg: float = 6.0
    sampler: str = "dpmpp_2m"
    scheduler: str = "normal"
    width: int = 1024
    height: int = 1024
    batch: int = 1


def _adapter_row(item) -> dict:
    if isinstance(item, dict):
        return item
    file, strength = (item, 1.0) if isinstance(item, str) else item
    return {"file": file, "strength": strength, "on": True}


def _image_graph(b: Builder, loaded: LoadedModel, o: SdxlImageOptions, output: str, settings: dict | None,
                 overrides: dict[str, dict] | None) -> GraphDoc:
    """The generation graph both image starters share, after the loaders already in ``b``."""
    b.add("adapters", "AdapterStackNode", adapters=[_adapter_row(a) for a in o.adapters])
    b.add("prompt", "EncodePromptNode", prompt=o.prompt, negative=o.negative)
    b.add("settings", "SamplingSettingsNode", seed=o.seed, steps=o.steps, cfg=o.cfg, sampler=o.sampler, scheduler=o.scheduler, width=o.width, height=o.height)
    b.add("sampler", "SamplerNode", batch=o.batch)
    b.addon("sampler", "preview", "LivePreviewAddon")
    b.add("decode", "DecodeImageNode")
    b.add("preview", "PreviewImageNode")
    b.add("save", "SaveImageNode", directory=output)
    b.wires += [("model", "denoiser", "adapters", "denoiser"), ("adapters", "denoiser", "sampler", "denoiser"), *loaded.encoder_wires("prompt"),
                ("prompt", "encoding", "sampler", "encoding"), ("settings", "sampling", "sampler", "sampling"), (loaded.vae_node, "vae", "decode", "vae"),
                ("sampler", "latents", "decode", "latents"), ("decode", "images", "preview", "images"), ("decode", "images", "save", "images")]
    b.override(overrides)
    return b.doc(settings or {})


def _sdxl_image(o: SdxlImageOptions, *, model: str, output: str, settings: dict | None = None, source: tuple[str, dict] | None = None,
                overrides: dict[str, dict] | None = None) -> GraphDoc:
    """SDXL text to image: model, adapter stack, prompt encoding, sampler, VAE decode, a preview for pages and saved PNGs that carry their recipe."""
    b = Builder()
    return _image_graph(b, sdxl_model(b, model, source), o, output, settings, overrides)


@dataclass(frozen=True)
class AnimaImageOptions(SdxlImageOptions):
    """The Anima image starter: the SDXL choices with Anima's usual sampling (Euler on the shifted flow line) and its two other files."""

    text_encoder: str = ""
    vae: str = ""
    steps: int = 30
    cfg: float = 4.0
    sampler: str = "euler"
    scheduler: str = "simple"


def _anima_image(o: AnimaImageOptions, *, model: str, output: str, settings: dict | None = None, source: tuple[str, dict] | None = None,
                 overrides: dict[str, dict] | None = None) -> GraphDoc:
    """Anima text to image: the SDXL graph behind Anima's loaders. ``model`` is the DiT file; widths and heights must be multiples of 16."""
    b = Builder()
    return _image_graph(b, anima_model(b, model, source, text_encoder=o.text_encoder, vae=o.vae), o, output, settings, overrides)


# Arguments as for the training starters, without a dataset: ``model``, ``output``, the options' fields, ``settings``, ``overrides``, ``source``.
sdxl_image = Starter(SdxlImageOptions, _sdxl_image)
anima_image = Starter(AnimaImageOptions, _anima_image)
