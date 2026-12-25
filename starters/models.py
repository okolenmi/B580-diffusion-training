"""The model files a starter graph loads, and which node hands out the text encoders and the VAE. The denoiser is always the node ``model``."""

from __future__ import annotations

from dataclasses import dataclass

from .builder import Builder


@dataclass(frozen=True)
class LoadedModel:
    """The loaders a graph got: where its text encoders come from, as (node, port), and which node holds the VAE."""

    encoders: tuple[tuple[str, str], ...]
    vae_node: str

    def encoder_wires(self, target: str) -> list[tuple[str, str, str, str]]:
        """Every text encoder wired into ``target``."""
        return [(node, port, target, "encoders") for node, port in self.encoders]


def sdxl_model(b: Builder, model: str, source: tuple[str, dict] | None = None) -> LoadedModel:
    """One checkpoint that holds the UNet, both CLIPs and the VAE. ``source`` replaces Load Model (tests hand in a stand-in)."""
    node_class, params = source or ("LoadModelNode", {"file": model})
    b.add("model", node_class, **params)
    return LoadedModel((("model", "clip_l"), ("model", "clip_g")), "model")


def anima_model(b: Builder, model: str, source: tuple[str, dict] | None = None, *, text_encoder: str = "", vae: str = "") -> LoadedModel:
    """Anima's three files, the DiT, Qwen3 and the VAE, as three loaders; or one ``source`` that provides all three."""
    if source:
        b.add("model", source[0], **source[1])
        return LoadedModel((("model", "qwen3"),), "model")
    if not (text_encoder and vae):
        raise ValueError("the Anima starter needs the text encoder (Qwen3) and VAE files beside the DiT")
    b.add("model", "LoadModelNode", scope="diffusion_models", file=model)
    b.add("text", "LoadModelNode", scope="text_encoders", file=text_encoder)
    b.add("vae", "LoadModelNode", scope="vae", file=vae)
    return LoadedModel((("text", "qwen3"),), "vae")
