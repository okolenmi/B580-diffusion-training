"""The Anima transformer: loading from a file slice and a callable that runs the text adapter and casts inputs."""

from __future__ import annotations

import torch
from torch import Tensor

from storage.tensors import TensorFile

from ..api.parts import ModelPart
from ..general.denoiser import Denoiser
from ..general.loading import load_weights
from .dit import AnimaDiT, DiTConfig

_FILE_ONLY = ("pos_embedder.",)  # buffers some files carry; the rotary angles are computed


class AnimaDenoiser(Denoiser):
    """Wraps the DiT so callers pass latents, flow positions and an ``AnimaConditioning`` in any dtype.

    The text adapter lives in the DiT file and runs here on every call: the conditioning holds its inputs (Qwen3 states and
    T5 ids), which keeps the cache independent of the DiT file.
    """

    def predict(self, x_t: Tensor, timestep: Tensor, conditioning) -> Tensor:
        """Noisy latents (B, 16, H, W) and flow positions (B,) in, velocity out."""
        dtype = self.dtype
        context = self.model.encode_text(conditioning.hidden.to(dtype), conditioning.ids, conditioning.hidden_mask,
                                         conditioning.ids_mask)
        return self.model(x_t.to(dtype), timestep.to(torch.float32), context)


def load_denoiser(part: ModelPart, *, device="cpu", dtype: torch.dtype = torch.bfloat16,
                  config: DiTConfig | None = None) -> AnimaDenoiser:
    """Build the DiT (and its text adapter) from the ``denoiser`` part of a Load Model node. Missing or unexpected keys are an error."""
    state = {k: v for k, v in TensorFile.read(part.source.path, part.source.prefix, dtype=dtype).items() if not k.startswith(_FILE_ONLY)}
    if config is None:
        info = part.info.config
        config = DiTConfig.from_shapes(info["blocks"], info["width"], state["x_embedder.proj.1.weight"].shape[1],
                                       info.get("adapter_blocks") or 6)
    with torch.device("meta"):
        model = AnimaDiT(config)
    load_weights(model, state, "DiT")
    return AnimaDenoiser(model, device, dtype)
