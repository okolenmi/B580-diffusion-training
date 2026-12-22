"""The SDXL UNet: its configuration, loading from a checkpoint slice, and a callable that casts inputs."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from storage.tensors import TensorFile

from ..api.parts import ModelPart
from ..general.denoiser import Denoiser
from ..general.ldm_unet.fused import FusedGeglu
from ..general.ldm_unet.unet import UNetModel
from ..general.loading import load_weights

SDXL_UNET_CONFIG = {
    "in_channels": 4, "out_channels": 4, "model_channels": 320,
    "num_res_blocks": [2, 2, 2], "channel_mult": [1, 2, 4], "num_head_channels": 64,
    "transformer_depth": [0, 0, 2, 2, 10, 10], "transformer_depth_middle": 10,
    "transformer_depth_output": [0, 0, 0, 2, 2, 2, 10, 10, 10], "context_dim": 2048,
    "use_linear_in_transformer": True, "num_classes": "sequential", "adm_in_channels": 2816,
}


class SDXLDenoiser(Denoiser):
    """Wraps the UNet so callers pass latents, a float timestep, ``ctx`` and ``y`` in any dtype."""

    def __call__(self, x_t: Tensor, timestep: Tensor, context: Tensor, y: Tensor) -> Tensor:
        x = x_t.to(self.dtype)
        return self.model(x, timestep.to(torch.float32), context.to(self.dtype), y.to(self.dtype))

    def predict(self, x_t: Tensor, timestep: Tensor, conditioning) -> Tensor:
        return self(x_t, timestep, conditioning.ctx, conditioning.y)

    def mid_features(self, x_t: Tensor, timestep: Tensor, conditioning) -> Tensor:
        """The features after the UNet's middle block (the output blocks are not run)."""
        x = x_t.to(self.dtype)
        return self.model.encode(x, timestep.to(torch.float32), conditioning.ctx.to(self.dtype), conditioning.y.to(self.dtype))

    def enable_fused_geglu(self, device) -> str:
        return FusedGeglu.enable(device)

    def runtime_facts(self) -> dict:
        return {"fused_geglu": FusedGeglu.active()}


def build_unet(config: dict | None = None) -> UNetModel:
    with torch.device("meta"):
        return UNetModel(**(config or SDXL_UNET_CONFIG))


def load_denoiser(part: ModelPart, *, device="cpu", dtype: torch.dtype = torch.bfloat16,
                  config: dict | None = None) -> SDXLDenoiser:
    """Build the UNet from the ``denoiser`` part of a Load Model node. Missing or unexpected keys are an error."""
    state = TensorFile.read(part.source.path, part.source.prefix, dtype=dtype)
    model: nn.Module = build_unet(config)
    load_weights(model, state, "UNet")
    return SDXLDenoiser(model, device, dtype)
