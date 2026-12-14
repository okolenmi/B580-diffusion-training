"""Growing a trained VAE into a wider or deeper one that keeps what it learned, as new weights plus the rules for training old and new apart."""

from __future__ import annotations

import torch
from torch import Tensor

from .scales import UpdateScales
from .spec import GridSpec, VAESpec
from .vae import HexVAEModel

ADDED = "conv2"  # the last convolution of a residual block: zero in an added block, so the block starts as the identity


def old_name(name: str, old: VAESpec, new: VAESpec) -> str | None:
    """The weight of the old network that ``name`` of the new one continues, or None for a weight that exists only in the new one (a block that was added)."""
    kind, _, rest = name.partition(".")
    if kind not in ("enc", "dec"):
        return name
    index, _, tail = rest.partition(".")
    per_new, per_old = (new.blocks, old.blocks) if kind == "enc" else (new.blocks + 1, old.blocks + 1)
    level, k = divmod(int(index), per_new)
    return None if k >= per_old else f"{kind}.{level * per_old + k}.{tail}"


class VAEExpander:
    """Builds the bigger network's weights from a trained one. Every old weight goes to the matching corner of the new tensor; the weights through which old channels would
    read new ones start at zero, and an added block starts as the identity. Added blocks therefore leave the picture unchanged; wider levels change it a little, because a
    normalization group then covers other channels (how much is for the first look at the reconstructions to say).

    ``freeze`` is how firmly the old weights are held while training goes on: 1 = frozen, 0.5 = they take half of each update, 0 = no difference from the new weights."""

    def __init__(self, widths: tuple[int, ...] | None = None, blocks: int | None = None, freeze: float = 1.0, seed: int = 0):
        if not 0.0 <= freeze <= 1.0:
            raise ValueError("freeze lies between 0 and 1")
        self.widths, self.blocks, self.freeze, self.seed = widths, blocks, freeze, seed

    def spec(self, old: VAESpec) -> VAESpec:
        widths = tuple(self.widths) if self.widths else tuple(old.widths)
        blocks = self.blocks or old.blocks
        if len(widths) != len(old.widths):
            raise ValueError(f"{len(widths)} widths for a network with {len(old.widths)} levels: the number of levels cannot change")
        if any(n < o for n, o in zip(widths, old.widths, strict=True)) or blocks < old.blocks:
            raise ValueError(f"an expansion cannot shrink: widths {tuple(old.widths)} and {old.blocks} blocks to {widths} and {blocks}")
        if any(w % old.groups for w in widths):
            raise ValueError(f"every width must divide into the network's {old.groups} normalization groups")
        if widths == tuple(old.widths) and blocks == old.blocks:
            raise ValueError("nothing to expand: the widths and blocks are those of the saved network")
        return VAESpec(widths, blocks, old.latent, old.channels, old.groups)

    def expand(self, model: HexVAEModel) -> tuple[HexVAEModel, UpdateScales]:
        old = VAESpec.from_dict(model.extra["vae"])
        new = self.spec(old)
        torch.manual_seed(self.seed)
        net = new.build(GridSpec.from_dict(model.extra["grid"]).build())
        trained = {name for name, _ in net.named_parameters()}
        state = {k: v.clone() for k, v in net.state_dict().items()}
        masks: dict[str, Tensor] = {}
        for name, tensor in state.items():
            source = old_name(name, old, new)
            if source is None:
                if name.split(".")[2:3] == [ADDED]:
                    tensor.zero_()
                continue
            kept = model.state[source]
            corner = tuple(slice(0, n) for n in kept.shape)
            tensor[corner] = kept
            if tensor.dim() >= 2:
                tensor[: kept.shape[0], kept.shape[1] :] = 0
            if name in trained and self.freeze > 0:
                mask = torch.ones_like(tensor)
                mask[corner] = 1.0 - self.freeze
                masks[name] = mask
        extra = {**model.extra, "vae": new.to_dict()}
        return HexVAEModel(state, model.step, model.config, extra), UpdateScales(masks)
