"""Growing a trained VAE into a wider or deeper one that keeps what it learned, as new weights plus a record of which weights are old."""

from __future__ import annotations

import torch
from torch import Tensor

from .grid import dense_hex_state
from .origin import WeightOrigin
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
    """Builds the bigger network's weights from a trained one without changing what it does. Every old weight goes to the matching corner of the new tensor; the weights through
    which old channels would read new ones start at zero, an added block starts as the identity, and the new channels of a level form normalization groups of their own (the old
    channels keep the groups they had), so the grown network answers exactly like the old one and the new weights learn what the old ones lack. Where in a tensor the old
    channels sit does not matter for a convolution (channels can be permuted without changing the function); the groups are the only place where it does.

    Besides the model it returns a ``WeightOrigin``: which growth added each weight, for freezing the old ones as firmly as a run wants."""

    def __init__(self, widths: tuple[int, ...] | None = None, blocks: int | None = None, seed: int = 0):
        self.widths, self.blocks, self.seed = widths, blocks, seed

    def spec(self, old: VAESpec) -> VAESpec:
        widths = tuple(self.widths) if self.widths else tuple(old.widths)
        blocks = self.blocks or old.blocks
        if len(widths) != len(old.widths):
            raise ValueError(f"{len(widths)} widths for a network with {len(old.widths)} levels: the number of levels cannot change")
        if any(n < o for n, o in zip(widths, old.widths, strict=True)) or blocks < old.blocks:
            raise ValueError(f"an expansion cannot shrink: widths {tuple(old.widths)} and {old.blocks} blocks to {widths} and {blocks}")
        sizes = old.sizes()
        if any(w % size for w, size in zip(widths, sizes, strict=True)):
            raise ValueError(f"the widths must be multiples of the channels per normalization group of their level, {sizes}")
        if widths == tuple(old.widths) and blocks == old.blocks:
            raise ValueError("nothing to expand: the widths and blocks are those of the saved network")
        return VAESpec(widths, blocks, old.latent, old.channels, old.groups, sizes)

    def expand(self, model: HexVAEModel, origin: WeightOrigin | None = None) -> tuple[HexVAEModel, WeightOrigin]:
        old = VAESpec.from_dict(model.extra["vae"])
        new = self.spec(old)
        trained_state = dense_hex_state(model.state)  # old-format files carry split centre/cross hex convs
        torch.manual_seed(self.seed)
        net = new.build(GridSpec.from_dict(model.extra["grid"]).build())
        trained = dict(net.named_parameters())
        state = {k: v.clone() for k, v in net.state_dict().items()}
        grown = 1 if origin is None else origin.count
        generations = {name: torch.full(p.shape, grown, dtype=torch.uint8) for name, p in trained.items()}
        used: set[str] = set()
        for name, tensor in state.items():
            source = old_name(name, old, new)
            if source is not None and source not in trained_state:
                self._carry_over(name, source, tensor, model)
                continue
            if source is None:
                if name.split(".")[2:3] == [ADDED]:
                    tensor.zero_()
                continue
            used.add(source)
            kept = trained_state[source]
            corner = tuple(slice(0, n) for n in kept.shape)
            tensor[corner] = kept
            if tensor.dim() >= 2:
                tensor[: kept.shape[0], kept.shape[1] :] = 0
            if name in generations:
                before = torch.zeros(kept.shape, dtype=torch.uint8) if origin is None else origin.generations.get(source)
                if before is None or before.shape != kept.shape:
                    raise ValueError(f"the weight origin does not describe this network: {source}")
                generations[name][corner] = before
        if set(trained_state) - used:
            raise ValueError(f"these widths would drop trained weights ({sorted(set(model.state) - used)[0]}): keep levels that differ in width differing")
        extra = {**model.extra, "vae": new.to_dict()}
        return HexVAEModel(state, model.step, model.config, extra), WeightOrigin(generations)

    @staticmethod
    def _carry_over(name: str, source: str, tensor: Tensor, model: HexVAEModel) -> None:
        """A block whose input and output had the same width passed its input on unchanged; with different widths now it has a ``skip`` projection, which starts as that
        pass-through (the old channels straight on, nothing else)."""
        block, _, leaf = source.rpartition(".")
        block = block.removesuffix(".skip")
        if not source.endswith(("skip.weight", "skip.bias")):
            raise ValueError(f"the saved network has no weight {source} to continue {name}")
        tensor.zero_()
        if leaf == "weight":
            for i in range(model.state[f"{block}.norm1.weight"].shape[0]):
                tensor[i, i] = 1.0
