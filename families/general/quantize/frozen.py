"""What every frozen-weight quantizer shares: the report and the walk over a network's linear layers."""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import nn

from ..adapters.layers import AdaptedLinear


@dataclass
class QuantizeReport:
    backend: str
    label: str = "int8"
    layers: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    skipped: dict[str, int] = field(default_factory=dict)  # reason -> layers

    @property
    def saved_mb(self) -> float:
        return (self.bytes_before - self.bytes_after) / 2**20

    def summary(self) -> str:
        left = "".join(f"; {count} left as they were ({why})" for why, count in sorted(self.skipped.items()))
        return f"{self.label} base weights ({self.backend}): {self.layers} layers, {self.saved_mb:.0f} MB saved{left}"


RELEASE_EVERY = 8  # layers between two calls of ``release``


class FrozenQuantizer:
    """Converts the eligible linear layers of a network one layer at a time (the peak is one dense weight).

    A subclass says which layers can convert (``shape_problem``), how an adapted layer converts (``convert_adapted``, returns the bytes it
    now holds) and how a plain ``nn.Linear`` converts (``replacement``, returns the new module and its bytes).
    """

    label = "?"

    def __init__(self, backend, min_params: int):
        self.backend, self.min_params = backend, min_params

    def shape_problem(self, weight_shape) -> str | None:
        raise NotImplementedError

    def weight_error(self, weight) -> float:
        """Relative error of this layer's weight after quantizing and rebuilding it (nothing is changed)."""
        raise NotImplementedError

    def convert_adapted(self, layer: AdaptedLinear) -> int:
        raise NotImplementedError

    def replacement(self, layer: nn.Linear) -> tuple[nn.Module, int]:
        raise NotImplementedError

    @staticmethod
    def _staged(layer: nn.Linear, move_to) -> nn.Linear:
        """The layer's dense weight on ``move_to`` inside a layer of its own: the network's layer never holds it on the card, so nothing
        that keeps the network (or its parameters) alive can keep the dense copy."""
        if move_to is None:
            return layer
        staged = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None, device="meta")
        staged.weight = nn.Parameter(layer.weight.detach().to(move_to), requires_grad=False)
        if layer.bias is not None:
            staged.bias = nn.Parameter(layer.bias.detach().to(move_to), requires_grad=False)
        return staged

    @staticmethod
    def _free_dense(staged: nn.Linear, replacement: nn.Module) -> None:
        """Empty the dense weight now rather than when its last holder lets go (unless the replacement shares its storage)."""
        dense = staged.weight.data
        if dense.is_meta or any(t.data_ptr() == dense.data_ptr() for t in replacement.state_dict().values() if t.numel()):
            return
        staged.weight.data = dense.new_empty(0)

    def _why_not(self, layer: nn.Module) -> str | None:
        if isinstance(layer, AdaptedLinear):
            if layer.kind != "lora":
                return "DoRA reads the dense weight every step"
            if layer.is_quantized:
                return "already quantized"
            weight = layer.base_weight
        else:
            weight = layer.weight
        if weight.numel() < self.min_params:
            return f"under {self.min_params:,} parameters"
        return self.shape_problem(weight.shape)

    def run(self, module: nn.Module, move_to=None, release=None) -> QuantizeReport:
        """``move_to``: the network still waits on the host; each layer's weight is copied to that device just before it converts, so
        the card never holds the dense network, only the converted part and one dense layer. What stays unconverted is
        left on the host for the caller to move. ``release(layers_done)``: called after every few layers and at the end, for a caller that
        hands the allocator's cached blocks back (they pile up on the card across hundreds of layers and the driver cannot take them)."""
        problem = self.backend.problem()
        if problem is not None:
            raise RuntimeError(f"{self.label} base weights: {problem}")
        report = QuantizeReport(self.backend.name, self.label)
        for parent in list(module.modules()):
            for name, child in list(parent.named_children()):
                if not isinstance(child, (nn.Linear, AdaptedLinear)):
                    continue
                why = self._why_not(child)
                if why is not None:
                    if why != "already quantized":
                        report.skipped[why] = report.skipped.get(why, 0) + 1
                    continue
                if isinstance(child, AdaptedLinear):
                    if move_to is not None:
                        child.to(move_to)
                    before = child.base_weight.numel() * child.base_weight.element_size()
                    after = self.convert_adapted(child)
                else:
                    before = child.weight.numel() * child.weight.element_size()
                    staged = self._staged(child, move_to)
                    replacement, after = self.replacement(staged)
                    if staged is not child:
                        self._free_dense(staged, replacement)
                    setattr(parent, name, replacement)
                report.layers += 1
                report.bytes_before += before
                report.bytes_after += after
                if release is not None and report.layers % RELEASE_EVERY == 0:
                    release(report.layers)
        if release is not None:
            release(report.layers)
        return report
