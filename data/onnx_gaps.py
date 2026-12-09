"""Operators that onnx2torch lacks at opset 18 only because 18 moved an argument: ``Split`` takes ``num_outputs`` and the ``Reduce*`` family takes ``axes`` as an
input, as ``ReduceSum`` has since 13. Their older converters are reused; an operator that is missing for another reason is reported, all of them at once."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

REDUCES = ("ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSumSquare")
_registered = False


def register() -> None:
    """Add the converters to onnx2torch once per process."""
    global _registered
    if _registered:
        return
    import torch
    from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes
    from onnx2torch.node_converters.registry import add_converter
    from onnx2torch.utils.common import OnnxMapping, OnnxToTorchModule, OperationConverterResult, get_const_value, onnx_mapping_from_node

    class SplitEqually(torch.nn.Module, OnnxToTorchModule):
        def __init__(self, axis: int, outputs: int):
            super().__init__()
            self.axis, self.outputs = axis, outputs

        def forward(self, tensor, split=None):
            sizes = split.tolist() if split is not None else math.ceil(tensor.shape[self.axis] / self.outputs)  # the last piece is the smaller one
            return torch.split(tensor, sizes, dim=self.axis)

    @add_converter(operation_type="Split", version=18)
    def _split(node: Any, _graph: Any) -> Any:
        return OperationConverterResult(torch_module=SplitEqually(node.attributes.get("axis", 0), int(node.attributes.get("num_outputs", len(node.output_values)))),
                                        onnx_mapping=onnx_mapping_from_node(node=node))

    def reduce(node: Any, graph: Any) -> Any:
        keepdims = node.attributes.get("keepdims", 1)
        if len(node.input_values) > 1:
            try:
                axes = get_const_value(node.input_values[1], graph).tolist()
            except KeyError as error:
                raise NotImplementedError(f"{node.operation_type} with axes computed at run time") from error
        elif node.attributes.get("noop_with_empty_axes", 0):
            return OperationConverterResult(torch_module=torch.nn.Identity(), onnx_mapping=OnnxMapping(inputs=(node.input_values[0],), outputs=node.output_values))
        else:
            axes = None
        return OperationConverterResult(torch_module=OnnxReduceStaticAxes(operation_type=node.operation_type, axes=axes, keepdims=keepdims),
                                        onnx_mapping=OnnxMapping(inputs=(node.input_values[0],), outputs=node.output_values))

    for name in REDUCES:
        add_converter(operation_type=name, version=18)(reduce)

    class ReshapeLiteral(torch.nn.Module, OnnxToTorchModule):
        """``allowzero=1``: a zero in the shape is a dimension of size zero, which is what ``torch.reshape`` does with it."""

        def forward(self, tensor, shape):
            return torch.reshape(tensor, shape.tolist())

    _allow_zero(ReshapeLiteral, onnx_mapping_from_node, OperationConverterResult)
    _registered = True


def _allow_zero(literal: type, mapping: Any, result: Any) -> None:
    """The stock Reshape converter refuses ``allowzero=1``; put the literal one in front of it for that case only (the registry has no way to extend a converter)."""
    from onnx2torch.node_converters import registry

    for version in (5, 13, 14):
        key = registry.OperationDescription(domain="", operation_type="Reshape", version=version)
        stock = registry._CONVERTER_REGISTRY[key]  # noqa: SLF001

        def converter(node: Any, graph: Any, stock: Any = stock) -> Any:
            if node.attributes.get("allowzero", 0) == 1:
                return result(torch_module=literal(), onnx_mapping=mapping(node=node))
            return stock(node, graph)

        registry._CONVERTER_REGISTRY[key] = converter  # noqa: SLF001


def unsupported(proto: Any) -> list[str]:
    """Every ``Operator (opset N)`` of the graph that onnx2torch cannot convert, in the order they first appear."""
    from onnx2torch.node_converters.registry import get_converter

    opsets = {item.domain: item.version for item in proto.opset_import}
    seen: dict[str, None] = {}
    for node in _nodes(proto.graph):
        try:
            get_converter(node.op_type, opsets.get(node.domain, 1), node.domain)
        except NotImplementedError:
            seen[f"{node.op_type} (opset {opsets.get(node.domain, 1)})"] = None
    return list(seen)


def _nodes(graph: Any) -> Iterable[Any]:
    for node in graph.node:
        yield node
        for attribute in node.attribute:
            if attribute.g.node:
                yield from _nodes(attribute.g)
