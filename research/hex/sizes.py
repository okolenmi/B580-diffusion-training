"""Patch sizes for training a grid network on more than one size, and networks of those sizes that share one set of weights."""

from __future__ import annotations

from torch import nn

from .heximage import cell_patch


def ladder(largest: tuple[int, int], smallest: float, step: int, levels: int) -> list[tuple[int, int]]:
    """Patch shapes ``(rows, columns)`` from ``largest`` down in steps of ``step`` columns to ``smallest`` (a share of the largest columns), the rows following at the
    same proportion, every side a multiple of the unit a network with ``levels`` halvings needs. Largest first; ``smallest`` of 1 gives just the largest."""
    rows, columns = largest
    unit = 1 << levels
    step = max(unit, -(-step // unit) * unit)
    floor = max(unit, round(smallest * columns))
    shapes: list[tuple[int, int]] = []
    for c in range(columns, floor - 1, -step):
        shape = cell_patch(round(rows * c / columns), c, levels)
        if shape not in shapes:
            shapes.append(shape)
    return shapes


def tie(network: nn.Module, base: nn.Module) -> None:
    """Make ``network`` (built for another grid shape) use the very parameters of ``base``: one set of weights, trained by whichever shape a step draws."""
    for name, parameter in base.named_parameters():
        parent, _, leaf = name.rpartition(".")
        owner = network.get_submodule(parent) if parent else network
        if leaf not in owner._parameters or owner._parameters[leaf].shape != parameter.shape:
            raise ValueError(f"{name} does not have the same shape on both grids, so the weights cannot be shared")
        owner._parameters[leaf] = parameter
