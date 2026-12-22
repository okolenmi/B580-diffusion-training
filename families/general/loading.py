"""Putting a checkpoint's tensors into a network."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor, nn


def load_weights(model: nn.Module, state: Mapping[str, Tensor], what: str, *, assign: bool = True) -> None:
    """Loads ``state`` with every tensor accounted for: weights that do not fit are an error, never a network left partly random.

    ``assign``: the network takes the tensors of ``state`` as its own (their dtype and device); otherwise they are copied into the
    ones it has."""
    result = model.load_state_dict(state, strict=False, assign=assign)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"{what} weights do not fit: {len(result.missing_keys)} missing (e.g. {result.missing_keys[:2]}), "
                         f"{len(result.unexpected_keys)} unexpected (e.g. {result.unexpected_keys[:2]})")
