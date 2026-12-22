"""A linear layer's frozen weight kept in a smaller format: what a format must offer, and the layer that computes with it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import torch
from torch import Tensor, nn

from .kernels import KernelBackend


class FrozenWeight(ABC):
    """One stored format. It holds no weight itself: the layer keeps the tensors ``quantize`` returned as buffers and hands them back,
    with the dense shape ``(out_features, in_features)`` they stand for. One object serves every layer of a network."""

    label: ClassVar[str]
    NAMES: ClassVar[tuple[str, ...]]  # the buffer names of the tensors in a converted layer
    for_adapters: ClassVar[bool] = True  # an adapted (trained) layer can keep its base weight this way
    low_precision: ClassVar[bool] = False  # the product itself runs below bf16

    def __init__(self, backend: KernelBackend):
        self.backend = backend

    @abstractmethod
    def shape_problem(self, shape: Sequence[int]) -> str | None:
        """Why a weight of this shape cannot be stored this way, or None."""

    @abstractmethod
    def quantize(self, weight: Tensor) -> tuple[Tensor | None, ...]:
        """The stored tensors of a dense weight, one for each of ``NAMES`` (None where an option leaves one unused)."""

    @abstractmethod
    def dense(self, tensors: Sequence[Tensor | None], shape: Sequence[int], dtype: torch.dtype = torch.bfloat16) -> Tensor:
        """The weight rebuilt from its stored tensors."""

    @abstractmethod
    def linear(self, x: Tensor, tensors: Sequence[Tensor | None], bias: Tensor | None, shape: Sequence[int]) -> Tensor:
        """``x @ W.T + bias`` against the stored weight, with the gradient of the input where the format trains."""

    @abstractmethod
    def read_bytes(self, element_bytes: int) -> float:
        """Bytes of memory traffic per weight in one forward, for activations of ``element_bytes``."""

    @staticmethod
    def stored_bytes(tensors: Sequence[Tensor | None]) -> int:
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)


class FrozenLinear(nn.Module):
    """A frozen ``nn.Linear`` whose weight is kept in ``store``'s format."""

    def __init__(self, original: nn.Linear, store: FrozenWeight):
        super().__init__()
        self.in_features, self.out_features = original.in_features, original.out_features
        self.store = store
        for name, tensor in zip(store.NAMES, store.quantize(original.weight.detach()), strict=True):
            self.register_buffer(name, tensor)
        self.register_buffer("bias", original.bias.detach() if original.bias is not None else None)

    def tensors(self) -> list[Tensor | None]:
        return [getattr(self, name) for name in self.store.NAMES]

    @property
    def shape(self) -> tuple[int, int]:
        return self.out_features, self.in_features

    @property
    def stored_bytes(self) -> int:
        return self.store.stored_bytes(self.tensors())

    def dense(self, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        return self.store.dense(self.tensors(), self.shape, dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.store.linear(x, self.tensors(), self.bias, self.shape)
