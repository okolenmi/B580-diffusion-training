"""What the text conditioning of every family is built from: batches of named tensors, a cached per-prompt encoding, the encoder that
makes it and the kit that arranges it (the interfaces are ``families.api.conditioning``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, Self

import torch
from torch import Tensor

FIXED_DTYPE = {"follows_dtype": False}  # field metadata: ``to(dtype=...)`` moves the tensor but never casts it


def fixed() -> Any:
    """A tensor field whose dtype is part of its meaning (ids, masks, embeddings that stay float32)."""
    return field(metadata=FIXED_DTYPE)


@dataclass(frozen=True)
class TensorGroup:
    """A dataclass whose fields are all tensors. Their names are the names they are stored under."""

    def tensors(self) -> list[Tensor]:
        return [getattr(self, f.name) for f in fields(self)]

    def by_name(self) -> dict[str, Tensor]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def map(self, fn) -> Self:
        """The same group with ``fn`` applied to each tensor, in the order ``tensors`` lists them."""
        return type(self)(*(fn(t) for t in self.tensors()))

    def to(self, device=None, dtype=None) -> Self:
        return type(self)(*(getattr(self, f.name).to(device=device, dtype=dtype if f.metadata.get("follows_dtype", True) else None)
                            for f in fields(self)))

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors())


class TensorConditioning(TensorGroup, ABC):
    """A batch of conditionings (the first axis of every tensor), with named segments that can be blended separately."""

    SEGMENTS: ClassVar[tuple[str, ...]]

    @classmethod
    def stack(cls, items: Sequence[Self]) -> Self:
        return cls(*(torch.cat(parts) for parts in zip(*(item.tensors() for item in cls._aligned(items)), strict=True)))

    @classmethod
    def _aligned(cls, items: Sequence[Self]) -> Sequence[Self]:
        """``items`` brought to one shape apart from the batch axis."""
        return items

    @property
    def tokens(self) -> int:
        """How long the sequence is that the network attends to (the first tensor in every family): with the latent's size it
        is the step's shape, and a new one builds new kernels."""
        return self.tensors()[0].shape[1]

    def index(self, i) -> Self:
        if isinstance(i, int):
            i = slice(i, i + 1)
        return self.map(lambda t: t[i])

    @abstractmethod
    def segments(self) -> dict[str, Tensor]:
        """The part of the tensors each name in ``SEGMENTS`` stands for."""

    def blend(self, other: Self, p, segments: Sequence[str] | None = None) -> Self:
        """``self * (1 - p) + other * p`` on the chosen segments (all by default); the rest stay as in ``self``.

        ``p`` is a float or a per-sample tensor of shape (B,).
        """
        names = set(segments) if segments is not None else set(self.SEGMENTS)
        unknown = names - set(self.SEGMENTS)
        if unknown:
            raise ValueError(f"unknown segment(s) {sorted(unknown)}; choose from {self.SEGMENTS}")
        first = self.tensors()[0]
        weight = torch.as_tensor(p, dtype=torch.float32, device=first.device).reshape(-1)
        if weight.numel() == 1:
            weight = weight.expand(first.shape[0])
        return self._mix(other, weight, names)

    @abstractmethod
    def _mix(self, other: Self, weight: Tensor, names: set[str]) -> Self:
        """``blend`` with a per-sample ``weight`` (B,) and checked segment ``names``."""


class TextEncoder(ABC):
    """The frozen encoder models of a family plus its tokenizer."""

    def __init__(self, models: Sequence[torch.nn.Module], tokenizer: Any, device, out_dtype: torch.dtype, batch_size: int):
        self._models = tuple(models)
        self.tokenizer, self.out_dtype, self.batch_size = tokenizer, out_dtype, batch_size
        for model in self._models:
            model.eval().requires_grad_(False)
        self.to(device)

    def to(self, device) -> None:
        """Move the models (to ``"cpu"`` to free the accelerator once everything is cached)."""
        self.device = torch.device(device)
        for model in self._models:
            model.to(self.device)

    def modules(self) -> tuple[torch.nn.Module, ...]:
        return self._models

    @property
    @abstractmethod
    def encoder_dtype(self) -> torch.dtype:
        """The dtype the models compute in."""

    def batching_available(self) -> bool:
        """Batched and one-at-a-time encodings agree to the last bit only in float32; a cached prompt must not depend on which
        prompts were encoded beside it (docs/lessons)."""
        return self.encoder_dtype == torch.float32

    @property
    def rows_per_batch(self) -> int:
        return self.batch_size if self.batching_available() else 1

    def encode_text(self, prompts: Sequence[str]) -> list[TensorGroup]:
        if not prompts:
            return []
        with torch.no_grad():
            return self._encode(prompts)

    @abstractmethod
    def _encode(self, prompts: Sequence[str]) -> list[TensorGroup]:
        """One size-independent encoding per prompt."""


class CachedTextKit(ABC):
    """The family-facing surface of an encoder: what is cached per prompt is its ``ENCODING``; a conditioning is assembled from that
    and the image size."""

    FAMILY: ClassVar[str]
    ENCODING: ClassVar[type[TensorGroup]]
    CONDITIONING: ClassVar[type[TensorConditioning]]
    split_roles: ClassVar[tuple[str, ...]] = ()

    def __init__(self, encoder: TextEncoder):
        self.encoder = encoder

    def cache_key(self, prompt: str) -> tuple[str, str]:
        return (self.FAMILY, prompt)

    def encode_text(self, prompts: Sequence[str]) -> list[TensorGroup]:
        return self.encoder.encode_text(prompts)

    def dump_text(self, text: TensorGroup) -> dict[str, Tensor]:
        return text.by_name()

    def load_text(self, tensors: dict[str, Tensor]) -> TensorGroup:
        return self.ENCODING(**tensors)

    @abstractmethod
    def assemble(self, text: TensorGroup, size: Sequence[int] | None = None) -> TensorConditioning:
        """One conditioning from a cached text encoding and the image size it is for."""

    def encode(self, prompts: Sequence[str], sizes: Sequence | None = None) -> list[TensorConditioning]:
        texts = self.encode_text(prompts)
        return [self.assemble(text, size) for text, size in zip(texts, sizes or [None] * len(prompts), strict=True)]

    def stack(self, items: Sequence[TensorConditioning]) -> TensorConditioning:
        return self.CONDITIONING.stack(items)

    def blank(self, size: Sequence[int] | None = None) -> TensorConditioning:
        return self.encode([""], [size])[0]

    @abstractmethod
    def bytes_per_prompt(self) -> int:
        """What one cached encoding takes, for sizing the cache."""
