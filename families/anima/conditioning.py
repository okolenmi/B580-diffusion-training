"""Anima text conditioning: Qwen3 hidden states plus T5 token ids, which the adapter inside the DiT file turns into context.

What is cached per prompt is the adapter's *input* (``TextEncoding``): small, and independent of the DiT, so one cache serves
every DiT file. A batch (``AnimaConditioning``) is always ``tokens`` positions wide, so every step has the same shapes (captured
step graphs are reused) and the DiT sees the 512 context positions it was trained with; masks mark the real ones.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor

from storage.tensors import TensorFile

from ..api.parts import ModelPart, role_dtype
from ..general.conditioning import CachedTextKit, TensorConditioning, TensorGroup, TextEncoder, fixed
from ..general.loading import load_weights
from .text import QwenConfig, QwenEncoder
from .tokens import AnimaTokenizer, T5_END

TOKENS = 512
WIDTH = QwenConfig.width


def _pad(rows: Sequence[Tensor], length: int, fill=0) -> tuple[Tensor, Tensor]:
    """Rows (1, n, ...) padded with ``fill`` to ``length`` and stacked, with a (B, length) mask of the real positions."""
    out = rows[0].new_full((len(rows), length, *rows[0].shape[2:]), fill)
    mask = torch.zeros(len(rows), length, dtype=torch.bool, device=rows[0].device)
    for i, row in enumerate(rows):
        out[i, : row.shape[1]] = row[0]
        mask[i, : row.shape[1]] = True
    return out, mask


@dataclass(frozen=True)
class TextEncoding(TensorGroup):
    """One prompt: ``hidden`` (1, n, 1024) from Qwen3, ``ids`` (1, m) from T5's tokenizer."""

    hidden: Tensor
    ids: Tensor = fixed()


@dataclass(frozen=True)
class AnimaConditioning(TensorConditioning):
    hidden: Tensor                # (B, tokens, 1024), zero where not real
    ids: Tensor = fixed()         # (B, tokens), 0 where not real
    hidden_mask: Tensor = fixed() # (B, tokens) bool
    ids_mask: Tensor = fixed()    # (B, tokens) bool

    SEGMENTS: ClassVar[tuple[str, ...]] = ("qwen", "t5")

    @staticmethod
    def of(text: TextEncoding, tokens: int = TOKENS) -> AnimaConditioning:
        hidden, hidden_mask = _pad([text.hidden], tokens)
        ids, ids_mask = _pad([text.ids], tokens)
        return AnimaConditioning(hidden, ids, hidden_mask, ids_mask)

    def segments(self) -> dict[str, Tensor]:
        return {"qwen": self.hidden, "t5": self.ids}

    def _mix(self, other: AnimaConditioning, weight: Tensor, names: set[str]) -> AnimaConditioning:
        """Qwen's hidden states are mixed. T5 ids cannot be: a sample takes ``other``'s ids once its weight reaches 0.5."""
        hidden, hidden_mask = self.hidden, self.hidden_mask
        if "qwen" in names:
            w = weight[:, None, None]
            hidden = (self.hidden.float() * (1 - w) + other.hidden.float() * w).to(self.hidden.dtype)
            # a position stays while either side still has weight there
            hidden_mask = ((self.hidden_mask & (weight < 1)[:, None]) | (other.hidden_mask & (weight > 0)[:, None]))
        ids, ids_mask = self.ids, self.ids_mask
        if "t5" in names:
            take = (weight >= 0.5)[:, None]
            ids, ids_mask = torch.where(take, other.ids, self.ids), torch.where(take, other.ids_mask, self.ids_mask)
        return AnimaConditioning(hidden, ids, hidden_mask, ids_mask)


class AnimaTextEncoder(TextEncoder):
    """The Qwen3 encoder plus both tokenizers. Prompts longer than ``tokens`` are cut (the DiT's context has that many
    positions); T5's ids keep their closing ``</s>``."""

    def __init__(self, qwen: QwenEncoder, tokenizer: AnimaTokenizer, device="cpu", out_dtype: torch.dtype = torch.bfloat16,
                 tokens: int = TOKENS, batch_size: int = 16):
        super().__init__((qwen,), tokenizer, device, out_dtype, batch_size)
        self.qwen, self.tokens = qwen, tokens

    @property
    def encoder_dtype(self) -> torch.dtype:
        return self.qwen.model.norm.weight.dtype

    def _ids(self, text: str) -> tuple[list[int], list[int]]:
        qwen_ids, t5_ids = self.tokenizer.tokenize(text)
        if len(t5_ids) > self.tokens:
            t5_ids = t5_ids[: self.tokens - 1] + [T5_END]
        return qwen_ids[: self.tokens], t5_ids

    def _encode(self, prompts: Sequence[str]) -> list[TextEncoding]:
        rows = [self._ids(p) for p in prompts]
        step = self.rows_per_batch
        out: list[TextEncoding] = []
        for start in range(0, len(rows), step):
            chunk = rows[start:start + step]
            longest = max(len(q) for q, _ in chunk)
            ids = torch.zeros(len(chunk), longest, dtype=torch.long)
            mask = torch.zeros(len(chunk), longest, dtype=torch.long)
            for i, (q, _) in enumerate(chunk):
                ids[i, : len(q)] = torch.tensor(q)
                mask[i, : len(q)] = 1
            hidden = self.qwen(ids.to(self.device), mask.to(self.device) if len(chunk) > 1 else None)
            for i, (q, t) in enumerate(chunk):
                out.append(TextEncoding(hidden[i:i + 1, : len(q)].to(self.out_dtype), torch.tensor([t], dtype=torch.long, device=self.device)))
        return out


class AnimaConditioningKit(CachedTextKit):
    """Anima has no size conditioning."""

    FAMILY = "anima"
    ENCODING = TextEncoding
    CONDITIONING = AnimaConditioning

    def __init__(self, encoder: AnimaTextEncoder, typical_tokens: int = 128):
        super().__init__(encoder)
        self.typical_tokens = typical_tokens

    def assemble(self, text: TextEncoding, size=None) -> AnimaConditioning:
        return AnimaConditioning.of(text, self.encoder.tokens)

    def bytes_per_prompt(self) -> int:
        itemsize = torch.empty((), dtype=self.encoder.out_dtype).element_size()
        return self.typical_tokens * (WIDTH * itemsize + 8)


def load_text_encoder(parts: Mapping[str, ModelPart], tokenizer: AnimaTokenizer | None = None, *, device="cpu",
                      dtype: torch.dtype | Mapping[str, torch.dtype] = torch.bfloat16, out_dtype: torch.dtype = torch.bfloat16) -> AnimaTextEncoder:
    """Build the encoder from the ``qwen3`` part a Load Model node produced."""
    if "qwen3" not in parts:
        raise KeyError("Anima text encoding needs a 'qwen3' part")
    part = parts["qwen3"]
    dtype = role_dtype(dtype, "qwen3")
    layers = part.info.config.get("layers", QwenConfig.layers)
    if layers != QwenConfig.layers or part.info.config.get("hidden", WIDTH) != WIDTH:
        raise ValueError(f"the qwen3 file has {layers} layers of width {part.info.config.get('hidden')}; Anima uses Qwen3-0.6B")
    # Qwen3 is a bfloat16 model; float16 would overflow in its residual stream.
    state = TensorFile.read(part.source.path, part.source.prefix, dtype=torch.bfloat16 if dtype == torch.float16 else dtype)
    with torch.device("meta"):
        qwen = QwenEncoder()
    load_weights(qwen.model, state, "Qwen text encoder")
    return AnimaTextEncoder(qwen, tokenizer or AnimaTokenizer(near=part.source.path), device, out_dtype)
