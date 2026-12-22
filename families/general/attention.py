"""Attention as every network here computes it: heads split out of the channels, one kernel call, heads joined again.

The networks differ in their projections, norms, position embeddings and masks, which stay with them.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

_replacement = None  # an alternative to the stock kernel while a ``replace_sdpa`` block is open


@contextlib.contextmanager
def replace_sdpa(function):
    """Within the block every attention call without a mask or causality goes through ``function(q, k, v)`` (tensors of shape
    batch, heads, length, head_dim)."""
    global _replacement
    previous, _replacement = _replacement, function
    try:
        yield
    finally:
        _replacement = previous


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, mask: torch.Tensor | None = None, causal: bool = False) -> torch.Tensor:
    """The attention kernel over (B, heads, N, head_dim) tensors."""
    if _replacement is not None and mask is None and not causal:
        return _replacement(q, k, v)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)


def split_heads(t: torch.Tensor, heads: int) -> torch.Tensor:
    """(B, N, heads * head_dim) -> (B, heads, N, head_dim)."""
    b, _, width = t.shape
    return t.view(b, -1, heads, width // heads).transpose(1, 2)


def join_heads(t: torch.Tensor) -> torch.Tensor:
    """(B, heads, N, head_dim) -> (B, N, heads * head_dim)."""
    b, heads, n, head_dim = t.shape
    return t.transpose(1, 2).reshape(b, n, heads * head_dim)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, *, causal: bool = False) -> torch.Tensor:
    """Multi-head attention over (B, N, heads * head_dim) tensors."""
    return join_heads(sdpa(split_heads(q, heads), split_heads(k, heads), split_heads(v, heads), causal=causal))


def attend_pixels(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One head over all positions of feature maps (B, C, H, W), the channels being the features (what the autoencoders do)."""
    b, c, h, w = q.shape
    q, k, v = (t.reshape(b, c, h * w).transpose(1, 2).contiguous() for t in (q, k, v))
    return attend(q, k, v, 1).transpose(1, 2).reshape(b, c, h, w)
