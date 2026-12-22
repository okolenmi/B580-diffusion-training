"""SDXL text conditioning: the two CLIP towers, size embeddings, and the object that carries the result.

A conditioning is ``ctx`` (B, 77 * sections, 2048: CLIP-L's 768 then CLIP-G's 1280 features) and ``y``
(B, 2816: CLIP-G's pooled 1280 then six 256-wide size embeddings). ``y`` stays float32 and ``ctx`` is stored in
the encoder's output dtype.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import ClassVar

import torch
from torch import Tensor

from storage.tensors import TensorFile

from ..api.conditioning import SplitPrompt
from ..api.parts import ModelPart, role_dtype
from ..general.clip.checkpoint import to_tower_state
from ..general.clip.model import CLIP_G, CLIP_L, CLIPConfig, CLIPTextTower
from ..general.clip.tokenizer import CLIPTokenizer
from ..general.conditioning import CachedTextKit, TensorConditioning, TensorGroup, TextEncoder, fixed
from ..general.embeddings import timestep_embedding
from ..general.loading import load_weights

L_WIDTH, G_WIDTH, SIZE_WIDTH = 768, 1280, 256


@dataclass(frozen=True)
class TextEncoding(TensorGroup):
    """The size-independent half: what the towers produce from a prompt."""

    ctx: Tensor
    pooled: Tensor


def size_embedding(height: int, width: int, crop: tuple[int, int] = (0, 0),
                   target: tuple[int, int] | None = None, device="cpu") -> Tensor:
    """(1, 1536) embedding of height, width, crop top, crop left, target height, target width."""
    target_h, target_w = target if target is not None else (height, width)
    values = torch.tensor([height, width, crop[0], crop[1], target_h, target_w], dtype=torch.float32, device=device)
    return timestep_embedding(values, SIZE_WIDTH).reshape(1, -1)


def _pad_sections(ctx: Tensor, length: int) -> Tensor:
    return ctx if ctx.shape[1] == length else torch.nn.functional.pad(ctx, (0, 0, 0, length - ctx.shape[1]))


@dataclass(frozen=True)
class SDXLConditioning(TensorConditioning):
    ctx: Tensor
    y: Tensor = fixed()

    SEGMENTS: ClassVar[tuple[str, ...]] = ("clip_l", "clip_g", "pooled", "size")

    @staticmethod
    def of(text: TextEncoding, size: Sequence[int], crop: tuple[int, int] = (0, 0),
           target: tuple[int, int] | None = None) -> SDXLConditioning:
        """Cached text with the size embeddings of one image (``size`` is height, width)."""
        emb = size_embedding(size[0], size[1], crop, target, device=text.pooled.device)
        return SDXLConditioning(text.ctx, torch.cat([text.pooled, emb], dim=-1))

    @classmethod
    def _aligned(cls, items: Sequence[SDXLConditioning]) -> list[SDXLConditioning]:
        # Prompts past one 77-token section carry longer contexts; pad shorter ones with zero tokens so a
        # batch can mix section counts (the padded tokens are attended with zero values).
        longest = max(c.ctx.shape[1] for c in items)
        return [cls(_pad_sections(c.ctx, longest), c.y) for c in items]

    def segments(self) -> dict[str, Tensor]:
        return {"clip_l": self.ctx[..., :L_WIDTH], "clip_g": self.ctx[..., L_WIDTH:],
                "pooled": self.y[:, :G_WIDTH], "size": self.y[:, G_WIDTH:]}

    def _mix(self, other: SDXLConditioning, weight: Tensor, names: set[str]) -> SDXLConditioning:
        if self.ctx.shape[0] != other.ctx.shape[0] or self.ctx.shape[2:] != other.ctx.shape[2:]:
            raise ValueError(f"cannot blend contexts of shape {tuple(self.ctx.shape)} and {tuple(other.ctx.shape)}")
        a, b = self._aligned([self, other])
        weight = weight.view(-1, 1)
        ctx_w = torch.zeros(a.ctx.shape[-1], device=a.ctx.device)
        ctx_w[:L_WIDTH] = "clip_l" in names
        ctx_w[L_WIDTH:] = "clip_g" in names
        y_w = torch.zeros(a.y.shape[-1], device=a.y.device)
        y_w[:G_WIDTH] = "pooled" in names
        y_w[G_WIDTH:] = "size" in names
        ctx_mix = a.ctx.float() * (1 - weight[:, :, None] * ctx_w) + b.ctx.float() * (weight[:, :, None] * ctx_w)
        y_mix = a.y * (1 - weight * y_w) + b.y.to(a.y.dtype) * (weight * y_w)
        return SDXLConditioning(ctx_mix.to(a.ctx.dtype), y_mix)


class SDXLTextEncoder(TextEncoder):
    """Both towers plus the tokenizer. Prompts longer than one 77-token section become several sections whose
    hidden states are joined along the sequence axis; the pooled vector comes from the first section."""

    def __init__(self, clip_l: CLIPTextTower, clip_g: CLIPTextTower, tokenizer, device="cpu",
                 out_dtype: torch.dtype = torch.bfloat16, batch_size: int = 64):
        super().__init__((clip_l, clip_g), tokenizer, device, out_dtype, batch_size)
        self.clip_l, self.clip_g = clip_l, clip_g

    @property
    def encoder_dtype(self) -> torch.dtype:
        return self.clip_g.text_model.final_layer_norm.weight.dtype

    def _encode(self, prompts: Sequence[str]) -> list[TextEncoding]:
        rows_l, rows_g, owner = [], [], []
        for index, prompt in enumerate(prompts):
            sec_ls, sec_gs = self._sections(prompt)
            for sec_l, sec_g in zip(sec_ls, sec_gs, strict=True):
                rows_l.append(sec_l)
                rows_g.append(sec_g)
                owner.append(index)
        step = self.rows_per_batch
        hidden, pooled_all = [], []
        for start in range(0, len(rows_l), step):
            tok_l = torch.tensor(rows_l[start:start + step], dtype=torch.long, device=self.device)
            tok_g = torch.tensor(rows_g[start:start + step], dtype=torch.long, device=self.device)
            h_l, _ = self.clip_l(tok_l)
            h_g, pooled = self.clip_g(tok_g)
            hidden.append(torch.cat([h_l, h_g], dim=-1))
            pooled_all.append(pooled)
        hidden, pooled_all = torch.cat(hidden), torch.cat(pooled_all)
        out: list[TextEncoding] = []
        for index in range(len(prompts)):
            rows = [i for i, o in enumerate(owner) if o == index]
            ctx = torch.cat([hidden[i] for i in rows], dim=0).unsqueeze(0).to(self.out_dtype)
            out.append(TextEncoding(ctx, pooled_all[rows[0]].unsqueeze(0).to(self.out_dtype)))
        return out

    def _sections(self, prompt: str) -> tuple[list[list[int]], list[list[int]]]:
        """Token sections of each tower. A ``SplitPrompt`` gives each tower its own text; the shorter side is
        filled with empty sections so both sides join section by section."""
        if not isinstance(prompt, SplitPrompt):
            both = self.tokenizer.tokenize(prompt)
            return both["l"], both["g"]
        sec_l = self.tokenizer.tokenize(prompt.text_for("l"))["l"]
        sec_g = self.tokenizer.tokenize(prompt.text_for("g"))["g"]
        blank = self.tokenizer.tokenize("")
        while len(sec_l) < len(sec_g):
            sec_l = sec_l + blank["l"]
        while len(sec_g) < len(sec_l):
            sec_g = sec_g + blank["g"]
        return sec_l, sec_g


class SDXLConditioningKit(CachedTextKit):
    FAMILY = "sdxl"
    ENCODING = TextEncoding
    CONDITIONING = SDXLConditioning

    split_roles = ("l", "g")  # the towers that may read different texts (``SplitPrompt``)
    split_parts = {"clip_l": "l", "clip_g": "g"}  # which encoder part feeds which tower

    def __init__(self, encoder: SDXLTextEncoder, default_size: tuple[int, int] = (1024, 1024)):
        super().__init__(encoder)
        self.default_size = default_size

    def assemble(self, text: TextEncoding, size: Sequence[int] | None = None) -> SDXLConditioning:
        """``size`` is (height, width), or for a sample placed in a padded canvas (height, width, crop top, crop left, canvas
        height, canvas width), all in pixels."""
        if size is None:
            size = self.default_size
        if len(size) == 6:
            return SDXLConditioning.of(text, tuple(size[:2]), tuple(size[2:4]), tuple(size[4:]))
        return SDXLConditioning.of(text, tuple(size))

    def bytes_per_prompt(self, sections: int = 1) -> int:
        itemsize = torch.empty((), dtype=self.encoder.out_dtype).element_size()
        return 77 * sections * (L_WIDTH + G_WIDTH) * itemsize + (G_WIDTH + 6 * SIZE_WIDTH) * 4


def _tower_from_part(part: ModelPart, config: CLIPConfig, dtype: torch.dtype) -> CLIPTextTower:
    layers = part.info.config.get("layers", config.layers)
    if layers != config.layers:
        raise ValueError(f"{part.role} file has {layers} layers, expected {config.layers}")
    state = TensorFile.read(part.source.path, part.source.prefix, dtype=dtype)
    state = to_tower_state(state, part.info.config.get("layout", "hf"), config.layers)
    with torch.device("meta"):
        tower = CLIPTextTower(config)
    load_weights(tower, state, "CLIP")
    return tower


def load_text_encoder(parts: Mapping[str, ModelPart], tokenizer: CLIPTokenizer | None = None, *, device="cpu",
                      dtype: torch.dtype | Mapping[str, torch.dtype] = torch.float16, out_dtype: torch.dtype = torch.bfloat16,
                      configs: tuple[CLIPConfig, CLIPConfig] = (CLIP_L, CLIP_G)) -> SDXLTextEncoder:
    """Build the encoder from the ``clip_l`` and ``clip_g`` parts a Load Model node produced."""
    for role in ("clip_l", "clip_g"):
        if role not in parts:
            raise KeyError(f"SDXL text encoding needs a {role!r} part")
    return SDXLTextEncoder(_tower_from_part(parts["clip_l"], configs[0], role_dtype(dtype, "clip_l")),
                           _tower_from_part(parts["clip_g"], configs[1], role_dtype(dtype, "clip_g")),
                           tokenizer or CLIPTokenizer(), device, out_dtype)
