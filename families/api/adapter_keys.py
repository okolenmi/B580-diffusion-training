"""What saved adapter files call their tensors, and what a file's header alone says about an adapter.

The one list of those names: writing and reading (``families.general.adapters.schemes``), recognising a file (``detection``)
and describing one without loading it all go by it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .header import HeaderIndex

ALPHA = "alpha"

#: factor -> what the tensor's name ends with, one table per way of writing a file.
KOHYA = {"lora_A": ".lora_down.weight", "lora_B": ".lora_up.weight", ALPHA: ".alpha"}
NATIVE = {"lora_A": ".lora_A", "lora_B": ".lora_B", "magnitude": ".magnitude", ALPHA: ".alpha"}
PEFT = {"lora_A": ".lora_A.weight", "lora_B": ".lora_B.weight", ALPHA: ".alpha"}
#: PEFT's own saving keeps the adapter's name in the key; files like that are recognised, not written.
PEFT_NAMED = {"lora_A": ".lora_A.default.weight", "lora_B": ".lora_B.default.weight"}

_TABLES = (KOHYA, NATIVE, PEFT, PEFT_NAMED)
_ANY = tuple(sorted({suffix for table in _TABLES for suffix in table.values()}))
_DOWN = tuple(sorted({table["lora_A"] for table in _TABLES}))


def looks_like_adapter(index: HeaderIndex) -> bool:
    """A LoRA-style file: most keys are low-rank factors or alphas."""
    if not len(index):
        return False
    return sum(1 for key in index.entries if key.endswith(_ANY)) / len(index) > 0.5


@dataclass(frozen=True)
class AdapterSummary:
    """``dtype`` and ``rank`` are None when the file has no layers or its layers disagree; ``layers`` tells which."""

    dtype: str | None
    rank: int | None
    layers: int


def summarize(index: HeaderIndex) -> AdapterSummary:
    """Read off each layer's down factor, whose first dimension is the rank."""
    down = [info for key, info in index.entries.items() if key.endswith(_DOWN)]
    dtypes = {info.dtype for info in down}
    ranks = {info.shape[0] for info in down if info.shape}
    return AdapterSummary(dtypes.pop() if len(dtypes) == 1 else None, ranks.pop() if len(ranks) == 1 else None, len(down))
