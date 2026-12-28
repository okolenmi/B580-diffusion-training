"""What a family's text conditioning looks like to everything that is not that family.

Pure declarations: no torch import. Tensors appear only as ``Any`` here.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable
from collections.abc import Hashable, Mapping, Sequence


@runtime_checkable
class Conditioning(Protocol):
    """Opaque to the trainer; these operations are all it needs."""

    def to(self, device: Any = None, dtype: Any = None) -> Conditioning: ...

    def tensors(self) -> list[Any]:
        """Every tensor it holds, in a fixed order."""

    def map(self, fn: Any) -> Conditioning:
        """The same conditioning with ``fn`` applied to each tensor, in the order ``tensors`` lists them."""

    def index(self, i: Any) -> Conditioning: ...

    def blend(self, other: Conditioning, p: Any, segments: Sequence[str] | None = None) -> Conditioning: ...

    def segments(self) -> dict[str, Any]: ...

    def nbytes(self) -> int: ...


class ConditioningKit(Protocol):
    split_roles: tuple[str, ...]
    """The text-encoder parts that may each read a text of their own (``SplitPrompt``); empty when the family reads one."""

    def cache_key(self, prompt: str) -> Hashable: ...

    def encode_text(self, prompts: Sequence[str]) -> list[Any]:
        """The size-independent encodings worth caching; each has ``to(device, dtype)`` and ``nbytes()``."""

    def dump_text(self, text: Any) -> dict[str, Any]:
        """The tensors of a cached text encoding, by name, for a disk store."""

    def load_text(self, tensors: dict[str, Any]) -> Any:
        """The text encoding ``dump_text`` made these tensors from."""

    def assemble(self, text: Any, size: Any = None) -> Conditioning:
        """One conditioning from a cached text encoding and the image size it is for."""

    def encode(self, prompts: Sequence[str], sizes: Sequence[Any] | None = None) -> list[Conditioning]: ...

    def stack(self, items: Sequence[Conditioning]) -> Conditioning: ...

    def blank(self, size: Any = None) -> Conditioning: ...

    def bytes_per_prompt(self) -> int: ...


class SplitPrompt(str):
    """One text per text encoder, by part name, for kits that declare ``split_roles``. The string value joins the parts, so two
    prompts with the same parts are one prompt to caches and stores. ``lifetime`` is set by whoever builds it (the
    data layer), and read back the same way as for any prompt."""

    parts: Mapping[str, str]

    def __new__(cls, parts: Mapping[str, str]) -> SplitPrompt:
        obj = super().__new__(cls, "\x1f".join(f"{role}:{text}" for role, text in parts.items()))
        obj.parts = dict(parts)
        return obj

    def text_for(self, role: str) -> str:
        return self.parts[role]


def prompt_line(prompt: str) -> str:
    """A prompt as one line a person can read; the texts of a prompt per encoder are told apart by their role."""
    parts = prompt.parts if isinstance(prompt, SplitPrompt) else None
    return " | ".join(f"{role}: {text}" for role, text in parts.items()) if parts else str(prompt)
