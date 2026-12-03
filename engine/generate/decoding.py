"""Latents to pixels, however little room the card has: the whole picture, then the whole picture with room made, then tiles."""

from __future__ import annotations

import gc
from collections.abc import Callable

from torch import Tensor

from ..runtime.memory import is_out_of_memory
from .tiling import TiledDecoder


class LatentDecoder:
    """``decode`` takes ``(1, C, h, w)`` latents. When the whole picture runs out of memory, ``make_room`` (if given) is asked to free the card
    and says whether it freed anything; only then, or when it freed nothing, the picture is decoded in tiles."""

    def __init__(self, decode: Callable[[Tensor], Tensor], make_room: Callable[[], bool] | None = None):
        self.decode, self.make_room = decode, make_room

    def __call__(self, latents: Tensor) -> Tensor:
        try:
            return self.decode(latents)
        except Exception as error:
            if not is_out_of_memory(error):
                raise
        gc.collect()
        if self.make_room is not None and self.make_room():
            try:
                return self.decode(latents)
            except Exception as error:
                if not is_out_of_memory(error):
                    raise
            gc.collect()
        return TiledDecoder(self.decode)(latents)
