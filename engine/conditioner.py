"""The conditioner: what the trainer asks for text conditioning, on the device, from a cache."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext

import torch

from data.conditioning_cache import ConditioningCache, Size
from data.ids import image_of
from data.prompts import PromptTable
from engine.runtime.encoders import OnDemandKit
from families.api.conditioning import Conditioning


class Conditioner:
    """Text to conditioning, and the captions each training picture is read with (``captions``, when there are any)."""

    def __init__(self, cache: ConditioningCache, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16, *,
                 captions: PromptTable | None = None, encoders: OnDemandKit | None = None, release: bool = True,
                 identity: Callable[[], str] = str):
        self.cache, self.device, self.dtype = cache, device, dtype
        self.captions, self.encoders, self.release = captions, encoders, release
        self.identity = identity  # reads what stored encodings depend on (the encoder weights and how they run); only storing needs it
        self.extra: set[str] = set()  # prompts beyond the captions that must stay encoded (blend partners, anchors)

    def encode(self, prompts: Sequence[str], sizes: Sequence[Size] | Size | None = None) -> Conditioning:
        return self.cache.get(prompts, sizes).to(self.device, self.dtype)

    def warm(self, prompts: Sequence[str]) -> int:
        return self.cache.warm(prompts)

    @property
    def unblended(self) -> Conditioner:
        """The conditioner of the captions as they are written, for what must not see a training-time blend."""
        return self

    def require(self, samples: Sequence[str]) -> None:
        """Refuse samples that have no caption entry: training them would silently read an empty prompt."""
        if self.captions is None:
            raise ValueError("training needs captions: wire them into the Conditioner's captions inputs")
        missing = [s for s in samples if not self.captions.knows(image_of(s))]
        if missing:
            raise ValueError(f"{len(missing)} sample(s) have latents but no caption entry (first: {missing[0]}); "
                             f"the captions must come from the images the latents were made from")

    def texts(self, samples: Sequence[str], epoch: int) -> list[str]:
        """The prompts the samples are trained with in ``epoch``."""
        if self.captions is None:
            raise ValueError("there are no captions wired into the Conditioner")
        return [self.captions.prompt_at(sample, epoch) for sample in samples]

    def retain_epoch(self, epoch: int) -> set[str]:
        """Forget what ``epoch`` does not use; returns the prompts it does."""
        universe = self.captions.universe(epoch) | self.extra
        self.cache.retain(universe)
        return universe

    def precompute(self, universe: set[str]) -> None:
        """Encode all of ``universe`` in one visit of the encoders. They stay on the device for the run when the cache cannot hold it,
        since they would otherwise travel every step."""
        if self.encoders is not None:
            self.encoders.hold = not self.release or not self.cache.fits(len(universe))
        with self.encoders.session(between_steps=True) if self.encoders is not None else nullcontext():
            self.cache.warm(sorted(universe))


class BlendedConditioner(Conditioner):
    """Blends each sample's conditioning toward that of a partner prompt after the cached encode (so a random blend is
    never cached): with chance ``probability`` a sample gets a strength drawn uniformly from ``strength`` and becomes
    ``caption * (1 - s) + partner * s``. The partner is a random pick of ``partners`` (the empty prompt is ``""``).
    ``segments`` limits the blend to some parts of the conditioning (family-defined names)."""

    def __init__(self, inner: Conditioner, partners: Sequence[str], strength: tuple[float, float] = (1.0, 1.0),
                 probability: float = 1.0, segments: Sequence[str] | None = None, generator: torch.Generator | None = None):
        low, high = strength
        if not partners or not 0.0 <= low <= high <= 1.0 or not 0.0 <= probability <= 1.0:
            raise ValueError("a blend needs partners, 0 <= strength min <= max <= 1 and a probability within 0..1")
        super().__init__(inner.cache, inner.device, inner.dtype, captions=inner.captions, encoders=inner.encoders, release=inner.release,
                         identity=inner.identity)
        self.extra = inner.extra  # one set, whichever of the two is asked to precompute
        self.inner, self.partners, self.segments = inner, list(partners), segments
        self.strength, self.probability = (low, high), probability
        self.generator = generator or torch.Generator().manual_seed(0)
        inner.extra.update(self.partners)  # the encoders must be able to answer for them without loading again

    @property
    def unblended(self) -> Conditioner:
        return self.inner

    def draw(self, count: int) -> tuple[list[int], torch.Tensor]:
        """A partner index and a strength per sample; strength 0 for samples the chance skipped."""
        picks = torch.randint(0, len(self.partners), (count,), generator=self.generator).tolist()
        low, high = self.strength
        strength = low + (high - low) * torch.rand(count, generator=self.generator)
        applies = (torch.rand(count, generator=self.generator) < self.probability).float()
        return picks, strength * applies

    def encode(self, prompts: Sequence[str], sizes: Sequence[Size] | Size | None = None) -> Conditioning:
        base = super().encode(prompts, sizes)
        picks, strength = self.draw(len(prompts))
        if not strength.any():
            return base
        other = super().encode([self.partners[i] for i in picks], sizes)
        return base.blend(other, strength.to(self.device), self.segments)
