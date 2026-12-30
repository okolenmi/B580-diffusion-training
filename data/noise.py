"""Turning clean latents into a training sample: draw timesteps and noise, let the family's objective
build the network input and the regression target."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .ladder import RandomExtra, RegionLadder

from families.api.objective import Objective


@dataclass(frozen=True)
class TimestepPolicy:
    """Where timesteps come from. ``values`` (if given) overrides the distribution: a fixed list to choose from."""

    mode: str = "uniform"
    low: float | None = None
    high: float | None = None
    values: tuple[float, ...] = ()
    regions: int = 1  # timesteps per image in one step (see ``Noiser``)
    perturb: tuple[float, ...] = ()  # extra noise in the network input only, by region (the list repeats when there are more regions)
    layout: str = "even"  # "even": equally spaced around the range from a random phase; "strata": one random draw in each equal part of it


REDRAWS = 32  # tries to land a free draw inside a narrow window before the rest are drawn straight from it


@dataclass(frozen=True)
class NoiseWindows:
    """Lets every image train on its own part of the noise scale (its "range", clean fractions: 0 pure noise, 1 clean).

    ``soft`` widens each window by that much of the scale on both sides (never past the ends) and fades the loss of
    samples drawn in the widened part from 1 at the window's edge to 0 at its end, so detail the image is bad at is
    not cut off at a hard line. 0 = hard edges."""

    soft: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.soft <= 0.5:
            raise ValueError("the soft edge must be between 0 and 0.5 of the noise scale")

    @staticmethod
    def bounds(ranges: Sequence[tuple[float, float] | None]) -> Tensor:
        """(n, 2) windows as fractions of the Noiser's range, 0 = its clean end; an image without a range gets all of it."""
        return torch.tensor([[0.0, 1.0] if r is None else [1.0 - r[1], 1.0 - r[0]] for r in ranges])

    def widened(self, hard: Tensor) -> Tensor:
        return torch.stack([(hard[:, 0] - self.soft).clamp(min=0.0), (hard[:, 1] + self.soft).clamp(max=1.0)], dim=1)

    @staticmethod
    def weights(t_frac: Tensor, hard: Tensor, wide: Tensor) -> Tensor:
        """1 inside the window, a smoothstep down to 0 at the widened edge."""
        def ramp(distance: Tensor, length: Tensor) -> Tensor:
            u = (1.0 - distance / length.clamp(min=1e-12)).clamp(0.0, 1.0)
            return u * u * (3.0 - 2.0 * u)

        below = torch.where(t_frac < hard[:, 0], ramp(hard[:, 0] - t_frac, hard[:, 0] - wide[:, 0]), torch.ones_like(t_frac))
        above = torch.where(t_frac > hard[:, 1], ramp(t_frac - hard[:, 1], wide[:, 1] - hard[:, 1]), torch.ones_like(t_frac))
        return torch.minimum(below, above)


class Noiser:
    def __init__(self, objective: Objective, policy: TimestepPolicy | None = None, balance=None, ladder: RegionLadder | None = None,
                 windows: NoiseWindows | None = None, extra: RandomExtra | None = None):
        policy = policy or TimestepPolicy()
        if policy.mode not in objective.timestep_modes:
            raise ValueError(f"timestep mode {policy.mode!r} is not offered by this objective; "
                             f"choose from {tuple(objective.timestep_modes)}")
        low, high = objective.t_range
        self._integer = isinstance(low, int)
        cast = int if self._integer else float
        self.low = low if policy.low is None else cast(policy.low)
        self.high = high if policy.high is None else cast(policy.high)
        if not low <= self.low <= self.high <= high:
            raise ValueError(f"timestep range [{self.low}, {self.high}] must lie inside [{low}, {high}]")
        bad = [v for v in policy.values if not low <= v <= high]
        if bad:
            raise ValueError(f"timestep values {bad} lie outside [{low}, {high}]")
        if any(v < 0 for v in policy.perturb):
            raise ValueError("input perturbation strengths must not be negative")
        if policy.regions < 1 or policy.layout not in ("even", "strata"):
            raise ValueError("regions must be at least 1 and the layout 'even' or 'strata'")
        self.regions = policy.regions
        self._rules = [rule for rule in (ladder, extra) if rule is not None]  # more regions in some batches
        self.max_regions = self.regions
        for rule in self._rules:
            self.max_regions = rule.peak(self.max_regions)
        self.objective, self.policy, self.balance = objective, policy, balance  # balance: steers the draw towards lagging thirds
        self.windows = windows  # without it the images' ranges are ignored

    def regions_at(self, batch: int, seed: int = 0) -> int:
        """Regions of the ``batch``-th batch of the run."""
        regions = self.regions
        for rule in self._rules:
            regions = rule.at(batch, regions, seed)
        return regions

    def t_at(self, fraction: Tensor) -> Tensor:
        """Timesteps at the given fractions of this noiser's range (rounded when the objective counts in integers)."""
        t = self.low + fraction * (self.high - self.low)
        return t.round().long() if self._integer else t.float()

    def spread(self, n: int, generator: torch.Generator, regions: int | None = None) -> Tensor:
        """Fractions of the range for ``n`` samples laid out region by region (``n / regions`` images, each repeated once per
        region): every image gets one fraction per region. "even": ``1 / regions`` apart around the range from a random common
        phase, so one step covers the range evenly instead of one random spot. "strata": region r is always the r-th equal part
        of the range, so a region means the same part of the range in every step."""
        regions = regions or self.regions
        images = n // regions
        draw = torch.rand(images, generator=generator)
        if self.policy.layout == "strata":
            return torch.cat([(draw + r) / regions for r in range(regions)])
        return torch.cat([(draw + r / regions) % 1.0 for r in range(regions)])

    def _steered(self) -> bool:
        """Whether the balance is biasing which timesteps are drawn (a balance that only weights the loss leaves the draw alone)."""
        return self.balance is not None and self.balance.third_probabilities() is not None

    def _fraction(self, t: Tensor) -> Tensor:
        return (t.float() - self.low) / max(float(self.high - self.low), 1e-12)

    def _free(self, n: int, generator: torch.Generator) -> Tensor:
        """``n`` timesteps from the policy's own distribution, with no region layout."""
        if self.policy.values:
            pick = torch.randint(0, len(self.policy.values), (n,), generator=generator)
            t = torch.tensor(self.policy.values)[pick]
            return t.round().long() if self._integer else t.float()
        if self.balance is not None and (shares := self.balance.third_probabilities()) is not None:
            third = torch.multinomial(torch.tensor(shares), n, replacement=True, generator=generator)
            return self.t_at((third + torch.rand(n, generator=generator)) / 3)
        return self.objective.sample_t(n, self.policy.mode, self.low, self.high, generator)

    def _confined(self, n: int, generator: torch.Generator, wide: Tensor) -> Tensor:
        """Free draws kept inside each sample's window: the ones outside are drawn again, so the distribution keeps its shape
        within the window. A window the distribution rarely reaches gets uniform draws after ``REDRAWS`` tries."""
        t = self._free(n, generator)
        for _ in range(REDRAWS):
            frac = self._fraction(t)
            out = (frac < wide[:, 0]) | (frac > wide[:, 1])
            if not out.any():
                return t
            t = torch.where(out, self._free(n, generator), t)
        frac = self._fraction(t)
        out = (frac < wide[:, 0]) | (frac > wide[:, 1])
        if out.any():
            own = self.t_at(wide[:, 0] + torch.rand(n, generator=generator) * (wide[:, 1] - wide[:, 0]))
            t = torch.where(out, own, t)
        return t

    def __call__(self, x0: Tensor, generator: torch.Generator, regions: int | None = None,
                 ranges: Sequence[tuple[float, float] | None] | None = None) -> dict[str, Tensor]:
        """``x_t`` (network input), ``t``, ``target``, ``sigma`` and ``t_frac`` (t as a fraction of the objective's range).

        With ``regions`` above 1 a batch is ``regions`` copies of its images laid out region by region (the batcher makes the
        copies); ``region`` tells which one each sample belongs to. A batch that cannot be split that way is drawn as usual.
        ``ranges`` (one per sample, None = the whole scale) take effect with ``windows``; with a soft edge the batch also
        carries ``weight``, the loss multiplier of every sample."""
        n = x0.shape[0]
        regions = regions or self.regions
        regional = regions > 1 and n % regions == 0 and not self.policy.values and not self._steered()
        region = torch.arange(regions).repeat_interleave(n // regions) if regional else torch.zeros(n, dtype=torch.long)
        hard = wide = None
        if self.windows is not None:
            hard = self.windows.bounds(ranges or [None] * n)
            wide = self.windows.widened(hard)
        ranged = hard is not None and bool(((hard[:, 0] > 0) | (hard[:, 1] < 1)).any())
        if regional:
            fraction = self.spread(n, generator, regions)
            if ranged:  # each image's copies spread over its own window
                fraction = wide[:, 0] + fraction * (wide[:, 1] - wide[:, 0])
            t = self.t_at(fraction)
        else:
            t = self._confined(n, generator, wide) if ranged else self._free(n, generator)
        noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
        x_t, target, sigma = self.objective.noisy(x0, noise, t)
        if self.policy.perturb and any(self.policy.perturb):
            strength = torch.tensor(self.policy.perturb, dtype=x0.dtype)[region % len(self.policy.perturb)].view(-1, 1, 1, 1)
            x_t = self.objective.noisy(x0, noise + strength * torch.randn(x0.shape, generator=generator, dtype=x0.dtype), t)[0]
        t_frac = self._fraction(t)
        batch = {"x_t": x_t, "t": t, "target": target, "sigma": sigma, "t_frac": t_frac, "region": region}
        if self.windows is not None and self.windows.soft > 0:
            batch["weight"] = self.windows.weights(t_frac, hard, wide) if ranged else torch.ones(n)
        return batch
