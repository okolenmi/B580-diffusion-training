"""The teacher pass: a stock model sampled with guidance from prompts and seeds, every state of every path kept.

Each trajectory is ``steps + 1`` states ``x_0 .. x_N`` of one Euler path (the noise it starts from, each step's result, the clean latent), so a
(state, next state) pair is one sample of the map the student learns. Shards hold ``(trajectories, steps + 1, C, h, w)`` float16 states in the sampler's own
latent space; nothing about the student or its VAE is decided here, so the days this takes are spent once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from typing import Any

import torch

from engine.conditioner import Conditioner
from engine.generate.denoising import Denoising
from engine.generate.recipe import Recipe
from storage.digest import Digest

from .plan import TrajectoryPlan
from .shards import ShardStore

KIND = "trajectories"


def fingerprint(plan: TrajectoryPlan, template: Recipe, model: str) -> dict[str, Any]:
    """What decides every trajectory's contents: the settings, the model, which prompts in which order, the shard size. The count may grow later."""
    settings = {k: v for k, v in asdict(template).items() if k not in ("prompt", "negative", "seed", "strength")}
    return {"settings": settings, "model": model, "seed": plan.seed, "shard": plan.shard, "prompts": Digest().add_text("\x1f".join(plan.prompts)).hex(16)}


class TeacherPass:
    """Writes the shards of ``plan`` that ``store`` does not have yet. ``batch`` trajectories are drawn together; ``progress(done, total)`` counts trajectories."""

    def __init__(self, store: ShardStore, plan: TrajectoryPlan, template: Recipe, denoising: Denoising, denoiser: Any, conditioner: Conditioner, batch: int = 4,
                 progress: Callable[[int, int], None] | None = None):
        denoising.check(template, traced=True)
        self.store, self.plan, self.template, self.denoising, self.denoiser = store, plan, template, denoising, denoiser
        self.conditioner, self.batch, self.progress = conditioner, max(1, batch), progress

    def pending(self) -> list[int]:
        done = self.store.done()
        return [i for i in range(self.plan.shards) if i not in done]

    def run(self) -> int:
        """Shards written now. A stop (``InterruptedError``) loses only the shard in progress."""
        todo = self.pending()
        finished = self.plan.count - sum(len(self.plan.of_shard(i)) for i in todo)
        if self.progress:
            self.progress(finished, self.plan.count)
        for index in todo:
            self._shard(index)
            finished += len(self.plan.of_shard(index))
            if self.progress:
                self.progress(finished, self.plan.count)
        return len(todo)

    def _shard(self, index: int) -> None:
        ks = list(self.plan.of_shard(index))
        states, sigmas = [], []
        for start in range(0, len(ks), self.batch):
            one, sigmas = self._draw(ks[start:start + self.batch])
            states.append(one)
        entries = [self.plan.trajectory(k) for k in ks]
        self.store.write(index, {"states": torch.cat(states)}, {"first": ks[0], "prompts": [p for p, _ in entries], "seeds": [s for _, s in entries], "sigmas": sigmas})

    def _draw(self, ks: list[int]) -> tuple[torch.Tensor, list[float]]:
        entries = [self.plan.trajectory(k) for k in ks]
        recipes = tuple(replace(self.template, prompt=prompt, negative="", seed=seed) for prompt, seed in entries)
        size = (self.template.height, self.template.width)
        positive = self.conditioner.encode([r.prompt for r in recipes], size)
        negative = self.conditioner.encode([""] * len(recipes), size)
        path: list[torch.Tensor] = []
        sigmas: list[float] = []

        def record(_index: int, state: torch.Tensor, sigma: float) -> None:
            path.append(state.detach().to("cpu", torch.float16))
            sigmas.append(sigma)

        self.denoising.run(self.denoiser, positive, negative, recipes, trace=record)
        return torch.stack(path, dim=1), sigmas
