"""Put an adapter back to how it entered the run after a warmup that only looked for directions.

A high-rate warmup moves the weights; the optimizer's moments remember which levers moved the loss. This class keeps a copy
of the adapter's starting factors and, at the chosen step, copies them back while leaving the moments as they are (or clearing
them), then restarts any weight average from the restored weights. The rest of the run starts from scratch, pushed by those
directions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from storage.tensors import host_copy

from .part import RunContext, RunPart


class WarmupRestart(RunPart):
    """The adapter of ``layers`` is copied at ``arm`` and put back at ``at``, the step the schedule's warmup ends at.

    ``at`` counts optimizer steps the way the trainer does (0 is the first step), so a warmup of N steps gives ``at = N``: the N
    warmup updates are the scout, and the first step after them starts from the copy. ``at`` arrives in ``arm``, because only
    the warmup knows where it ends. ``moments`` clears
    the optimizer's moments and its per-stack counts too; off keeps them, which is the point. A resumed run must start
    after ``at``: a checkpoint taken at or before the restart does not hold the starting factors.
    """

    SUMMARY_KEY = "warmup_restart"

    def __init__(self, layers: Mapping[str, Any], optimizer, ema=None, *, moments: bool = False):
        self.layers, self.optimizer, self.ema = dict(layers), optimizer, ema
        self.at, self.moments = 0, moments
        self._saved: dict[str, dict[str, Tensor]] | None = None
        self.summary: dict[str, Any] = {}

    def arm(self, start: int, at: int, total: int | None = None) -> None:
        """Take the copy before the first update (``start`` 0), or accept a resumed run that is already past the restart.
        ``at`` is the step the warmup ends at; ``total`` (the run's steps) lets a restart due at or after the end skip the copy: it would never be applied."""
        if at < 0:
            raise ValueError(f"the restart step must not be negative, got {at}")
        self.at = at
        if not self.at or start > self.at or (total is not None and self.at >= total):
            return
        if start:
            raise ValueError(
                f"this run restarts the adapter at step {self.at}, but it resumes at step {start}: a checkpoint at or before "
                f"the restart does not hold the starting factors. Resume after step {self.at}, or start over")
        self._saved = {
            path: {name: host_copy(value) for name, value in layer.adapter_state().items()}
            for path, layer in self.layers.items()
        }

    def begin(self, context: RunContext) -> None:
        self.arm(context.start, context.warmup_steps, context.steps)

    def before_step(self, step: int, context: RunContext) -> None:
        if self.due(step):
            with context.task("Warmup restart"):
                self.run()
            context.say(self.describe())

    def due(self, step: int) -> bool:
        return self._saved is not None and step == self.at

    def run(self) -> dict[str, Any]:
        """Put the factors back; keep the moments unless ``moments``; restart the weight average from the restored weights."""
        if self._saved is None:
            raise RuntimeError("the warmup restart has no starting factors: arm() it before the first step")
        with torch.no_grad():
            for path, state in self._saved.items():
                self.layers[path].load_adapter_state(state)
        if self.optimizer is not None:
            self.optimizer.discard_grads()
            if self.moments:
                self.optimizer.reset_states()
        if self.ema is not None:
            self.ema.restart()
        restored = sum(tensor.numel() for state in self._saved.values() for tensor in state.values())
        self._saved = None
        self.summary = {"at": self.at, "parameters": restored, "moments": "cleared" if self.moments else "kept",
                        "ema": "restarted" if self.ema is not None else "none"}
        return self.summary

    def describe(self) -> str:
        s = self.summary
        return (f"warmup restart before step {s['at']}: {s['parameters']} adapter weights put back to how the run started; "
                f"optimizer moments {s['moments']}, weight average {s['ema']}")
