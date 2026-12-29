"""A part of a training run besides the step itself, and what the trainer lets it do."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar


@dataclass(frozen=True)
class RunContext:
    """What the trainer offers its parts while a run is going."""

    start: int  # the step the run begins at (above 0 when resumed)
    steps: int
    warmup_steps: int
    optimizer: Any
    next_batch: Callable[[], dict]
    gradient_pass: Callable[[dict], float]  # forward and backward of one batch, gradients added to the adapter's; no update
    task: Callable[[str], AbstractContextManager]
    after_side_passes: Callable[[str], None]
    say: Callable[[str], None]

    def side_passes(self, title: str, why: str, work: Callable[[Callable, Callable, Callable], dict]) -> dict:
        """Run ``work(next_batch, gradient_pass, zero_grad)`` outside the steps, then give back what those passes left in memory."""
        with self.task(title):
            result = work(self.next_batch, self.gradient_pass, self.optimizer.zero_grad)
        self.after_side_passes(why)
        return result


class RunPart:
    """An optional part of a run. The trainer calls every part at the same points; a part overrides the ones it takes part in."""

    NEEDS_PLAIN_OPTIMIZER: ClassVar[bool] = False  # it reads or changes gradients or weights outside the optimizer's own step
    NEEDS_EAGER_STEP: ClassVar[bool] = False  # it cannot be replayed as a captured graph
    REASON: ClassVar[str] = ""  # why it needs them, for the refusal
    SUMMARY_KEY: ClassVar[str] = ""
    summary: Mapping[str, Any] = MappingProxyType({})  # what the part did, recorded with the trained model under SUMMARY_KEY

    def refuse_unless_possible(self, *, fused: bool, graph: bool) -> None:
        if not (self.NEEDS_PLAIN_OPTIMIZER and fused or self.NEEDS_EAGER_STEP and graph):
            return
        needs = "the plain optimizer (not fused) and no graph replay" if self.NEEDS_PLAIN_OPTIMIZER else "no graph replay"
        raise ValueError(f"{self.REASON}: it needs {needs}")

    def begin(self, context: RunContext) -> None:
        """Once, after the memory probe and before the first step."""

    def before_step(self, step: int, context: RunContext) -> None: ...

    def fetched(self, batches: Sequence[dict]) -> None:
        """The batches of a step, before its update."""

    def measured(self, samples: Sequence[str], losses, places) -> None:
        """One batch of a step after its passes: its samples, each one's plain loss and its place in the timestep range."""

    def after_update(self) -> None: ...

    def end(self, context: RunContext) -> None:
        """After the last step of a run that was not stopped."""

    def report(self, step: int, metrics: Mapping[str, Any]) -> Mapping[str, float]:
        """The part's numbers for the step that just ran; ``metrics`` holds what is known so far."""
        del step, metrics  # the default needs none of them
        return {}
