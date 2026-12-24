"""The training loop the research trainers share."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from engine.savable import write
from graph import Inputs
from hardware.accelerator import Accelerator
from hardware.errors import is_out_of_memory
from nodes.base import EngineNode
from research.hex.grid_trainer import GridTrainer


class GridTrainingNode(EngineNode, base=True):
    """A node that trains a research network on a grid. It declares ``steps`` and ``autosave_every`` among its inputs and builds its own
    ``GridTrainer``; the loop, the explanation of a full card, the autosave and the speed it reports are the same for every one."""

    CATEGORY = "Research"
    RESEARCH = True

    def train(self, trainer: GridTrainer, inp: Inputs, directory: Path, extra: dict, *, running: str, advice: str,
              report: Callable[[int, Any, bool, str], None]) -> None:
        """``inp.steps`` steps, or until the run is cancelled. ``running`` and ``advice`` say what was running and what to lower when the
        card is full. ``report(step, loss, last, speed)`` follows every step."""
        memory = Accelerator(str(trainer.device))
        memory.reset_peak()
        warmed = 0.0
        with self.context.task("Training", total=inp.steps) as task:
            for step in range(1, inp.steps + 1):
                if self.context.should_cancel():
                    break
                try:
                    loss = trainer.step()
                except Exception as error:  # noqa: BLE001 - only an out-of-memory is explained
                    if not is_out_of_memory(error):
                        raise
                    raise RuntimeError(f"out of memory in step {step} ({running}): {advice}; the card said: {error}") from error
                warmed = warmed or time.time()  # the first step also pays for a compiler and the card's first kernels: speed counts those after it
                task.update(step)
                if inp.autosave_every and step % inp.autosave_every == 0:
                    write(trainer.export(extra), directory, "autosave", overwrite=True, labelled=False)
                speed = f"{(step - 1) / max(time.time() - warmed, 1e-9):.2f} it/s  peak {(memory.peak_mb() or 0) / 1024:.1f} GB"
                report(step, loss, step == inp.steps, speed)
