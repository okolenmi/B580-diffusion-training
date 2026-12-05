"""The live state of one training run: the model that trains, its optimizer and weight averages. A resource: the Trainer owns it and
is the only one that changes it; the nodes that watch a run (savers, samples, resume) read it and take copies."""

from __future__ import annotations

from typing import Any

from families.api.parts import AdapterWeights

from .adapter_build import AdapterBuilder
from .adapter_plan import AdapterPlan
from .handles import TrainableDenoiser
from .optim.handle import Optimizer
from .optim.spec import OptimizerSpec
from .step.ema import EmaSpec, PowerEma
from .step.resume import ResumeCheckpoint


class TrainingSession:
    RESOURCE = True

    def __init__(self, plan: AdapterPlan, trainee: TrainableDenoiser, optimizer: Optimizer, ema: PowerEma | None):
        self.plan, self.trainee, self.optimizer, self.ema = plan, trainee, optimizer, ema

    @classmethod
    def open(cls, plan: AdapterPlan, builder: AdapterBuilder, optimizer: OptimizerSpec, ema: EmaSpec | None) -> TrainingSession:
        trainee = builder.build(plan)
        return cls(plan, trainee, optimizer.build(trainee.param_groups()), ema.build(trainee.adapted.trainable_parameters()) if ema else None)

    @property
    def family(self) -> Any:
        return self.trainee.family

    def after_step(self, step: int) -> None:
        if self.ema is not None:
            self.ema.update(step)

    def snapshot(self, step: int) -> AdapterWeights:
        """The adapter as it is now, copied to the host: a stage that stays valid while training goes on."""
        return self.trainee.adapter_weights(step)

    def stage_after(self, step: int) -> tuple[Any, AdapterWeights]:
        return self.trainee.stage_after(step)

    def resume_state(self) -> ResumeCheckpoint:
        return ResumeCheckpoint(self.trainee.adapted, self.optimizer, self.ema)
