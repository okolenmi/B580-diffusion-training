# Model stages: what a wire carries

A wire carries one of two things. A **value** is a stage: as it is at the node that produced it, and it never changes afterwards. A model is never copied for that; a stage is a small description on top of the one before it, like a commit on its parent. A **resource** is a live object with one owner that changes it; others only look at it and take copies. The only resource is the Trainer's `TrainingSession`. So a wire from Load Model, Merge Adapter, Inject Adapter or an optimizer always means "that stage, fresh".

| Stage | Type | What it is |
|---|---|---|
| Load Model | `DenoiserPart` (`families/api/parts.py`) | the base file and where to find it in it; nothing loaded |
| Merge Adapter, Adapter Stack | `DenoiserPart` | the part before it with one more change: an `AdapterMerge` (a file under the loras folder and a strength) |
| Inject Adapter | `AdapterPlan` (`engine/adapter_plan.py`) | the part, and every choice that shapes the adapter (kind, rank, targets, quantization, checkpointing, gate, where to start from); nothing loaded |
| Load Adapter | `AdapterPlan` | the plan before it, starting from an adapter file or from `AdapterWeights` instead of a fresh one |
| Optimizers, Adapter EMA | `OptimizerSpec` (`engine/optim/spec.py`), `EmaSpec` | the update rule and its execution; which averages to keep |
| Resume Point | `ResumePoint` | the newest whole saved state and where states are written |
| Trainer `model` | `AdapterPlan` | the plan again, starting from what was trained: another Trainer continues it |
| Trainer `denoiser` | `DenoiserPart` | the part the run started from with the trained adapter as one more `AdapterMerge` whose `weights` are held in memory |
| Trainer `adapter` | `AdapterWeights` | what was trained, alone: the factors in a scheme's naming on the host, and the header a saved file carries; it never changes |
| Trainer `adapters` | list of `AdapterMerge` | every adapter of the stage after training in the order they apply: those the part already carried, then the trained one |

Nothing in a stage is loaded onto the card until a node that needs weights loads it (Sampler, Trainer): the base is read once from its file and the changes are applied in order, so a stage costs the size of its own change (an adapter), not of a model. `AdapterWeights` compare by identity, so a loader that caches by the part's changes never mixes two snapshots.

## Nodes that run long

A node may have a `run` after its `build` (`graph/schedule.py`). The Trainer builds (its own model from the plan, the optimizer, data, memory, the step) and gives its live output, the `session`; its loop is `run`, started when no other node can be built, so its observers exist first; its `model`, `denoiser`, `adapter` and `adapters` are `when="final"` ports and the nodes wired to them are built after the training ended. A node that needs both the session and a final output of the same Trainer is refused (a cycle).

## The session

`TrainingSession` (`engine/session.py`) is what exists while a run lives: the model that trains (a `TrainableDenoiser`, built by `AdapterBuilder` from the plan), the optimizer built from the spec, the weight averages built from the `EmaSpec`. The Trainer owns it and is the only one that changes it. The nodes that watch a run wire from its `session` output:

- Save Adapter writes the adapter as it is at a checkpoint (and one file per average); Training Samples draws with it; Resume Saver writes the training state and puts a saved one back when the run opens (`RunOpening`, before the trainer touches the model).
- A plan can feed any number of Trainers; each builds its own session, so two trainings from one Inject Adapter are two independent adapters. Wiring Load Adapter between the plan and a Trainer changes where that one starts, nothing else.
- `snapshot(step)` copies the adapter to the host as `AdapterWeights`; that copy is a stage that stays valid while training goes on.

The weight averages are kept by the session, updated before each step event, so no wire carries them.

## Sampling Settings

`SamplingSettingsNode` holds how pictures are drawn (steps, guidance, sampler, scheduler, size, first seed) and gives `SamplingSpec` (`engine/generate/spec.py`, a recipe with no prompt). Training Samples takes it on one wire. Sampler still has its own ports for the same settings.

## Not built

Parent and change fields on every stage and a run record that lists them; the Sampler taking stages and `SamplingSpec`; the editor showing value or resource and building or running on the canvas.
