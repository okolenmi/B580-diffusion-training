# Model stages: what a wire carries

A wire carries a **stage**: a value as it is at the node that produced it, and it does not change afterwards. A model is never copied for that; a stage is a small description on top of the one before it, like a commit on its parent.

| Stage | Type | What it is |
|---|---|---|
| Load Model | `DenoiserPart` (`families/api/parts.py`) | the base file and where to find it in it; nothing loaded |
| Merge Adapter, Adapter Stack | `DenoiserPart` | the part before it with one more change: an `AdapterMerge` (a file under the loras folder and a strength) |
| Trainer `denoiser` | `DenoiserPart` | the part the run started from with the trained adapter as one more `AdapterMerge` whose `weights` are held in memory |
| Trainer `adapter` | `AdapterWeights` | what was trained, alone: the factors in a scheme's naming on the host, and the header a saved file carries; it never changes |
| Trainer `adapters` | list of `AdapterMerge` | every adapter of the stage after training in the order they apply: those the part already carried, then the trained one |

Nothing in a stage is loaded onto the card until a node that needs weights loads it (Sampler, Inject Adapter): the base is read once from its file and the changes are applied in order, so a stage costs the size of its own change (an adapter), not of a model. `AdapterWeights` compare by identity, so a loader that caches by the part's changes never mixes two snapshots.

## Nodes that run long

A node may have a `run` after its `build` (`graph/schedule.py`). The Trainer builds (data, memory, the step) and gives its live outputs; its loop is `run`, started when no other node can be built, so its observers exist first; its `model`, `denoiser`, `adapter` and `adapters` are `when="final"` ports and the nodes wired to them are built after the training ended.

## The object that trains

Inject Adapter loads the denoiser and puts the adapter on it, and gives `TrainableDenoiser`: the loaded model with its adapter, which the optimizer, the weight average and the trainer bind to at build time and which the trainer then changes in place. It is the one wire that is an object and not a stage. The trainer's `model` output is that same object after training.

Save Adapter and Training Samples take their `model` wire from it too, because they must exist before the first step and need the live adapter. That is why a wire from Inject Adapter into them means "the adapter that is being trained", not "the fresh adapter". Not built yet: giving them the live adapter without that wire (events that carry it, or a source declared by the trainer), and a Load Adapter that returns a new stage instead of loading into its input.

## Sampling Settings

`SamplingSettingsNode` holds how pictures are drawn (steps, guidance, sampler, scheduler, size, first seed) and gives `SamplingSpec` (`engine/generate/spec.py`, a recipe with no prompt). Training Samples takes it on one wire. Sampler still has its own ports for the same settings.
