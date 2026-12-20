"""Teacher Trajectories: a model sampled with guidance, every state of every path kept (the first half of distillation data)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from data.library import CHANNELS
from engine.conditioner import Conditioner
from engine.generate.denoising import Denoising
from engine.generate.spec import SamplingSpec
from families.api.parts import DenoiserPart
from graph import DisplayModule, Inputs, Port
from nodes.base import EngineNode
from nodes.dataset.handles import ImageSet
from nodes.generate.shelf_access import borrow_denoiser
from research.distill.plan import TrajectoryPlan
from research.distill.shards import FolderMismatch, ShardStore
from research.distill.teacher import KIND, TeacherPass, fingerprint


class TeacherTrajectoriesNode(EngineNode):
    """Draws pictures with the teacher exactly as a Sampler would (Euler, guidance, the settings' size and steps) and writes every state of every path: the noise it starts
    from, the result of each step, the clean latent. Each prompt is a caption of the dataset and each trajectory has a seed of its own, so the paths differ in what is drawn,
    not in which pictures a student was shown. States are the sampler's own latents, float16, in shards of ``shard`` trajectories written whole: a stop or a power cut loses
    the shard in progress, and running the node again with the same settings and folder carries on with the missing ones (settings that differ are refused; the count may grow).
    A trajectory of 20 steps at 512 px is about 0.7 MB."""

    DISPLAY_NAME = "Teacher Trajectories"
    CATEGORY = "Research"
    RESEARCH = True
    READS_SETTINGS = ("device.default", "precision.denoiser")
    INPUTS = {
        "denoiser": Port("denoiser", DenoiserPart, doc="The teacher, from Load Model (optionally through Adapter Stack or Merge Adapter)."),
        "conditioner": Port("conditioner", Conditioner, doc="Encodes the prompts; the empty prompt is the negative one."),
        "sampling": Port("sampling", SamplingSpec, doc="From Sampling Settings: Euler (a path of one map), steps, guidance, size and the first seed (trajectory k uses seed + k)."),
        "dataset": Port("dataset", ImageSet, doc="Its captions are the prompts (each caption once, in a fixed shuffle, round after round)."),
        "channel": Port("channel", str, required=False, default="text", choices=CHANNELS),
        "trajectories": Port("trajectories", int, required=False, default=5000, minimum=1, doc="How many paths in all. Raising it later adds shards to the same folder."),
        "shard": Port("shard", int, required=False, default=32, minimum=1, doc="Trajectories per file: what a stop or a power cut can lose."),
        "batch": Port("batch", int, required=False, default=4, minimum=1, maximum=16, doc="Paths drawn at once."),
        "directory": Port("directory", str, required=False, default="output/distill/trajectories"),
    }
    OUTPUTS = {"folder": Port("folder", str, doc="The folder of shards, for Hex Views.")}
    MODULES = (DisplayModule("status", "line", "Run", value_key="status", group="overview", doc="Trajectories done of the plan, and what was written."),)

    def make(self, inp: Inputs) -> dict[str, Any]:
        part: DenoiserPart = inp.denoiser
        family = self.family(part.family_id)
        template = inp.sampling.template
        denoising = Denoising(family, self.device, self.context.should_cancel)
        try:
            denoising.check(template, traced=True)
        except ValueError as error:
            raise self.error(str(error)) from error
        multiple = family.latent_spec.pixel_multiple
        if template.width % multiple or template.height % multiple:
            raise self.error(f"the size {template.width}x{template.height} must be a multiple of {multiple} for this model")
        captions = list(dict.fromkeys(c for c in (inp.dataset.caption(i, inp.channel).strip() for i in inp.dataset.ids) if c))
        if not captions:
            raise self.error(f"channel {inp.channel!r} has no caption in the dataset, so there are no prompts")
        plan = TrajectoryPlan(tuple(captions), inp.trajectories, template.seed, inp.shard)
        model = f"{Path(part.source.path).name}+{','.join(f'{m.file}@{m.strength:g}' for m in part.merges)}"
        try:
            store = ShardStore(inp.directory, KIND, fingerprint(plan, template, model)).open({"states": template.steps + 1, "prompts": len(captions)})
        except FolderMismatch as error:
            raise self.error(str(error)) from error
        shelf, key, denoiser = borrow_denoiser(self, part)
        try:
            with self.context.task("Teacher trajectories", total=plan.count) as task:
                def progress(done: int, total: int) -> None:
                    task.update(done)
                    self.context.report(f"node:{self.uid}", {"step": done, "total": total, "status": f"{done}/{total} trajectories, {len(store.done())} of {plan.shards} shards in {inp.directory}"})

                TeacherPass(store, plan, template, denoising, denoiser, inp.conditioner, inp.batch, progress).run()
        finally:
            shelf.done(key, denoiser)
            del denoiser
        return {"folder": str(inp.directory)}
