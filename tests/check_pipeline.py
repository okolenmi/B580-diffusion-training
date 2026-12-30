"""Acceptance: a whole training graph runs through the graph runtime on the CPU, from dataset to saved adapter.

    python -m tests.check_pipeline

The graph is the one a person builds in the editor (dataset chain, conditioner, adapter, optimizer, schedule,
trainer, checkpoint trigger, saver) with only the model weights replaced by tiny stand-ins. It proves the nodes
agree with each other and with the runtime: ports, event wiring and order, stopping, and the files that come out.
"""

from __future__ import annotations

import contextlib
import io
import math
import shutil
import tempfile
from pathlib import Path

import starters
from data.store import DatasetStore
from families.api.conditioning import SplitPrompt
from dataclasses import replace

from graph import ActionDispatcher, Edge, GraphDoc, NodeSpec
from .check_data import make_images
from .pipeline_nodes import StageSink, TinyFamily
from .running import run_document
import torch

from .support import check, run

SETTINGS = {"device.default": "cpu", "precision.denoiser": "fp32", "precision.encoders": "fp32", "precision.autocast": "off"}


def graph(tmp: Path, steps: int, captured: bool = False, **extra) -> GraphDoc:
    return starters.sdxl_lora(model="", dataset="toy", output=str(tmp / "out"), name="toy", resolution=64, batch_size=2, steps=steps,
                              lr=extra.pop("lr", 1e-3), rank=4, save_every=extra.pop("save_every", 2), settings=SETTINGS, graph=captured, **extra,
                              source=("TinyModelSource", {"file": str(tmp / "model.safetensors")}),
                              overrides={"latents": {"batch_size": 2}, "buckets": {"multiple": 1}, "batcher": {"seed": 3}})


def execute(store: DatasetStore, doc: GraphDoc, stop_after: int | None = None, family=TinyFamily, on_step=None, commands=None, services: dict | None = None):
    stop = None if not stop_after else lambda trace, stream, frame: frame.get("name") == "step_finished" and trace.steps() >= stop_after
    return run_document(doc, {"datasets": store, "families": lambda _id: family(), **(services or {})}, stop=stop, on_step=on_step, commands=commands)


def full_run():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        classes = {n.class_name for n in graph(tmp, 2, schedule="cosine").nodes}
        check("CosineLRNode" in classes and "ConstantLRNode" not in classes, "the starter can decay the learning rate (cosine) instead of holding it")
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        library.close()

        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            validation, outcome, trace = execute(store, graph(tmp, steps=4))
        check(len(printed.getvalue().strip().splitlines()) == len(graph(tmp, steps=4).nodes), "the command line reports every finished node")
        check(validation.ok, f"the graph validates ({[i.message for i in validation.errors][:2]})")
        check(outcome.ok and not outcome.stopped, f"the run finishes ({outcome.error})")
        flat = [f for st, f in trace.frames if st.startswith("node:") and "step" in f and "kind" not in f and "loss" in f]
        said = [f["status"] for st, f in trace.frames if st.startswith("node:") and "status" in f and not f["status"].startswith("Saved")]
        check(said[0].startswith("Preparing") and said[-1].startswith("Finished at step 4 of 4") and any(t.startswith("Training · step 2 of 4") for t in said),
              f"the trainer keeps its status line: preparing, training, finished ({said[:1]} ... {said[-1:]})")
        check(len(flat) == 4 and [f["step"] for f in flat] == [1, 2, 3, 4] and all(f["total"] == 4 and "loss" in f and "lr" in f for f in flat),
              f"the trainer reports one flat frame per step on its own stream, the shape the monitor boards read ({len(flat)} frames)")
        saved = sorted(p.name for p in (tmp / "out").glob("*.safetensors"))
        check(saved == ["toy_step000002.safetensors", "toy_step000004.safetensors"], f"a file every 2 steps, the last one at the end ({saved})")
        written = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors"))
        state, meta = written.state, written.header
        check(len(state) > 0 and meta.get("step") in (4, "4") and meta.get("rank") in (4, "4"),
              f"the saved file holds adapter tensors and its metadata ({len(state)} tensors, {meta})")
        check(trace.steps() == 4, f"one step event per optimizer step ({trace.steps()})")

        shutil.rmtree(tmp / "out")
        _, stopped, trace = execute(store, graph(tmp, steps=50), stop_after=3)
        check(stopped.ok and stopped.stopped, f"a stop request ends the run cleanly ({stopped.error})")
        saved = sorted(p.name for p in (tmp / "out").glob("*.safetensors"))
        check(saved == ["toy_step000002.safetensors", "toy_step000003.safetensors"], f"the stopped run still saves where it stopped ({saved})")

        shutil.rmtree(tmp / "out")
        doc = graph(tmp, steps=5, save_every=1000)
        trainer = next(n.uid for n in doc.nodes if n.class_name == "DiffusionTrainerNode")
        dispatcher = ActionDispatcher()
        _, asked, trace = execute(store, doc, commands=dispatcher, on_step=lambda n: n == 3 and dispatcher.dispatch(
            {"id": "c1", "node": trainer, "action": "save_now"}))
        saved = sorted(p.name for p in (tmp / "out").glob("*.safetensors"))
        check(asked.ok and saved == ["toy_step000003.safetensors", "toy_step000005.safetensors"],
              f"Save now during training writes a file at the step it was asked for, besides the final one ({asked.error}, {saved})")

        shutil.rmtree(tmp / "out")
        _, graphed, trace = execute(store, graph(tmp, steps=3, captured=True))
        said = [f for s, f in trace.frames if s == "graph"]
        check(graphed.ok and trace.steps() == 3 and said and "cannot capture" in said[0]["why"],
              f"a graph run on a device that cannot capture trains eagerly and says so ({graphed.error}, {said[:1]})")

        shutil.rmtree(tmp / "out")
        _, byepoch, trace = execute(store, graph(tmp, steps=0, epochs=2, save_every=1000, save_every_epoch=1))
        steps = [f["summary"]["metrics"] for s, f in trace.frames if f.get("name") == "step_finished"]
        ends = [i + 1 for i, m in enumerate(steps) if m["epoch_end"]]
        saved = sorted(int(p.stem[-6:]) for p in (tmp / "out").glob("*.safetensors"))
        check(byepoch.ok and len(ends) == 2 and len(steps) == ends[-1] and saved == ends,
              f"epochs=2 ends the run after the second epoch and Every Epoch saves at each epoch's last step ({len(steps)} steps, epoch ends {ends}, saved {saved})")

        shutil.rmtree(tmp / "out")
        _, averaged, _ = execute(store, graph(tmp, steps=4, ema="0.1"))
        saved = sorted(p.name for p in (tmp / "out").glob("*.safetensors"))
        plain = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors")).state
        mean = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004_ema0.1.safetensors")).state
        check(averaged.ok and saved == ["toy_step000002.safetensors", "toy_step000002_ema0.1.safetensors", "toy_step000004.safetensors", "toy_step000004_ema0.1.safetensors"]
              and plain.keys() == mean.keys() and any(not torch.equal(plain[k], mean[k]) for k in plain),
              f"Adapter EMA writes an averaged file beside each saved one, different from the trained weights ({averaged.error}, {saved})")

        staged = dict(stages=("2:0.3", "2@1e-3:0.5", "2@5e-4"), stage_warmup=0, resume_every=2)
        shutil.rmtree(tmp / "out")
        _, whole, _ = execute(store, graph(tmp, steps=6, **staged))
        straight = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000006.safetensors")).state
        shutil.rmtree(tmp / "out" / "resume")
        shutil.move(str(tmp / "out"), str(tmp / "straight_staged"))
        shutil.rmtree(tmp / "straight_staged")
        _, first_part, _ = execute(store, graph(tmp, steps=6, **staged), stop_after=5)
        for lora in (tmp / "out").glob("toy_step*.safetensors"):
            lora.unlink()
        _, rest, trace = execute(store, graph(tmp, steps=6, **staged))
        resumed = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000006.safetensors")).state
        check(whole.ok and first_part.stopped and rest.ok and 0 < trace.steps() < 6 and all(torch.allclose(resumed[k], straight[k], atol=1e-6) for k in straight),
              f"a staged run stopped after its second cleaning and resumed ends with the adapter of the uninterrupted run, frozen weights included ({first_part.error}, {rest.error}, {trace.steps()} steps)")
        _, other, _ = execute(store, graph(tmp, steps=6, resume_every=2, lr=2e-3))
        check(not other.ok and "different run" in str(other.error), f"a state of another run (different learning rate) is refused ({other.error})")


def muon_run() -> None:
    """The starter trains with the Muon rule, plain and fused, through the graph runner."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        library.close()
        for fused in (False, True):
            out = tmp / ("fused" if fused else "plain")
            doc = starters.sdxl_lora(model="", dataset="toy", output=str(out), name="toy", resolution=64, batch_size=2, steps=6, lr=1e-3, rank=4,
                                     save_every=100, settings=SETTINGS, optimizer="MuonNode", fused=fused,
                                     source=("TinyModelSource", {"file": str(tmp / "model.safetensors")}),
                                     overrides={"latents": {"batch_size": 2}, "buckets": {"multiple": 1}, "batcher": {"seed": 3}})
            validation, outcome, trace = execute(store, doc)
            check(validation.ok and outcome.ok, f"a run with MuonNode{' fused' if fused else ''} finishes ({outcome.error})")
            losses = [f["loss"] for st, f in trace.frames if st.startswith("node:") and "loss" in f and "kind" not in f]
            check(len(losses) == 6 and all(math.isfinite(x) for x in losses), f"its losses are finite ({losses[:3]})")
            state = TinyFamily().read_adapter(str(next(out.glob("*.safetensors")))).state
            ups = [t for k, t in state.items() if "lora_up" in k or "lora_B" in k]
            check(ups and all(torch.isfinite(t).all() for t in state.values()) and any(t.abs().sum() > 0 for t in ups),
                  "the adapter it saved is finite and its up factors have moved off zero")


def one_seed() -> None:
    """The graph's seed alone decides a run: adapter start, data order, noise and dropout, whatever the process drew before."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        library.close()

        def losses(name: str, seed: int) -> list[float]:
            doc = starters.sdxl_lora(model="", dataset="toy", output=str(tmp / name), name="toy", resolution=64, batch_size=2, steps=4, lr=1e-3, rank=4,
                                     save_every=100, settings={**SETTINGS, "seed.base": seed},
                                     source=("TinyModelSource", {"file": str(tmp / "model.safetensors")}),
                                     overrides={"latents": {"batch_size": 2}, "buckets": {"multiple": 1}, "adapter": {"dropout": 0.5}})
            _, outcome, trace = execute(store, doc)
            check(outcome.ok, f"a run with seed {seed} finishes ({outcome.error})")
            return [f["loss"] for st, f in trace.frames if st.startswith("node:") and "loss" in f and "kind" not in f]

        first = losses("first", 5)
        torch.manual_seed(999)  # a warm process has drawn from the global generator before this run
        check(losses("again", 5) == first, "the same seed gives the same losses")
        check(losses("other", 6) != first, "another seed gives another run")


def two_caption_chains() -> None:
    """With a CLIP-G channel the starter's graph trains every step on both captions: what reaches the encoders is what each was given."""
    encoded: list[str] = []

    class Heard(TinyFamily):
        @staticmethod
        def conditioning_kit(encoder):
            kit = TinyFamily.conditioning_kit(encoder)
            encode = kit.encode_text
            kit.encode_text = lambda prompts: (encoded.extend(prompts), encode(prompts))[1]
            return kit

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        ids = library.ids()
        for image_id in ids:
            library.set_caption(image_id, f"tags of {image_id}", channel="tags")
        for image_id in ids[1:]:
            library.set_caption(image_id, f"words about {image_id}", channel="desc")
        library.close()
        validation, outcome, _ = execute(store, graph(tmp, 2, caption_channel="tags", clip_g_channel="desc"), family=Heard)
        check(validation.ok and outcome.ok, f"a run with a caption channel per CLIP finishes ({outcome.error})")
        texts = [p for p in encoded if p]
        check(texts and all(isinstance(p, SplitPrompt) and p.text_for("clip_l") == "tags of " + p.text_for("clip_g").removeprefix("words about ") for p in texts),
              f"every prompt encoded gives CLIP-L the tags and CLIP-G the description of one image ({texts[:1]})")
        check(len(set(texts)) == len(ids) - 1, f"only the images captioned in both channels train ({len(set(texts))} of {len(ids)})")

        encoded.clear()
        doc = graph(tmp, 2, caption_channel="tags", clip_g_channel="desc")
        edges = tuple(e for e in doc.edges if e.to_port != "captions_clip_g")
        validation, outcome, _ = execute(store, replace(doc, edges=edges), family=Heard)
        texts = [p for p in encoded if p]
        check(validation.ok and outcome.ok and texts and all(isinstance(p, SplitPrompt) and p.text_for("clip_l") and not p.text_for("clip_g") for p in texts),
              f"an encoder with its captions input left empty reads nothing ({outcome.error})")


def memory_parts() -> None:
    """The starter with stored captions runs under a Trainer Budget: the manager gives the Caption Cache its share of it."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        library.close()

        def budgeted(doc: GraphDoc) -> GraphDoc:
            trainer = next(n.uid for n in doc.nodes if n.class_name == "DiffusionTrainerNode")
            return replace(doc, nodes=(*doc.nodes, NodeSpec("n_budget", "TrainerBudgetNode", {"ram_mb": 128}, title="budget")),
                           edges=(*doc.edges, Edge("n_budget", "budget", trainer, "slot:budget")))

        for persist, what in ((True, "a wired adaptive Caption Cache takes the whole budget"),
                              (False, "without a manager the usual cache keeps within the budget too")):
            validation, outcome, trace = execute(store, budgeted(graph(tmp, 2, persist_conditioning=persist)))
            sizes = [f["sizes_mb"] for _, f in trace.frames if "sizes_mb" in f]
            check(validation.ok and outcome.ok and sizes == [[128]], f"{what} ({[i.message for i in validation.errors][:2]} {outcome.error}, {sizes})")
            if persist:
                check(list((store.caches("toy") / "conditioning").glob("*.sqlite")), "and the encodings are kept beside the dataset")


def trainer_stages() -> None:
    """What the trainer hands out after training: the stage as a denoiser part, the adapter alone, and every adapter of the stage."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(folder)
        library.close()
        doc = graph(tmp, steps=4)
        trainer = next(n.uid for n in doc.nodes if n.class_name == "DiffusionTrainerNode")
        edges = tuple(Edge(trainer, port, "n_zzzzzz", port) for port in ("denoiser", "adapter", "adapters"))
        _, outcome, _ = execute(store, replace(doc, nodes=(*doc.nodes, NodeSpec("n_zzzzzz", "StageSink", {}, title="sink")), edges=(*doc.edges, *edges)))
        seen = StageSink.SEEN
        adapter, stage = seen["adapter"], seen["denoiser"]
        check(outcome.ok and adapter.step == 4 and adapter.header["kind"] == "lora" and adapter.header["rank"] == "4", f"the trainer hands out the adapter it trained ({outcome.error})")
        check(len(stage.merges) == 1 and stage.merges[0].weights is adapter and seen["adapters"] == list(stage.merges),
              "the stage after training is the part it started from with the trained adapter as one more change")
        saved = TinyFamily().read_adapter(str(tmp / "out" / "toy_step000004.safetensors")).state
        check(saved.keys() == adapter.state.keys() and all(torch.equal(saved[key], adapter.state[key]) for key in saved), "the adapter handed out is what the saver wrote at the same step")

        from unittest import mock

        from engine.adapter_merge import apply_merges
        family = mock.Mock()
        family.merge_adapter.return_value = mock.Mock(merged=3)
        models = mock.Mock()
        apply_merges(family, mock.Mock(), stage.merges, models)
        check(family.merge_adapter.call_args.args[1] is adapter and not models.called, "a stage's own adapter is merged from memory, no file is looked for")


def sessions_from_one_plan() -> None:
    """One adapter plan feeds several trainers: each session builds its own model, optimizer and averages, and a plan that starts from weights
    in hand builds an adapter that holds them."""
    from engine.adapter_build import AdapterBuilder
    from engine.adapter_plan import AdapterInit, AdapterPlan
    from engine.optim.algorithms import AdamW
    from engine.optim.spec import OptimizerSpec
    from engine.session import TrainingSession
    from engine.step.ema import EmaSpec
    from families.api.parts import DenoiserPart, PartKind
    from tests.pipeline_nodes import _part

    part = _part(DenoiserPart, "denoiser", "base.safetensors", "model.diffusion_model.", PartKind.DENOISER)
    builder = AdapterBuilder(TinyFamily(), "cpu", torch.float32, lambda: None, lambda _name: contextlib.nullcontext(), lambda *_: None, ValueError)
    plan = AdapterPlan(part, rank=4, alpha=4.0, compute="float32")
    spec = OptimizerSpec(AdamW((0.9, 0.999), 1e-8, 0.0))
    one, two = (TrainingSession.open(plan, builder, spec, EmaSpec((0.1,))) for _ in range(2))
    check(one.trainee is not two.trainee and one.optimizer is not two.optimizer and one.optimizer.algorithm is not two.optimizer.algorithm and one.ema is not two.ema,
          "two sessions from one plan share no model, optimizer, rule or average")
    layer_one, layer_two = (next(iter(s.trainee.adapted.layers.values())) for s in (one, two))
    with torch.no_grad():
        layer_one.lora_B.fill_(0.5)
    check(not torch.equal(layer_one.lora_B, layer_two.lora_B) and not layer_two.lora_B.any(), "training one leaves the other's adapter as it was")
    check(one.snapshot(0).header["stages"] == "base.safetensors", "a saved adapter names the file it was trained on")
    weights = one.snapshot(7)
    with torch.no_grad():
        layer_one.lora_B.zero_()
    check(weights.header["step"] == "7" and any(t.any() for t in weights.state.values()), "a snapshot is a copy: later steps do not change it")
    stage, _ = one.stage_after(7)
    check(stage.history() == "base.safetensors > trained@step000007 (step 7) x1", f"a stage after training lists what it is made of ({stage.history()})")
    again = TrainingSession.open(replace(plan, init=AdapterInit(weights=weights)), builder, spec, None)
    restored = next(iter(again.trainee.adapted.layers.values()))
    check(torch.equal(restored.lora_B, torch.full_like(restored.lora_B, 0.5)) and again.ema is None and again.trainee.info["init_adapter"]["step"] == "7",
          "a plan that starts from weights in hand builds an adapter that holds them")


if __name__ == "__main__":
    run(full_run, muon_run, one_seed, two_caption_chains, memory_parts, trainer_stages, sessions_from_one_plan)
