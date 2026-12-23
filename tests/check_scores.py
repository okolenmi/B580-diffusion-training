"""Measurable adapter: image scores in the library, the map from score to adapter strength, the sources that fill a score channel, the per-image
scale of the adapter's output (equal to scaling its weights for that image), and a short run that trains with strengths and records them."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import nn

from data.concepts import Sides, matcher, terms_of
from data.ids import SAMPLE_SEP
from data.library import ImageLibrary, ImageSet
from data.score_sources import FromTable, Measured, Sidecar
from data.scores import StrengthSpec, Strengths, ranks
from data.store import DatasetStore
from engine.step.phases import PrepareInputs
from engine.step.state import StepState
from families.general.adapters.gate import TimestepGate
from families.general.adapters.layers import AdaptedLinear
from .check_data import make_images
from .check_pipeline import execute, graph
from .support import check, raises, run


def strength_checks() -> None:
    scores = {f"i{k}": float(k) for k in range(9)}  # 0..8, median 4
    strengths = Strengths(scores, StrengthSpec(), "s")
    check(strengths.middle == 4 and strengths.multiplier(4) == 0.0 and strengths.multiplier(8) == 1.0 and strengths.multiplier(0) == -1.0,
          "the median gets at_middle (0: the plain model), the ends get at_middle -/+ limit")
    check(strengths.multiplier(100) == 1.0 and strengths.multiplier(-100) == -1.0, "scores beyond the ends stay at the limit")
    check(abs(strengths.multiplier(6) - 0.5) < 1e-9 and abs(strengths.multiplier(1) + 0.75) < 1e-9, "between the middle and an end the strength is linear")
    wide = Strengths(scores, StrengthSpec(middle=2.0, limit=5.0), "s")
    check(wide.multiplier(2) == 0.0 and wide.multiplier(8) == 5.0 and wide.multiplier(0) == -5.0 and abs(wide.multiplier(5) - 2.5) < 1e-9,
          "a middle of the owner's choice, at_middle 0 and limit 5: -5 to 5 with the two sides scaled on their own")
    check(Strengths(scores, StrengthSpec(limit=-1.0), "s").multiplier(8) == -1.0, "a negative limit turns the direction round")
    check(strengths.of(f"i8{SAMPLE_SEP}0") == 1.0 and strengths.of("unknown") == 0.0, "a sample takes its image's strength, an unscored image the middle's")
    check(strengths.for_samples(["i0", f"i4{SAMPLE_SEP}1"]).tolist() == [-1.0, 0.0], "a batch gets one strength per sample, in order")
    check(strengths.covered(["i1", "x"]) == (1, 2), "coverage counts scored images")
    check(abs(strengths.idle_share(0.3) - 3 / 9) < 1e-9, "the idle share counts images whose strength is within the bound of 0 (scores 3, 4, 5 of 0..8)")
    seen = Strengths(scores, StrengthSpec(), "s", reference=[1.0, 2.0, 3.0])
    check(seen.middle == 2.0 and seen.multiplier(2) == 0.0 and seen.multiplier(8) == 1.0 and abs(seen.multiplier(1) + 0.5) < 1e-9, "pictures the model draws set the middle: their median gets 0")
    by_place = Strengths(scores, StrengthSpec(normalise="rank"), "s", reference=[2.0])
    check(abs(by_place.middle - (2 + 0.5) / 9) < 1e-9 and by_place.of("i2") < 0.01, "in rank mode the reference's place among the images is the middle")
    raises(ValueError, lambda: Strengths(scores, StrengthSpec(middle=3.0), "s", reference=[2.0]), "a given middle and a reference together are refused", "not both")
    raises(ValueError, lambda: Strengths(scores, StrengthSpec(), "s", reference=[50.0]), "a model that draws beyond the dataset's scores gets an error that says to choose again", "rise")
    skewed = {f"i{k}": v for k, v in enumerate([0.0, 0.01, 0.02, 0.03, 100.0])}
    check(Strengths(skewed, StrengthSpec(), "s").multiplier(0.03) < 0.01, "linear: one extreme value squeezes the rest next to the middle")
    by_rank = Strengths(skewed, StrengthSpec(normalise="rank"), "s")
    check(by_rank.of("i3") == 0.5 and by_rank.of("i0") == -1.0 and by_rank.of("i4") == 1.0, "rank: places, not values, set the strengths")
    check(ranks({"a": 1.0, "b": 1.0, "c": 3.0}) == {"a": 0.25, "b": 0.25, "c": 1.0}, "tied scores share their place")
    raises(ValueError, lambda: Strengths({"a": 1.0, "b": 1.0}, StrengthSpec(), "s"), "a channel with one value for every image is refused", "same score")
    raises(ValueError, lambda: Strengths(scores, StrengthSpec(middle=9.0), "s"), "a middle outside the scores is refused", "rise")
    raises(ValueError, lambda: Strengths({}, StrengthSpec(), "s"), "no scores is refused")
    raises(ValueError, lambda: StrengthSpec(limit=0.0), "a limit of 0 is refused")
    raises(ValueError, lambda: Strengths({"a": float("nan"), "b": 1.0}, StrengthSpec(), "s"), "a score that is not a number is refused")
    check(strengths.summary()["strength_max"] == 1.0 and json.dumps(strengths.summary()), "the summary a saved adapter carries is plain data")


def concept_checks() -> None:
    """A concept without a measure: two sides by caption words or sets, what stays neutral, and the loss weights that make a shared offset cancel."""
    found = matcher(["red hair", "cat"])
    check(found("1girl, Red Hair, smile") and found("a cat sits") and not found("category, concatenate") and not found("red-haired"), "words match whole, whatever the case")
    check(terms_of("a, b c,\n d ") == ["a", "b c", "d"], "terms are separated by commas and lines")
    images = ImageSet(tuple("abcdef"), {}, {}, captions={"tags": {"a": "cat, smile", "b": "dog", "c": "cat, dog", "d": "bird", "e": "cat", "f": ""}})
    labelled = Sides(["cat"], ["dog"]).label(images, "tags")
    check(labelled.scores == {"a": 1.0, "b": -1.0, "c": 0.0, "d": 0.0, "e": 1.0, "f": 0.0} and labelled.conflicts == 1, f"words give the sides; both stays neutral ({labelled.scores})")
    check(Sides(["cat"], ["dog"], rest="negative").label(images, "tags").scores["d"] == -1.0, "the rest can be the opposite")
    by_set = Sides([], [], positive_ids=["a", "d"], negative_ids=["b"]).label(images, "tags")
    check(by_set.positive == 2 and by_set.negative == 1, "sets of the library put pictures on a side too")
    raises(ValueError, lambda: Sides(rest="maybe"), "an unknown rest is refused")

    sides = {f"p{k}": 1.0 for k in range(2)} | {f"n{k}": -1.0 for k in range(6)}
    plain = Strengths(sides, StrengthSpec(middle=0.0, low=-1.0, high=1.0, limit=2.0), "c")
    check(plain.loss_weights(["p0"]) is None, "without balancing there are no loss weights")
    balanced = Strengths(sides, StrengthSpec(middle=0.0, low=-1.0, high=1.0, limit=2.0, balance=True), "c")
    weights = balanced.loss_weights(["p0", "n0", f"n1{SAMPLE_SEP}3"])
    pull = sum(float(balanced.loss_weights([k])) * balanced.of(k) for k in sides)
    check(abs(pull) < 1e-5 and weights[0] > weights[1] == weights[2], f"the weighted strengths sum to zero, the rarer side weighs more ({weights.tolist()}, pull {pull:.2g})")
    check(abs(float(sum(balanced.loss_weights([k]) for k in sides)) / len(sides) - 1) < 1e-5, "and the weights average 1, so the loss keeps its size")
    raises(ValueError, lambda: Strengths({"a": 1.0, "b": 0.5}, StrengthSpec(middle=0.0, low=-1.0, high=1.0, balance=True), "c"), "balancing without a negative side is refused", "negative")
    state = StepState(step=0, micro=0, device="cpu", batch={"x_t": torch.zeros(2, 1, 2, 2), "t": torch.zeros(2), "sigma": torch.ones(2), "target": torch.zeros(2, 1, 2, 2),
                                                           "t_frac": torch.zeros(2), "valid_mask": None, "weight": torch.tensor([1.0, 0.5]), "samples": ["p0", "n0"]})
    PrepareInputs(TimestepGate(), None, balanced).run(state)
    check(state.inputs.weight.tolist() == [float(balanced.loss_weights(["p0"])), 0.5 * float(balanced.loss_weights(["n0"]))], "the weights multiply the ones the noiser attached")


def make_set(root: Path) -> tuple[ImageLibrary, ImageSet]:
    (root / "images").mkdir()
    make_images(root / "images")
    library = ImageLibrary(root / "lib.sqlite")
    library.ingest(root / "images")
    return library, library.snapshot()


def library_checks() -> None:
    with tempfile.TemporaryDirectory() as raw:
        library, images = make_set(Path(raw))
        check(not images.scores, "a library without scores gives a set without scores")
        written = library.set_scores("quality", {images.ids[0]: 0.25, images.ids[1]: 0.75, "no-such-image": 1.0})
        check(written == 2, f"scores of unknown images are not written ({written})")
        library.set_scores("quality", {images.ids[0]: 0.5})
        snapshot = library.snapshot()
        check(snapshot.scores == {"quality": {images.ids[0]: 0.5, images.ids[1]: 0.75}}, f"a rewritten score replaces the old one ({snapshot.scores})")
        raises(ValueError, lambda: library.set_scores("Bad Name", {}), "a channel name is a lowercase word", "channel")
        library.close()
        reopened = ImageLibrary(Path(raw) / "lib.sqlite")
        check(reopened.snapshot().scores == snapshot.scores, "scores outlive the connection")
        reopened.close()


def source_checks() -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        library, images = make_set(tmp)
        library.close()
        bright, problems = Measured("brightness").read(images)
        order = sorted(images.ids, key=lambda i: Path(images.paths[i]).name)  # img0 .. img5 get a rising red channel
        values = [bright[i] for i in order]
        check(not problems and values == sorted(values) and values[0] < values[-1], f"brightness rises with the pictures' red channel ({[round(v, 3) for v in values]})")
        sharp, _ = Measured("sharpness").read(images)
        check(all(v < 1e-6 for v in sharp.values()), "flat pictures have no detail")
        raises(ValueError, lambda: Measured("beauty"), "an unknown measure is refused", "choose from")
        names = [Path(images.paths[i]).name for i in order]
        (tmp / "scores.csv").write_text("name,value\n" + f"{names[0]},0.1\n{Path(names[1]).stem},0.2\n{order[2]},0.3\nghost.png,9\n")
        table, notes = FromTable(str(tmp / "scores.csv")).read(images)
        check(table == {order[0]: 0.1, order[1]: 0.2, order[2]: 0.3} and len(notes) == 1, f"a CSV matches file names, stems and ids; a stray name is reported ({table}, {notes})")
        (tmp / "scores.json").write_text(json.dumps({names[3]: 4}))
        check(FromTable(str(tmp / "scores.json")).read(images)[0] == {order[3]: 4.0}, "a JSON object works the same")
        raises(ValueError, lambda: FromTable(str(tmp / "none.csv")).read(images), "a missing file is refused", "does not exist")
        (tmp / "images" / "img0.score.txt").write_text("7.5\n")
        (tmp / "images" / "img1.score.txt").write_text("many")
        found, notes = Sidecar(".score.txt").read(images)
        check(found == {order[0]: 7.5} and len(notes) == 1, f"a sidecar holds one number; one that is not is reported ({found}, {notes})")
        raises(ValueError, lambda: Sidecar("score.txt"), "a suffix starts with a dot", "dot")


def node_checks() -> None:
    """Image Scores writes a channel into the dataset's library and hands the set back with it; Score Strength reads it and reports what it did."""
    from graph import Environment, ExecutionContext
    from graph.settings import SettingsRegistry
    from nodes.dataset.scores import ImageScoresNode, ScoreStrengthNode

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        (tmp / "images").mkdir()
        make_images(tmp / "images")
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(tmp / "images")
        images = replace(library.snapshot(), dataset="toy")
        library.close()
        ctx = ExecutionContext(env=Environment({"datasets": store}), settings=SettingsRegistry().snapshot({"device.default": "cpu"}))
        scoring = ImageScoresNode(ctx.scoped("s", (), "ImageScoresNode"))
        out = scoring.build(dataset=images, channel="brightness", source="measure", measure="brightness")
        check(len(out["dataset"].scores["brightness"]) == 6 and "6 of 6" in out["summary"], f"the node scores every image ({out['summary']})")
        reread = store.library("toy")
        check(reread.snapshot().scores["brightness"] == out["dataset"].scores["brightness"], "the scores are in the library, not only in the handed-on set")
        reread.close()
        raises(Exception, lambda: scoring.build(dataset=replace(images, dataset=""), channel="x"), "items without a dataset are refused")
        raises(Exception, lambda: scoring.build(dataset=images, channel="x", source="file", file=""), "a file source without a file is refused")
        strength = ScoreStrengthNode(ctx.scoped("t", (), "ScoreStrengthNode"))
        made = strength.build(dataset=out["dataset"], channel="brightness", limit=5.0, at_middle=0.0)
        check(made["strengths"].spec.limit == 5.0 and "strength -5 to 5" in made["summary"], f"the strengths come out of the scores ({made['summary']})")
        partial = replace(out["dataset"], scores={"brightness": dict(list(out["dataset"].scores["brightness"].items())[:4])})
        check("no score" in strength.build(dataset=partial, channel="brightness")["summary"], "images without a score are named in the summary")
        raises(Exception, lambda: strength.build(dataset=out["dataset"], channel="missing"), "a channel that does not exist is refused")
        from nodes.dataset.scores import ConceptStrengthNode
        concept = ConceptStrengthNode(ctx.scoped("c", (), "ConceptStrengthNode"))
        tagged = replace(images, captions={"text": {k: ("sunny" if i < 2 else "dark" if i < 5 else "") for i, k in enumerate(images.ids)}})
        made = concept.build(dataset=tagged, positive="sunny", negative="dark", limit=3.0)
        check(made["summary"] == "2 positive, 3 negative, 1 neutral" and made["strengths"].of(images.ids[0]) == 3.0 and made["strengths"].of(images.ids[2]) == -3.0,
              f"the concept node puts pictures on sides by their words ({made['summary']})")
        check(concept.build(dataset=tagged, positive="sunny", rest="negative")["summary"].startswith("2 positive, 4 negative"), "the rest can be the opposite")
        raises(Exception, lambda: concept.build(dataset=tagged, positive="sunny"), "one side only is refused")
        raises(Exception, lambda: concept.build(dataset=tagged, positive="night", negative="dark"), "a side without a picture is refused")
        raises(Exception, lambda: concept.build(dataset=tagged, positive="sunny", negative="dark", positive_set="nosuch"), "a set that does not exist is refused")
        ours = out["dataset"].scores["brightness"]
        mid = sorted(ours.values())[2]
        drawn = replace(images, scores={"brightness": {"g1": mid, "g2": mid, "g3": mid}})
        from_model = strength.build(dataset=out["dataset"], channel="brightness", reference=drawn)
        check(from_model["strengths"].middle == mid and "3 reference pictures" in from_model["summary"], f"reference pictures set the middle ({from_model['summary']})")
        raises(Exception, lambda: strength.build(dataset=out["dataset"], channel="brightness", reference=images), "a reference without scores is refused")
        ends = (min(ours, key=ours.get), max(ours, key=ours.get))
        spread = {k: v if k in ends else mid for k, v in ours.items()}
        check("teach the adapter almost nothing" in strength.build(dataset=replace(images, scores={"c": spread}), channel="c")["summary"],
              "a crowd at the middle is called out")


def layer_checks() -> None:
    torch.manual_seed(0)
    gate = TimestepGate()
    layer = AdaptedLinear(nn.Linear(6, 5), rank=3, alpha=3.0, gate=gate)
    nn.init.normal_(layer.lora_B, std=0.3)
    x = torch.randn(4, 7, 6)
    base = layer.base_weight, layer.base_bias
    plain = layer(x)
    strengths = torch.tensor([1.0, 0.0, 2.5, -1.0])
    gate.set(strengths)
    scaled = layer(x)
    for k, m in enumerate(strengths.tolist()):
        twin = AdaptedLinear(nn.Linear(6, 5), rank=3, alpha=3.0)
        twin.base_weight.copy_(base[0]), twin.base_bias.copy_(base[1])
        twin.lora_A.data.copy_(layer.lora_A.data), twin.lora_B.data.copy_(layer.lora_B.data * m)
        check(torch.allclose(scaled[k], twin(x)[k], atol=1e-5), f"an image at strength {m:g} sees the weights scaled by {m:g}")
    check(torch.allclose(scaled[0], plain[0], atol=1e-6), "strength 1 is the adapter as saved")
    gate.set(None)
    check(torch.allclose(layer(x), plain), "without a gate value the adapter is unchanged")

    window = SimpleNamespace(gate=lambda t: torch.tensor([0.5, 1.0, 1.0, 0.0]))
    batch = {"x_t": torch.zeros(4, 1, 2, 2), "t": torch.zeros(4), "sigma": torch.ones(4), "target": torch.zeros(4, 1, 2, 2), "t_frac": torch.zeros(4), "valid_mask": None,
             "weight": None, "samples": ["a", "b", "c", "d"]}
    table = SimpleNamespace(for_samples=lambda samples: torch.tensor([2.0, 2.0, 0.5, 3.0]), loss_weights=lambda samples: None)
    state = StepState(step=0, micro=0, device="cpu", batch=batch)
    PrepareInputs(gate, window, table).run(state)
    check(gate.value.tolist() == [1.0, 2.0, 0.5, 0.0], f"the gate is the timestep window times the strength ({gate.value.tolist()})")
    PrepareInputs(gate, None, table).run(state)
    check(gate.value.tolist() == [2.0, 2.0, 0.5, 3.0], "without a window the strength alone is the gate")
    PrepareInputs(gate, window, None).run(state)
    check(gate.value.tolist() == [0.5, 1.0, 1.0, 0.0], "without strengths the window alone is the gate, as before")


def flow_checks() -> None:
    """The starter option wires Score Strength to the trainer; the run finishes and the saved adapter says how its strengths were set."""
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        (tmp / "images").mkdir()
        make_images(tmp / "images")
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(tmp / "images")
        images = library.snapshot()
        library.set_scores("brightness", Measured("brightness").read(images)[0])
        library.close()
        doc = graph(tmp, steps=4, save_every=2, score_channel="brightness", score_at_middle=1.0, score_limit=2.0)
        _, outcome, trace = execute(store, doc)
        check(outcome.ok, f"a run with strengths finishes ({outcome.error})")
        saved = sorted((tmp / "out").glob("toy_step*.safetensors"))
        check(bool(saved), "the run saved an adapter")
        with safe_open(str(saved[-1]), framework="pt") as handle:
            meta = json.loads((handle.metadata() or {}).get("strength", "null"))
        check(meta and meta["channel"] == "brightness" and meta["limit"] == 2.0 and meta["strength_min"] == -1.0 and meta["strength_max"] == 3.0,
              f"the adapter's header records the channel, the limit and the range of strengths ({meta})")
        plain_doc = graph(tmp, steps=2, save_every=1000)
        check("ScoreStrengthNode" in repr(doc.as_dict()) and "ScoreStrengthNode" not in repr(plain_doc.as_dict()), "only the graph made with the option has the node")
        graphed = graph(tmp, steps=2, save_every=1000, captured=True, score_channel="brightness")
        _, refused, _ = execute(store, graphed)
        check(not refused.ok and "strength" in str(refused.error), f"strengths with graph replay are refused ({refused.error})")


if __name__ == "__main__":
    run(strength_checks, library_checks, source_checks, concept_checks, node_checks, layer_checks, flow_checks)
