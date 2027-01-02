"""ONNX taggers: the image preparation a tagger expects, how scores become tags (threshold, per-tag limits, categories, order), and a run
through a real onnxruntime session on a tiny stand-in model. Needs the ``onnx`` package to build the stand-in; without it that part is skipped."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from data.captioning import caption_images
from data.library import ImageLibrary
from data.taggers import TagPolicy, TagPreprocessor, TagVocabulary, parse_names, parse_strict, spoken, TaggerCaptioner
from .support import check, raises, run

NAMES = ["1girl", "solo", "looking_at_viewer", "red_theme", "blue_theme"]
CATEGORIES = [0, 0, 0, 0, 9]  # the last is a rating


SPEC = {"stages": [{"type": "resize", "size": [448, 448], "interpolation": "bilinear", "antialias": None, "max_size": None},
        {"type": "to_tensor"}, {"type": "normalize", "mean": [0.5] * 3, "std": [0.5] * 3}]}


def preprocessing():
    """A wide image keeps its shape on a white square; values are -1..1 and the channels are BGR."""
    pixels = TagPreprocessor.kagami(448)(Image.new("RGB", (100, 50), (255, 0, 0)))
    check(pixels.shape == (3, 448, 448) and pixels.dtype == np.float32 and pixels.flags["C_CONTIGUOUS"], "one float32 CHW image")
    check(np.allclose(pixels[:, 0, 0], 1.0) and np.allclose(pixels[:, 447, 447], 1.0), "the border is white (1.0 in every channel)")
    check(np.allclose(pixels[:, 224, 224], [-1.0, -1.0, 1.0]), "red lands in the last channel: B, G, R order")
    check(np.allclose(pixels[:, 100, 224], 1.0) and np.allclose(pixels[:, 340, 224], 1.0) and np.allclose(pixels[2, 150, 224], 1.0) and pixels[0, 150, 224] == -1.0,
          "the picture is centred: white above and below a 448 x 224 band")
    wd = TagPreprocessor.wd(448)(Image.new("RGB", (100, 50), (255, 0, 0)))
    check(wd.shape == (448, 448, 3) and wd.dtype == np.float32 and wd.flags["C_CONTIGUOUS"], "channels last: one float32 HWC image")
    check(np.allclose(wd[0, 0], 255.0) and np.allclose(wd[224, 224], [0.0, 0.0, 255.0]), "values stay 0..255, white border, red in the last channel (BGR)")
    shaped = lambda shape: (TagPreprocessor.for_input(shape).channels_last, TagPreprocessor.for_input(shape).size)
    check(shaped([None, 448, 448, 3]) == (True, 448) and shaped([1, 3, 384, 384]) == (False, 384) and shaped(["batch", 3, "h", "w"]) == (False, 448),
          "the model's input shape picks WD (channels last, 0..255) or Kagami (channels first, -1..1) and the size")
    with tempfile.TemporaryDirectory() as raw:
        path = Path(raw) / "preprocess.json"
        path.write_text(json.dumps(SPEC))
        fromfile = TagPreprocessor.from_file(path)
        picture = fromfile(Image.new("RGB", (100, 50), (255, 0, 0)))
        check(picture.shape == (3, 448, 448) and np.allclose(picture[:, 0, 0], [1.0, -1.0, -1.0]) and np.allclose(picture[:, -1, -1], [1.0, -1.0, -1.0]),
              "a preprocess.json model gets the picture stretched over the square (no white border), RGB, -1..1")
        for bad, why in ((SPEC["stages"] + [{"type": "center_crop", "size": 448}], "a stage that is not supported"),
                         ([{**SPEC["stages"][0], "size": [448, 224]}] + SPEC["stages"][1:], "a resize to a non-square")):
            path.write_text(json.dumps({"stages": bad}))
            raises(ValueError, lambda: TagPreprocessor.from_file(path), f"{why} is refused")
    camie = TagPreprocessor.camie()(Image.new("RGB", (100, 50), (255, 0, 0)))
    check(camie.shape == (3, 512, 512) and np.allclose(camie[:, 0, 0], (np.array([124, 116, 104]) / 255 - TagPreprocessor.IMAGENET[0]) / TagPreprocessor.IMAGENET[1], atol=1e-5)
          and np.allclose(camie[:, 256, 256], (np.array([255, 0, 0]) / 255 - TagPreprocessor.IMAGENET[0]) / TagPreprocessor.IMAGENET[1], atol=1e-5),
          "Camie: grey-brown border (124, 116, 104), RGB order, ImageNet mean and std")
    small = TagPreprocessor.kagami(448)(Image.new("RGB", (8, 8), (0, 0, 255)))
    check(np.allclose(small[:, 224, 224], [1.0, -1.0, -1.0]) and np.allclose(small[:, 5, 5], [1.0, -1.0, -1.0]), "a small image is enlarged to the long side")


def policy():
    """Thresholds, a stricter one for one tag, an excluded tag, categories, the order and the limit."""
    vocabulary = TagVocabulary(NAMES, CATEGORIES)
    scores = np.array([0.95, 0.5, 0.88, 0.7, 0.99], dtype=np.float32)
    pick = lambda **kw: [vocabulary.names[i] for i in np.flatnonzero(scores > TagPolicy(**kw).bind(vocabulary))]
    check(pick() == ["1girl", "solo", "looking_at_viewer", "red_theme"], "the default takes general and character tags above 0.4 and not a rating")
    check(pick(threshold=0.9) == ["1girl"], "the threshold is a strict greater-than on the score")
    check(pick(strict={"looking_at_viewer": 0.95}) == ["1girl", "solo", "red_theme"], "a tag can have a stricter limit of its own")
    check(pick(exclude=frozenset({"solo"})) == ["1girl", "looking_at_viewer", "red_theme"], "an excluded tag is never written")
    check(pick(categories=frozenset({0, 9})) == NAMES, "categories can be widened")
    check(parse_names("Looking at viewer , solo,") == frozenset({"Looking_at_viewer", "solo"}) and parse_strict("looking at viewer=0.85, solo=0.6") == {"looking_at_viewer": 0.85, "solo": 0.6},
          "names and limits are read with spaces for underscores")
    check([spoken(n) for n in ("looking_at_viewer", "^_^", ">_<", "red_theme")] == ["looking at viewer", "^_^", ">_<", "red theme"],
          "a kaomoji keeps its underscore, other tags get spaces")
    characters = TagVocabulary(["solo", "rem_(re:zero)", "blue_hair"], [0, 4, 0])
    chosen = TagPolicy(threshold=0.4).bind(characters)
    check(np.flatnonzero(np.array([0.9, 0.5, 0.8], dtype=np.float32) > chosen).tolist() == [0, 1, 2], "character tags are written by default")
    with tempfile.TemporaryDirectory() as raw:
        meta = Path(raw) / "meta.json"
        meta.write_text(json.dumps({"idx_to_tag": {**{str(i): f"tag_{i}" for i in range(11)}}, "tag_to_category": {"tag_3": "character", "tag_4": "rating"}}))
        found = TagVocabulary.load_camie(meta)
        check(found.names == [f"tag_{i}" for i in range(11)] and found.categories.tolist() == [0, 0, 0, 4, 9, 0, 0, 0, 0, 0, 0],
              "Camie's list is read in index order (numerically); a tag without a category is general; words become the usual numbers")
        meta.write_text(json.dumps({"idx_to_tag": {"0": "a", "2": "b"}}))
        raises(ValueError, lambda: TagVocabulary.load_camie(meta), "a gap in the indices is refused", "indices")
        meta.write_text(json.dumps({"idx_to_tag": {"0": "a"}, "tag_to_category": {"a": "mood"}}))
        raises(ValueError, lambda: TagVocabulary.load_camie(meta), "an unknown category is refused", "unknown categories")
    raises(ValueError, lambda: parse_strict("solo"), "a limit without a tag is refused", "tag=threshold")


def tiny_model(folder: Path, half: bool = False, wd: bool = False, camie: bool = False, pixai: bool = False) -> None:
    """A model with the tagger's interface: ``input`` [N,3,448,448] -> ``prob`` [N,5]; red channel mean drives red_theme, blue drives blue_theme.
    ``half`` computes the linear part in float16 between casts, as an fp16 export does. ``wd`` is the WD tagger's interface instead:
    ``model.onnx``, input [N,448,448,3] in 0..255. ``camie`` is Camie's: RGB ImageNet-normalised [N,3,512,512] in,
    two logit outputs (a junk ``initial`` first, the real ``refined`` second), ``camie-tagger-v2.onnx`` with its metadata json.
    ``pixai`` is PixAI's outputs: a wider ``embedding`` first, then ``logits`` and ``prediction`` (the probabilities) as wide as the tag list."""
    from onnx import TensorProto, helper, numpy_helper, save

    weights = np.zeros((3, 5), dtype=np.float32)
    weights[2, 3], weights[0, 4] = 10.0, 10.0  # BGR: channel 2 is red, channel 0 is blue
    bias = np.array([5.0, 0.0, 2.0, -5.0, -5.0], dtype=np.float32)
    if camie:  # red is channel 0 and blue channel 2 in RGB
        weights[2, 3], weights[0, 4], weights[0, 3], weights[2, 4] = 0.0, 0.0, 10.0, 10.0
    if wd:  # the same function of the picture, written for 0..255 instead of -1..1
        bias, weights = bias - weights.sum(axis=0), weights / 127.5
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["input", "axes"], ["mean"], keepdims=0), helper.make_node("Split", ["mean"], ["p0", "p1", "p2"], axis=1, num_outputs=3),
         helper.make_node("Concat", ["p0", "p1", "p2"], ["same"], axis=1), helper.make_node("Reshape", ["same", "shape"], ["flat"], allowzero=1),
         *([helper.make_node("Cast", ["flat"], ["cut"], to=TensorProto.FLOAT16)] if half else []),
         helper.make_node("MatMul", ["cut" if half else "flat", "w"], ["z"]),
         helper.make_node("Add", ["z", "b"], ["wide" if half else "logit"]),
         *([helper.make_node("Cast", ["wide"], ["logit"], to=TensorProto.FLOAT)] if half else []),
         *([helper.make_node("Neg", ["logit"], ["initial"])] if camie else [helper.make_node("Sigmoid", ["logit"], ["prediction" if pixai else "prob"])]),
         *([helper.make_node("Concat", ["flat", "flat"], ["embedding"], axis=1), helper.make_node("Identity", ["logit"], ["logits"])] if pixai else [])],
        "tiny", [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 448, 448, 3] if wd else ["N", 3, 512, 512] if camie else ["N", 3, 448, 448])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["N", 5]) for name in (["initial", "logit"] if camie else ["prob"])]
        if not pixai else [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", 6])] + [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["N", 5]) for name in ("logits", "prediction")],
        [numpy_helper.from_array(weights.astype(np.float16) if half else weights, "w"), numpy_helper.from_array(bias.astype(np.float16) if half else bias, "b"), numpy_helper.from_array(np.array([1, 2] if wd else [2, 3], dtype=np.int64), "axes"),
         numpy_helper.from_array(np.array([-1, 3], dtype=np.int64), "shape")])
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), str(folder / ("camie-tagger-v2.onnx" if camie else "model.onnx" if wd else "model_prob.onnx")))
    if camie:
        words = {0: "general", 9: "rating"}
        mapping = {"idx_to_tag": {str(i): n for i, n in enumerate(NAMES)}, "tag_to_category": {n: words[c] for n, c in zip(NAMES, CATEGORIES)}}
        (folder / "camie-tagger-v2-metadata.json").write_text(json.dumps({"dataset_info": {"tag_mapping": mapping, "total_tags": len(NAMES)}}), encoding="utf-8")
        return
    rows = ["tag_id,name,category,count"] + [f"{i},{n},{c},1" for i, (n, c) in enumerate(zip(NAMES, CATEGORIES))]
    (folder / "selected_tags.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def session_and_library():
    """The captioner on a real session, and through ``caption_images`` in batches into a library."""
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("  skip: the onnx package is not installed (needed to build the stand-in model)")
        return
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        model = tmp / "model"
        model.mkdir()
        tiny_model(model)
        captioner = TaggerCaptioner(folder=str(model), threshold=0.4, strict="looking at viewer=0.95", batch_size=2)
        red, blue = Image.new("RGB", (64, 64), (255, 0, 0)), Image.new("RGB", (64, 64), (0, 0, 255))
        check(captioner.caption(red) == "1girl, red theme, solo", f"red picture: tags by score, spaces for underscores ({captioner.caption(red)!r})")
        check(captioner.caption_batch([red, blue, red]) == ["1girl, red theme, solo"] * 1 + ["1girl, solo"] + ["1girl, red theme, solo"],
              "a batch returns one caption per image, in order, and blue_theme (a rating) is not written")
        wide = TaggerCaptioner(folder=str(model), categories=(0, 9))
        check(wide.caption(blue) == "1girl, blue theme, looking at viewer, solo", f"categories widen ({wide.caption(blue)!r})")
        stretched = tmp / "stretched"
        stretched.mkdir()
        tiny_model(stretched)
        (stretched / "preprocess.json").write_text(json.dumps(SPEC))
        pixai = TaggerCaptioner(folder=str(stretched))
        check(pixai._preprocess.stretch, "a folder with preprocess.json is prepared as that file says")
        check(pixai._probabilities(np.array([[0.2, 0.9]], dtype=np.float32)).tolist() == [[np.float32(0.2), np.float32(0.9)]], "probabilities are used as they are")
        logits = TaggerCaptioner(folder=str(stretched))
        check(np.allclose(logits._probabilities(np.array([[-2.0, 3.0]], dtype=np.float32)), [[0.1192, 0.9526]], atol=1e-3),
              "scores outside 0..1 are logits and get a sigmoid")
        wd = tmp / "wd"
        wd.mkdir()
        tiny_model(wd, wd=True)
        wd_captioner = TaggerCaptioner(folder=str(wd), threshold=0.4, strict="looking at viewer=0.95", batch_size=2)
        check(wd_captioner.caption_batch([red, blue]) == ["1girl, red theme, solo", "1girl, solo"],
              "a WD-style folder (model.onnx, channels last, 0..255) gives the same tags as the Kagami-style one")
        camie = tmp / "camie"
        camie.mkdir()
        tiny_model(camie, camie=True)
        camie_captioner = TaggerCaptioner(folder=str(camie), threshold=0.4, strict="looking at viewer=0.95", batch_size=2)
        check(camie_captioner.caption_batch([red, blue]) == ["red theme, 1girl, solo", "1girl, solo"],
              "a Camie folder (metadata json, two logit outputs, the second used, RGB ImageNet input) gives the tags, surest first")
        pix = tmp / "pix"
        pix.mkdir()
        tiny_model(pix, pixai=True)
        pix_captioner = TaggerCaptioner(folder=str(pix), threshold=0.4, strict="looking at viewer=0.95", batch_size=2)
        check(pix_captioner.caption_batch([red, blue]) == ["1girl, red theme, solo", "1girl, solo"],
              "a PixAI-shaped model (a wider embedding output first, then logits and prediction) is scored by the probabilities as wide as the tag list")
        short = pix / "selected_tags.csv"
        short.write_text("\n".join(short.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
        raises(ValueError, lambda: TaggerCaptioner(folder=str(pix)), "a tag list that fits no output lists the outputs and their widths", "embedding (6)")
        raises(FileNotFoundError, lambda: TaggerCaptioner(folder=str(tmp)), "a folder without the model names what it needs", "model.onnx")

        images = tmp / "images"
        images.mkdir()
        for i, (colour, width) in enumerate([((255, 0, 0), 40), ((0, 0, 255), 40), ((255, 0, 0), 50)]):  # equal files would be one image
            Image.new("RGB", (width, 30), colour).save(images / f"i{i}.png")
        library = ImageLibrary(tmp / "lib.sqlite")
        library.ingest(images)
        snapshot = library.snapshot()
        report = caption_images(library, snapshot, captioner, channel="tags")
        texts = sorted(library.snapshot().caption(i, "tags") for i in snapshot.ids)
        check(report.captioned == 3 and texts == ["1girl, red theme, solo"] * 2 + ["1girl, solo"], f"a pass over a library in batches of 2 writes every image ({report.summary()})")
        library.close()


def scorers():
    """The two runtimes of the tagger: the converted graph scores like onnxruntime, ``auto`` on the CPU stays with onnxruntime, and a conversion that fails
    or disagrees falls back with its reason (or raises when the torch backend was asked for by name)."""
    try:
        import onnx  # noqa: F401
        import onnx2torch  # noqa: F401
    except ImportError as missing:
        print(f"  skip: {missing.name} is not installed")
        return
    from unittest import mock

    from data import tag_scorers

    with tempfile.TemporaryDirectory() as raw:
        model = Path(raw)
        tiny_model(model)
        path = model / "model_prob.onnx"
        scorer, notes = tag_scorers.make_scorer(path, "cpu", "torch")
        check("onnx2torch on cpu" in notes[0] and "agrees" in notes[0], f"the converted graph is used when asked for and agrees with onnxruntime ({notes})")
        probe = np.random.default_rng(1).uniform(-1, 1, (3, 3, 448, 448)).astype(np.float32)
        reference = tag_scorers.TagScorer(path)
        check(np.abs(scorer(probe) - reference(probe)).max() < 1e-5, "and scores a batch like onnxruntime")
        half = model / "half"
        half.mkdir()
        tiny_model(half, half=True)
        cast, notes = tag_scorers.make_scorer(half / "model_prob.onnx", "cpu", "torch")
        check("agrees" in notes[0] and np.abs(cast(probe) - tag_scorers.TagScorer(half / "model_prob.onnx")(probe)).max() < 1e-2,
              f"a graph that casts to float16 keeps its own precision instead of meeting float32 weights ({notes})")
        _scorer, notes = tag_scorers.make_scorer(path, "cpu", "auto")
        check("onnxruntime on the CPU" in notes[0] and "not used" not in notes[0], f"auto on the CPU is onnxruntime ({notes})")
        with mock.patch.object(tag_scorers, "TorchTagScorer", side_effect=RuntimeError("no kernel")):
            _scorer, notes = tag_scorers.make_scorer(path, "xpu", "auto")
            check("not used: RuntimeError: no kernel" in notes[0], f"auto falls back to onnxruntime and says why ({notes})")
            raises(RuntimeError, lambda: tag_scorers.make_scorer(path, "xpu", "torch"), "torch by name raises instead", "no kernel")
        on_cpu = tag_scorers.TorchTagScorer
        with mock.patch.object(tag_scorers, "TorchTagScorer", lambda path, _device, *_rest: on_cpu(path, "cpu")), mock.patch.object(tag_scorers, "_gap", return_value=0.5):
            _scorer, notes = tag_scorers.make_scorer(path, "xpu", "auto")
            check("differs from onnxruntime" in notes[0], f"a converted graph that disagrees is not used ({notes})")


def missing_operators():
    """An operator onnx2torch cannot convert is named with every other such operator of the graph, so one run says everything that is missing."""
    try:
        import onnx  # noqa: F401
        import onnx2torch  # noqa: F401
    except ImportError as missing:
        print(f"  skip: {missing.name} is not installed")
        return
    from onnx import TensorProto, helper

    from data import onnx_gaps

    onnx_gaps.register()
    graph = helper.make_graph([helper.make_node("Sigmoid", ["x"], ["y"]), helper.make_node("Frobnicate", ["y"], ["z"], domain=""), helper.make_node("Gizmo", ["z"], ["w"])],
                              "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])], [helper.make_tensor_value_info("w", TensorProto.FLOAT, [1])])
    found = onnx_gaps.unsupported(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]))
    check(found == ["Frobnicate (opset 18)", "Gizmo (opset 18)"], f"every unsupported operator is listed, the supported ones are not ({found})")


def model_failures():
    """A captioner that raises on everything stops the run after a few images with the first error in the message, instead of marking the whole set unreadable."""
    from data.captioning import MODEL_FAILURES, Captioner, CaptionPass
    from data.store import DatasetStore

    class Broken(Captioner):
        def caption(self, image):
            raise ValueError("shape mismatch in a layer")

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        images = tmp / "images"
        images.mkdir()
        for i in range(6):
            Image.new("RGB", (30 + i, 20), (i * 40, 0, 0)).save(images / f"i{i}.png")
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(images)
        snapshot = library.snapshot()
        run = CaptionPass(library, snapshot, Broken(), channel="desc", prefix="", suffix="", lowercase=False, max_length=0, commit_every=5)
        try:
            for image_id in snapshot.ids:
                run.add(image_id)
            run.flush()
        except RuntimeError as error:
            check(f"{MODEL_FAILURES} images in a row" in str(error) and "shape mismatch in a layer" in str(error), f"the run stops with the first error ({str(error)[:160]})")
        else:
            check(False, "a captioner that fails on every image stops the run")
        check(run.report.failed == MODEL_FAILURES and run.report.unreadable == 0, "the failures are counted as the model's, not as unreadable images")
        check("first error: " in run.report.summary() and "shape mismatch" in run.report.summary(), "and the summary carries the error")
        library.close()


def caption_run():
    """The captioning graph validates and runs end to end on the stand-in tagger, fills only what is empty, writes the channel chosen and refuses a shared one."""
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("  skip: the onnx package is not installed (needed to build the stand-in model)")
        return
    import starters
    from data.store import DatasetStore
    from .check_pipeline import execute

    step = lambda channel="tags", **params: starters.CaptionStep("tagger", "WdTaggerNode", channel, params)
    graph = lambda steps, **run: starters.caption_graph("toy", steps, settings={"device.default": "cpu"}, **run)
    raises(ValueError, lambda: graph([]), "a run with no captioner is refused", "at least one")
    raises(ValueError, lambda: graph([step("text"), step("text")]), "two steps cannot write into one channel", "own caption channel")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        model = tmp / "model"
        model.mkdir()
        tiny_model(model)
        images = tmp / "images"
        images.mkdir()
        for i, colour in enumerate([(255, 0, 0), (0, 0, 255)]):
            Image.new("RGB", (40 + i, 30), colour).save(images / f"i{i}.png")
        store = DatasetStore(tmp / "datasets")
        library = store.library("toy", create=True)
        library.ingest(images)
        library.close()

        doc = graph([step(folder=str(model))])
        check([n.class_name for n in doc.nodes] == ["DatasetLibraryNode", "WdTaggerNode"], "the step follows the dataset")
        chosen = store.library("toy")
        first, second = chosen.ids()
        chosen.close()
        picked = graph([step(folder=str(model))], only=second)
        check(execute(store, picked)[1].ok, "a run over chosen images finishes")
        chosen = store.library("toy")
        check(not chosen.snapshot().caption(first, "tags") and chosen.snapshot().caption(second, "tags"), "and tags just those")
        chosen.close()

        validation, outcome, _trace = execute(store, doc)
        check(validation.ok and outcome.ok, f"the graph validates and runs ({outcome.error})")
        library = store.library("toy")
        tags = sorted(library.snapshot().caption(i, "tags") for i in library.snapshot().ids)
        library.close()
        check(tags == ["1girl, looking at viewer, solo", "1girl, red theme, looking at viewer, solo"], f"both images got tags ({tags})")
        _validation, again, _trace = execute(store, doc)
        check(again.ok, "a second run, with every image already tagged, finishes too")

        other = graph([step("booru", folder=str(model))])
        _validation, outcome, _trace = execute(store, other)
        library = store.library("toy")
        check(outcome.ok and "booru" in library.channels() and all(library.snapshot().caption(i, "booru") for i in library.snapshot().ids),
              f"the tags go into the channel chosen, which the dataset gets ({outcome.error}, {library.channels()})")
        library.close()
        _validation, outcome, _trace = execute(store, graph([step("short", folder=str(model), max_length=16)]))
        library = store.library("toy")
        short = sorted(library.snapshot().caption(i, "short") for i in library.snapshot().ids)
        library.close()
        check(outcome.ok and short == ["1girl", "1girl, red theme"], f"a length limit drops whole tags from the end ({outcome.error}, {short})")
        _validation, outcome, _trace = execute(store, graph([step("No Good", folder=str(model))]))
        check(not outcome.ok and "No Good" in str(outcome.error), f"the node refuses a malformed channel name before loading its model ({outcome.error})")


if __name__ == "__main__":
    run(preprocessing, policy, session_and_library, scorers, missing_operators, model_failures, caption_run)
