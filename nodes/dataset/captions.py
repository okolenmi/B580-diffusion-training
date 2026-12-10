"""Auto Caption and Auto Tag: write captions into a set's library with a caption model or a tagger, for the images that have none."""

from __future__ import annotations

import gc
from dataclasses import replace
from typing import Any

from data.captioning import CAPTIONERS, caption_images, make_captioner
import data.taggers  # noqa: F401  (registers the tagger backend)
from data.tag_scorers import RUNTIMES
from data.vlm import PromptStyles  # also registers the joycaption backend
from data.library import CHANNELS
from engine.devices import Accelerator
from graph import Group, Inputs, Port
from nodes.base import EngineNode
from .handles import ImageSet


def run_captions(node: EngineNode, inp: Inputs, backend: str, **options) -> dict[str, Any]:
    """The pass both nodes share: load the model, caption what is empty, release the model, hand back the images with the new captions."""
    images: ImageSet = inp.images
    channel, device = inp.channel, node.device
    dataset = inp.dataset or images.dataset
    if not dataset:
        raise node.error("the images do not say which dataset they came from; pick the dataset on this node")
    library = node.context.env.service("datasets").library(dataset)
    captioner, notes = None, []
    try:
        with node.context.task("Loading the caption model"):
            captioner = make_captioner(backend, device=device, **options)
        notes = [*getattr(captioner, "notes", []), *card_note(device)]
        with node.context.task("Captioning", total=len(images)) as task:
            report = caption_images(library, images, captioner, channel=channel, overwrite=inp.overwrite, prefix=inp.prefix,
                                    suffix=inp.suffix, lowercase=inp.lowercase, limit=inp.limit or None,
                                    should_stop=node.context.should_cancel, progress=lambda done, total: task.update(done, total))
    finally:
        if captioner is not None:
            captioner.close()
        library.close()
        gc.collect()
        Accelerator(device).empty_cache()
    summary = "; ".join([report.summary(), *notes])
    node.context.report("captions", {"node": node.uid, "summary": summary, "errors": report.errors})
    captions = {**images.captions, channel: {**images.captions.get(channel, {}), **report.written}}
    return {"images": replace(images, captions=captions), "summary": summary}


def card_line(device: str) -> str:
    """What the card holds right now, as one line (empty on the CPU)."""
    memory = Accelerator(device).memory()
    if "allocated" not in memory:
        return ""
    names = (("allocated", "allocated"), ("reserved", "reserved"), ("split_free", "free in pieces"), ("process", "process"), ("device_used", "card in use"),
             ("peak_allocated", "peak"))
    return ", ".join(f"{label} {memory[key]:.0f} MB" for key, label in names if key in memory)


def card_note(device: str) -> list[str]:
    line = card_line(device)
    return [f"card after loading: {line}"] if line else []


def shared_ports(channel: str) -> dict[str, Port]:
    """The ports every captioning node has: what to caption, where to write, and how to tidy the result."""
    return {
        "images": Port("images", ImageSet),
        "dataset": Port("dataset", str, required=False, default="", picker="dataset", group="target",
                        doc="The dataset whose library receives the captions. Empty: the one the images came from."),
        "channel": Port("channel", str, required=False, default=channel, choices=CHANNELS, group="target",
                        doc="Caption channel to fill (the prompts node decides which channel training reads)."),
        "overwrite": Port("overwrite", bool, required=False, default=False, group="run",
                          doc="Off: only images with an empty caption are captioned, so a rerun resumes and never replaces captions "
                              "you wrote. On: replace every caption."),
        "limit": Port("limit", int, required=False, default=0, minimum=0, group="run",
                      doc="Caption at most this many images in this run; 0 = all. A cheap trial before the full pass."),
        "prefix": Port("prefix", str, required=False, default="", group="text", doc="Trigger words before each caption, joined with ', '."),
        "suffix": Port("suffix", str, required=False, default="", group="text", doc="Words after each caption, joined with ', '."),
        "lowercase": Port("lowercase", bool, required=False, default=False, group="text",
                          doc="Lowercase the model's text (not the prefix and suffix)."),
    }


OUTPUTS = {"images": Port("images", ImageSet, doc="The same images with the new captions in place; wire it on to the prompts."),
           "summary": Port("summary", str, doc="How many images were captioned, and why any were not.")}
GROUPS = (Group("target", "Write to"), Group("model", "Model"), Group("run", "Run", collapsed=True), Group("text", "Text", collapsed=True))


class AutoCaptionNode(EngineNode):
    DISPLAY_NAME = "Auto Caption"
    CATEGORY = "Dataset"
    READS_SETTINGS = ("device.default",)
    GROUPS = GROUPS
    INPUTS = {
        **shared_ports("text"),
        "backend": Port("backend", str, required=False, default="transformers", group="model",
                        doc=f"Caption backend by name; registered: {', '.join(sorted(CAPTIONERS))}."),
        "model_id": Port("model_id", str, required=False, default="Salesforce/blip-image-captioning-base", group="model",
                         doc="A Hugging Face id or a local folder. The default writes short plain-English captions; "
                             "it downloads on first use, so the machine needs network access once."),
        "max_new_tokens": Port("max_new_tokens", int, required=False, default=40, minimum=1, group="model",
                               doc="Longest caption the model may write (CLIP reads 77 tokens)."),
    }
    OUTPUTS = OUTPUTS

    def make(self, inp: Inputs) -> dict[str, Any]:
        return run_captions(self, inp, inp.backend, model_id=inp.model_id, max_new_tokens=inp.max_new_tokens)


class AutoTagNode(EngineNode):
    DISPLAY_NAME = "Auto Tag"
    CATEGORY = "Dataset"
    READS_SETTINGS = ("device.default",)
    GROUPS = GROUPS
    INPUTS = {
        **shared_ports("tags"),
        "folder": Port("folder", str, group="model",
                       doc="The folder of the tagger: it holds model_prob.onnx (Kagami-24k, general tags only) or model.onnx (a WD tagger, which also knows characters), and selected_tags.csv; or a Camie folder (a .onnx and a *metadata.json). The input is prepared as preprocess.json in the folder says, or else as the model's input shape asks."),
        "threshold": Port("threshold", float, required=False, default=0.4, minimum=0.0, maximum=1.0, group="model",
                          doc="A tag is written when its score is above this. Kagami-24k's card gives 0.37 for the best balance of recall and "
                              "precision per tag and 0.54 per image; lower writes more tags, higher fewer and surer ones."),
        "strict": Port("strict", str, required=False, default="", group="model",
                       doc="Tags that need a higher score of their own, as 'tag=score, tag=score', for tags the model over-reports "
                           "(for example 'looking at viewer=0.85')."),
        "exclude": Port("exclude", str, required=False, default="", group="model", doc="Tags never written, separated by commas."),
        "categories": Port("categories", str, required=False, default="0 4", group="model",
                           doc="Category numbers of selected_tags.csv to write, separated by spaces: 0 general tags, 4 characters, 9 ratings (WD taggers). Characters are written first."),
        "max_tags": Port("max_tags", int, required=False, default=0, minimum=0, group="model", doc="Keep at most this many tags, characters and then the surest first; 0 = no limit."),
        "batch_size": Port("batch_size", int, required=False, default=8, minimum=1, group="run", doc="Images scored together."),
        "runtime": Port("runtime", str, required=False, default="auto", choices=tuple(RUNTIMES), group="run",
                        doc="auto: the card, through torch, when the converted model agrees with onnxruntime (the summary says which was used); onnxruntime: the CPU. torch: the card, and an error when it cannot."),
    }
    OUTPUTS = OUTPUTS

    def make(self, inp: Inputs) -> dict[str, Any]:
        return run_captions(self, inp, "tagger", folder=inp.folder, threshold=inp.threshold, strict=inp.strict, exclude=inp.exclude,
                            categories=inp.categories, max_tags=inp.max_tags, batch_size=inp.batch_size, runtime=inp.runtime,
                            release=lambda _layers: Accelerator(self.device).empty_cache())


class AutoDescribeNode(EngineNode):
    DISPLAY_NAME = "Auto Describe"
    CATEGORY = "Dataset"
    READS_SETTINGS = ("device.default",)
    GROUPS = GROUPS
    INPUTS = {
        **shared_ports("desc"),
        "folder": Port("folder", str, group="model",
                       doc="The folder of a downloaded JoyCaption (Beta One, the llava format: config.json and the model-0000X-of-0000N.safetensors shards)."),
        "style": Port("style", str, required=False, default="descriptive", choices=PromptStyles.names(), group="model",
                      doc="What the model is asked. 'custom' uses the prompt below, for example a Danbooru tag list prompt from JoyCaption's README."),
        "custom_prompt": Port("custom_prompt", str, required=False, default="", group="model", visible_when=("style", "custom"),
                              doc="The question to ask for every image."),
        "quantize": Port("quantize", str, required=False, default="6bit", choices=("6bit", "none"), group="run",
                         doc="'6bit' keeps the language layers as 6-bit weights (about 7.5 GB for the whole model, so it fits a 12 GB card); "
                             "'none' keeps bf16 (17 GB: only for a card or a host that holds it)."),
        "quantize_head": Port("quantize_head", bool, required=False, default=False, group="run",
                              doc="Also store the output layer as 6-bit: about 0.6 GB less, with a small risk to the words chosen."),
        "batch_size": Port("batch_size", int, required=False, default=4, minimum=1, group="run",
                           doc="Images described together. More is faster per image and takes about 0.16 GB of card memory each."),
        "max_new_tokens": Port("max_new_tokens", int, required=False, default=384, minimum=1, group="run", doc="Longest description, in tokens."),
        "temperature": Port("temperature", float, required=False, default=0.6, minimum=0.0, group="run",
                            doc="Randomness of the wording (JoyCaption's own setting); 0 = always the likeliest words."),
    }
    OUTPUTS = OUTPUTS

    def make(self, inp: Inputs) -> dict[str, Any]:
        return run_captions(self, inp, "joycaption", folder=inp.folder, release=lambda _layers: Accelerator(self.device).empty_cache(), probe=lambda: card_line(self.device), style=inp.style, custom_prompt=inp.custom_prompt, quantize=inp.quantize,
                            quantize_head=inp.quantize_head, batch_size=inp.batch_size, max_new_tokens=inp.max_new_tokens, temperature=inp.temperature)
