"""Captioner nodes: write captions into a dataset's library with a model, for the images that have none.

One base node does the pass; each supported model is a subclass that declares its own ports and how it is loaded. The editor, the saved
captioners and the Datasets page read the models from the node catalog (category "Captioners"), so a new one is one more class here.

A port's group says when its value is chosen: ``model`` and ``run`` (which files, how they load) belong to a saved captioner;
``output``, ``more`` and ``text`` (what gets written) and ``target`` (where) are chosen for each captioning.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from data.captioning import Captioner, TransformersCaptioner, caption_images, text_room
from data.channels import channel_name
from data.tag_scorers import RUNTIMES
from data.taggers import TaggerCaptioner
from data.joycaption_prompts import CUSTOM, EXTRAS, LENGTHS, MODES, TAG_MODES, build_prompt
from data.vlm import make_joycaption
from hardware.accelerator import Accelerator
from graph import Group, Inputs, Port
from nodes.base import EngineNode
from nodes.datasets import dataset_of, library_of
from .handles import ImageSet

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
    """The ports every captioner has."""
    return {
        "dataset": Port("dataset", ImageSet, doc="The dataset's items; the captions are written to that dataset's library."),
        "channel": Port("channel", str, required=False, default=channel, picker="new_channel", group="target",
                        doc="Caption channel to fill, existing or new (the prompts node decides which channel training reads)."),
        "overwrite": Port("overwrite", bool, required=False, default=False, group="target",
                          doc="Off: only images with an empty caption are captioned, so a rerun resumes and never replaces captions "
                              "you wrote. On: replace every caption."),
        "limit": Port("limit", int, required=False, default=0, minimum=0, group="target",
                      doc="Caption at most this many images in this run; 0 = all. A cheap trial before the full pass."),
        "prefix": Port("prefix", str, required=False, default="", group="text", doc="Trigger words before each caption, joined with ', '."),
        "suffix": Port("suffix", str, required=False, default="", group="text", doc="Words after each caption, joined with ', '."),
        "max_length": Port("max_length", int, required=False, default=0, minimum=0, group="text",
                           doc="Longest caption in characters, prefix and suffix included; 0 = no limit. A tag list loses whole tags from its "
                               "end; other text loses whole sentences."),
        "lowercase": Port("lowercase", bool, required=False, default=False, group="text",
                          doc="Lowercase the model's text (not the prefix and suffix)."),
    }


class CaptionerNode(EngineNode, base=True):
    """One captioning model over a dataset: load it, caption what is empty, release it, hand the images on with the new captions."""

    CATEGORY = "Captioners"
    CHANNEL = "text"  # where it writes unless another channel is chosen
    OWN_PORTS: Mapping[str, Port] = {}
    READS_SETTINGS = ("device.default",)
    GROUPS = (Group("target", "Write to"), Group("model", "Model"), Group("run", "Speed", collapsed=True), Group("output", "What to write"),
              Group("more", "More options", collapsed=True), Group("text", "Text", collapsed=True))
    OUTPUTS = {"dataset": Port("dataset", ImageSet, doc="The same items with the new captions in place; wire it on to the prompts."),
               "summary": Port("summary", str, doc="How many images were captioned, and why any were not.")}

    def __init_subclass__(cls, **kwargs):
        cls.INPUTS = {**shared_ports(cls.CHANNEL), **cls.OWN_PORTS}
        super().__init_subclass__(**kwargs)

    @abstractmethod
    def load(self, inp: Inputs) -> Captioner:
        """The model, ready to caption."""

    def empty_card(self, _layers: Any = None) -> None:
        """Give the card's cached memory back; a loader may call this after each piece it places."""
        Accelerator(self.device).empty_cache()

    def make(self, inp: Inputs) -> dict[str, Any]:
        images: ImageSet = inp.dataset
        channel = channel_name(inp.channel)  # this and the room for text are refused before a model is loaded, not at its first caption
        if inp.max_length:
            text_room(inp.max_length, inp.prefix, inp.suffix)
        dataset = dataset_of(self, images)
        captioner, notes = None, []
        with library_of(self.context, dataset) as library:
            try:
                with self.context.task("Loading the caption model"):
                    captioner = self.load(inp)
                notes = [*getattr(captioner, "notes", []), *card_note(self.device)]
                with self.context.task("Captioning", total=len(images)) as task:
                    report = caption_images(library, images, captioner, channel=channel, overwrite=inp.overwrite, prefix=inp.prefix,
                                            suffix=inp.suffix, lowercase=inp.lowercase, max_length=inp.max_length, limit=inp.limit or None,
                                            should_stop=self.context.should_cancel, progress=lambda done, total: task.update(done, total))
            finally:
                if captioner is not None:
                    captioner.close()
                Accelerator(self.device).release()
        summary = "; ".join([report.summary(), *notes])
        self.note("captions", summary=summary, errors=report.errors)
        captions = {**images.captions, channel: {**images.captions.get(channel, {}), **report.written}}
        return {"dataset": replace(images, captions=captions), "summary": summary}


class BlipCaptionNode(CaptionerNode):
    DISPLAY_NAME = "BLIP caption"
    OWN_PORTS = {
        "model_id": Port("model_id", str, required=False, default="Salesforce/blip-image-captioning-base", group="model",
                         doc="A Hugging Face id or a local folder of an image-to-text model (BLIP, GIT). The default writes short plain-English "
                             "captions; it downloads on first use, so the machine needs network access once."),
        "max_new_tokens": Port("max_new_tokens", int, required=False, default=40, minimum=1, group="output",
                               doc="Longest caption the model may write, in tokens."),
    }

    def load(self, inp: Inputs) -> Captioner:
        return TransformersCaptioner(model_id=inp.model_id, device=self.device, max_new_tokens=inp.max_new_tokens)


_ASKED = ("mode", tuple(MODES))  # the ports of JoyCaption's own question, which a custom prompt replaces


class JoyCaptionNode(CaptionerNode):
    DISPLAY_NAME = "JoyCaption Beta One"
    CHANNEL = "desc"
    OWN_PORTS = {
        "folder": Port("folder", str, group="model",
                       doc="The folder of the downloaded model (the llava format: config.json and the model-0000X-of-0000N.safetensors shards)."),
        "mode": Port("mode", str, required=False, default="descriptive", choices=(*MODES, CUSTOM), group="output",
                     doc="What the model is asked to write: prose in several tones, prompts, or tag lists (its authors call the tag modes less "
                         "accurate). 'custom' asks your own prompt."),
        "length": Port("length", str, required=False, default="long", choices=LENGTHS, group="output", visible_when=_ASKED,
                       doc="The length the model is asked for. It aims at it and may miss; 'Max length' under Text is the hard limit."),
        "extras": Port("extras", str, required=False, default="", group="more", visible_when=_ASKED,
                       ui={"widget": "chips", "options": [{"value": key, "title": sentence} for key, sentence in EXTRAS.items()]},
                       doc="Extra instructions added to the question."),
        "character_name": Port("character_name", str, required=False, default="", group="more", visible_when=_ASKED,
                               doc="Ask the model to call the person or character in the image by this name."),
        "custom_prompt": Port("custom_prompt", str, required=False, default="", group="output", visible_when=("mode", CUSTOM),
                              ui={"widget": "textarea", "rows": 3}, doc="The question to ask for every image."),
        "temperature": Port("temperature", float, required=False, default=0.6, minimum=0.0, group="more",
                            doc="Randomness of the wording (JoyCaption's own setting); 0 = always the likeliest words."),
        "max_new_tokens": Port("max_new_tokens", int, required=False, default=384, minimum=1, group="more",
                               doc="The model is stopped after this many tokens, also in the middle of a sentence."),
        "quantize": Port("quantize", str, required=False, default="6bit", choices=("6bit", "none"), group="run",
                         doc="'6bit' keeps the language layers as 6-bit weights (about 7.5 GB for the whole model, so it fits a 12 GB card); "
                             "'none' keeps bf16 (17 GB: only for a card or a host that holds it)."),
        "quantize_head": Port("quantize_head", bool, required=False, default=False, group="run",
                              doc="Also store the output layer as 6-bit: about 0.6 GB less, with a small risk to the words chosen."),
        "batch_size": Port("batch_size", int, required=False, default=4, minimum=1, group="run",
                           doc="Images described together. More is faster per image and takes about 0.16 GB of card memory each."),
    }

    def load(self, inp: Inputs) -> Captioner:
        prompt = build_prompt(inp.mode, inp.length, inp.extras.split(), inp.character_name, inp.custom_prompt)  # a bad question before the weights
        return make_joycaption(folder=inp.folder, prompt=prompt, lists_tags=inp.mode in TAG_MODES, device=self.device, release=self.empty_card,
                               probe=lambda: card_line(self.device), quantize=inp.quantize, quantize_head=inp.quantize_head,
                               batch_size=inp.batch_size, max_new_tokens=inp.max_new_tokens, temperature=inp.temperature)


# The kinds of tag a tagger can write besides general ones: port name -> (its category number in the tag list, written unless turned off).
CHARACTERS = {"characters": (4, True)}
RATINGS = {"ratings": (9, False)}


class TaggerNode(CaptionerNode, base=True):
    """An ONNX tagger: a score for every tag of its list, written where the score is above the threshold."""

    CHANNEL = "tags"
    FILES = ""  # what the model's folder holds
    THRESHOLD_NOTE = "Lower writes more tags, higher fewer and surer ones."
    TAG_KINDS: Mapping[str, tuple[int, bool]] = {}

    def __init_subclass__(cls, **kwargs):
        cls.OWN_PORTS = {
            "folder": Port("folder", str, group="model",
                           doc=f"The folder of the model: {cls.FILES}. The input is prepared as preprocess.json in the folder says, or else as "
                               "the model's input shape asks."),
            "threshold": Port("threshold", float, required=False, default=0.4, minimum=0.0, maximum=1.0, group="output",
                              doc=f"A tag is written when its score is above this. {cls.THRESHOLD_NOTE}"),
            **{name: Port(name, bool, required=False, default=on, group="more", doc=f"Write {name} tags besides the general ones.")
               for name, (_number, on) in cls.TAG_KINDS.items()},
            "strict": Port("strict", str, required=False, default="", group="more",
                           doc="Tags that need a higher score of their own, as 'tag=score, tag=score', for tags the model over-reports "
                               "(for example 'looking at viewer=0.85')."),
            "exclude": Port("exclude", str, required=False, default="", group="more", doc="Tags never written, separated by commas."),
            "batch_size": Port("batch_size", int, required=False, default=8, minimum=1, group="run", doc="Images scored together."),
            "runtime": Port("runtime", str, required=False, default="auto", choices=tuple(RUNTIMES), group="run",
                            doc="auto: the card, through torch, when the converted model agrees with onnxruntime (the summary says which "
                                "was used); onnxruntime: the CPU. torch: the card, and an error when it cannot."),
        }
        super().__init_subclass__(**kwargs)

    def load(self, inp: Inputs) -> Captioner:
        categories = [0, *(number for name, (number, _on) in self.TAG_KINDS.items() if getattr(inp, name))]
        return TaggerCaptioner(folder=inp.folder, device=self.device, threshold=inp.threshold, strict=inp.strict, exclude=inp.exclude,
                               categories=categories, batch_size=inp.batch_size, runtime=inp.runtime, release=self.empty_card)


class KagamiTaggerNode(TaggerNode):
    DISPLAY_NAME = "Kagami-24k tagger"
    FILES = "model_prob.onnx and selected_tags.csv (general tags only)"
    THRESHOLD_NOTE = ("The model's card gives 0.37 for the best balance of recall and precision per tag and 0.54 per image; lower writes "
                      "more tags, higher fewer and surer ones.")


class WdTaggerNode(TaggerNode):
    DISPLAY_NAME = "WD tagger"
    FILES = "model.onnx and selected_tags.csv"
    TAG_KINDS = {**CHARACTERS, **RATINGS}


class PixAiTaggerNode(TaggerNode):
    DISPLAY_NAME = "PixAI tagger"
    FILES = "model.onnx, selected_tags.csv and preprocess.json"
    TAG_KINDS = CHARACTERS


class CamieTaggerNode(TaggerNode):
    DISPLAY_NAME = "Camie tagger"
    FILES = "a .onnx file and its *metadata.json"
    TAG_KINDS = {**CHARACTERS, "copyright": (3, False), "artist": (1, False), "meta": (5, False), **RATINGS, "year": (10, False)}
