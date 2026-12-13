"""Image Scores and Score Strength: a number per image, and the adapter strength each image trains at."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from data.concepts import Sides, terms_of
from data.library import CHANNELS
from data.score_sources import MEASURES, FromTable, Measured, ScoreSource, Sidecar
from data.scores import NORMALISE, StrengthSpec, Strengths, check_channel
from graph import Group, Inputs, Node, Port
from .handles import ImageSet

SOURCES = ("measure", "file", "sidecar")


class ImageScoresNode(Node):
    DISPLAY_NAME = "Image Scores"
    CATEGORY = "Dataset"
    GROUPS = (Group("source", "Source"),)
    INPUTS = {
        "dataset": Port("dataset", ImageSet, doc="The dataset's items; the scores are written to that dataset's library."),
        "channel": Port("channel", str, required=False, default="score", doc="Name of the score channel (lowercase letters, digits and _). A dataset can hold several: one number per image in each."),
        "source": Port("source", str, required=False, default="measure", choices=SOURCES, group="source",
                       doc="measure: computed from the picture (exact, no opinion). file: a CSV of 'name,value' rows or a JSON object, with file names, names without extension or image ids. "
                           "sidecar: one number in a text file beside each image."),
        "measure": Port("measure", str, required=False, default="brightness", choices=tuple(MEASURES), group="source",
                        doc="For measure. " + "; ".join(f"{name}: {what}" for name, (_, what) in MEASURES.items()) + "."),
        "file": Port("file", str, required=False, default="", group="source", doc="For file: the path of the CSV or JSON."),
        "suffix": Port("suffix", str, required=False, default=".score.txt", group="source", doc="For sidecar: what replaces the image's extension (a.png reads a.score.txt)."),
    }
    OUTPUTS = {"dataset": Port("dataset", ImageSet, doc="The same items with the channel's scores in place; wire it on to Score Strength."),
               "summary": Port("summary", str, doc="How many images got a score, their range, and what could not be read.")}

    def _source(self, inp: Inputs) -> ScoreSource:
        if inp.source == "measure":
            return Measured(inp.measure)
        if inp.source == "file":
            if not inp.file:
                raise ValueError("source 'file' needs the path of the score file")
            return FromTable(inp.file)
        return Sidecar(inp.suffix)

    def make(self, inp: Inputs) -> dict[str, Any]:
        images: ImageSet = inp.dataset
        if not images.dataset:
            raise self.error("the items do not say which dataset they came from; wire them from Dataset Library")
        try:
            check_channel(inp.channel)
            source = self._source(inp)
            with self.context.task("Scoring", total=len(images)) as task:
                scores, problems = source.read(images, lambda done, total: task.update(done, total))
        except ValueError as error:
            raise self.error(str(error)) from error
        if not scores:
            raise self.error("no image got a score" + (f": {problems[0]}" if problems else ""))
        library = self.context.env.service("datasets").library(images.dataset)
        try:
            library.set_scores(inp.channel, scores)
        finally:
            library.close()
        values = sorted(scores.values())
        summary = "; ".join([f"{len(scores)} of {len(images)} images scored in {inp.channel!r}, from {values[0]:.4g} to {values[-1]:.4g}", *problems[:3]])
        if problems:
            self.context.report("warning", {"node": self.uid, "message": f"{len(problems)} problem(s) while scoring; first: {problems[0]}"})
        return {"dataset": replace(images, scores={**images.scores, inp.channel: {**images.scores.get(inp.channel, {}), **scores}}), "summary": summary}


class ScoreStrengthNode(Node):
    DISPLAY_NAME = "Score Strength"
    CATEGORY = "Dataset"
    GROUPS = (Group("map", "Strength"), Group("points", "Points on the score", collapsed=True))
    INPUTS = {
        "dataset": Port("dataset", ImageSet, doc="The dataset's items with the scores to use (from Dataset Library or Image Scores)."),
        "channel": Port("channel", str, required=False, default="score", group="map", doc="The score channel to read."),
        "reference": Port("reference", ImageSet, required=False,
                          doc="Pictures the model itself draws (generated without the adapter, added as a dataset and scored with the same channel and measure). Their median "
                              "is the middle: the adapter is then 0 for what the model already does and moves from there. Without it the middle is the median of the dataset."),
        "at_middle": Port("at_middle", float, required=False, default=0.0, group="map",
                          doc="The adapter's strength at the middle score. 0: the plain model, the adapter is the change along the score, and an image at the middle teaches it "
                              "nothing. What the whole dataset has in common (its style against the model's) is not learned then, since strengths on both sides cancel it, "
                              "so the middle should be where the model already is (see reference). 1: the average image trains at normal strength and the score moves it "
                              "from there; the adapter then also learns what the dataset shares."),
        "limit": Port("limit", float, required=False, default=1.0, group="map",
                      doc="How far the strength goes from at_middle at the low and the high end (5 with at_middle 0 means -5 to 5). Beyond a few units the weights "
                          "leave what the network can use, so small limits teach better. Negative turns the direction round."),
        "normalise": Port("normalise", str, required=False, default="linear", choices=NORMALISE, group="map",
                          doc="linear: the scores as they are; the strength follows the number. rank: each score is replaced by the image's place among the others "
                              "(0..1), which suits opinions of unknown spacing and keeps a few extreme values from squeezing the rest; the points are then places."),
        "balance": Port("balance", bool, required=False, default=False, group="map",
                        doc="Weight the loss so the two sides of the middle pull equally (by the sum of their strengths). What every image has in common, for example the dataset's "
                            "style against the model's, adds a gradient proportional to the strength; only when the sides balance does it cancel and the adapter keep the direction "
                            "of the score. Needs images on both sides."),
        "middle": Port("middle", float, required=False, default=None, group="points", doc="The score of the middle. Empty: the median."),
        "low": Port("low", float, required=False, default=None, group="points", doc="The score that gets the lowest strength; lower scores get the same. Empty: the smallest score."),
        "high": Port("high", float, required=False, default=None, group="points", doc="The score that gets the highest strength; higher scores get the same. Empty: the largest score."),
    }
    OUTPUTS = {"strengths": Port("strengths", Strengths, doc="The strength of each image; wire it to the Trainer."),
               "summary": Port("summary", str, doc="The points on the score's scale, the range of strengths and how many images have a score.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        images: ImageSet = inp.dataset
        scores = images.scores.get(inp.channel, {})
        try:
            reference = inp.reference.scores.get(inp.channel, {}) if inp.reference is not None else {}
            if inp.reference is not None and not reference:
                raise ValueError(f"the reference pictures have no score in {inp.channel!r}; score them with Image Scores first")
            spec = StrengthSpec(inp.middle, inp.low, inp.high, inp.at_middle, inp.limit, inp.normalise, inp.balance)
            strengths = Strengths(scores, spec, inp.channel, reference.values())
        except ValueError as error:
            raise self.error(str(error)) from error
        scored, total = strengths.covered(images.ids)
        info = strengths.summary()
        text = (f"{scored} of {total} images have a score in {inp.channel!r}; low {info['low']:.4g}, middle {info['middle']:.4g}, high {info['high']:.4g} "
                f"-> strength {info['strength_min']:g} to {info['strength_max']:g}")
        if reference:
            text += f"; the middle is the median of {len(reference)} reference pictures"
        idle = strengths.idle_share()
        if idle > 0.4:
            message = f"{idle:.0%} of the images are at a strength within 0.1 of 0 and teach the adapter almost nothing; a middle nearer the scores' edge or a larger limit spreads the strengths"
            self.context.report("warning", {"node": self.uid, "message": message})
            text += f"; {message}"
        if scored < total:
            message = f"{total - scored} image(s) have no score and train at strength {spec.at_middle:g}"
            self.context.report("warning", {"node": self.uid, "message": message})
            text += f"; {message}"
        return {"strengths": strengths, "summary": text}


class ConceptStrengthNode(Node):
    """Score Strength for a concept that cannot be measured: pictures with it train at +limit, pictures with the opposite at -limit."""

    DISPLAY_NAME = "Concept Strength"
    CATEGORY = "Dataset"
    GROUPS = (Group("sides", "Sides"), Group("map", "Strength"))
    INPUTS = {
        "dataset": Port("dataset", ImageSet, doc="The dataset's items, with the captions the words are looked for in."),
        "positive": Port("positive", str, required=False, default="", group="sides",
                         doc="Words or phrases (separated by commas) that put a picture on the positive side when its caption holds one, whole and whatever the case."),
        "negative": Port("negative", str, required=False, default="", group="sides", doc="Words or phrases that put a picture on the negative side: the opposite of the concept."),
        "positive_set": Port("positive_set", str, required=False, default="", group="sides",
                             doc="A set of the dataset's library whose pictures are positive (sort them into sets on the Datasets page)."),
        "negative_set": Port("negative_set", str, required=False, default="", group="sides", doc="A set whose pictures are negative."),
        "rest": Port("rest", str, required=False, default="neutral", choices=("neutral", "negative", "positive"), group="sides",
                     doc="Where the other pictures go. neutral: strength 0, they teach nothing. negative: everything without the concept is its opposite."),
        "channel": Port("channel", str, required=False, default="text", choices=CHANNELS, group="sides", doc="The caption channel the words are looked for in."),
        "limit": Port("limit", float, required=False, default=1.0, group="map", doc="The strength of the sides: +limit and -limit."),
        "balance": Port("balance", bool, required=False, default=True, group="map",
                        doc="Weight the loss so both sides pull equally. Without it, more pictures on one side leave a pull that the adapter learns as part of the concept."),
    }
    OUTPUTS = {"strengths": Port("strengths", Strengths, doc="The strength of each picture; wire it to the Trainer."),
               "summary": Port("summary", str, doc="How many pictures are on each side.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        images: ImageSet = inp.dataset
        ids = {"positive": [], "negative": []}
        sets = {"positive": inp.positive_set, "negative": inp.negative_set}
        if any(sets.values()):
            if not images.dataset:
                raise self.error("the items do not say which dataset they came from; wire them from Dataset Library")
            library = self.context.env.service("datasets").library(images.dataset)
            try:
                for side, name in sets.items():
                    if name:
                        if name not in library.sets():
                            raise self.error(f"the dataset has no set {name!r}")
                        ids[side] = library.ids(name)
            finally:
                library.close()
        positive, negative = terms_of(inp.positive), terms_of(inp.negative)
        if not (positive or ids["positive"]) or not (negative or ids["negative"] or inp.rest == "negative"):
            raise self.error("name both sides: words or a set for the positive, and words, a set or rest = negative for the negative")
        try:
            labelled = Sides(positive, negative, ids["positive"], ids["negative"], inp.rest).label(images, inp.channel)
            strengths = Strengths(labelled.scores, StrengthSpec(middle=0.0, low=-1.0, high=1.0, at_middle=0.0, limit=inp.limit, balance=inp.balance), "concept")
        except ValueError as error:
            raise self.error(str(error)) from error
        for side, count in (("positive", labelled.positive), ("negative", labelled.negative)):
            if not count:
                raise self.error(f"no picture is on the {side} side; check the words and the caption channel {inp.channel!r}")
        small = min(labelled.positive, labelled.negative)
        if small < 0.2 * max(labelled.positive, labelled.negative) and not inp.balance:
            self.context.report("warning", {"node": self.uid, "message": f"one side has only {small} pictures against {max(labelled.positive, labelled.negative)}; "
                                                                         f"turn balance on or the adapter learns the difference in numbers"})
        return {"strengths": strengths, "summary": labelled.summary()}
