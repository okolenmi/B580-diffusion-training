"""NextCaptionGraphs -- the CaptionGraphs port over ``starters``."""

from __future__ import annotations

from ...application.errors import InvalidQueryError
from ...application.ports.captioners import CaptionGraphs
from . import tree


class NextCaptionGraphs(CaptionGraphs):
    def build(self, run: dict, steps: list[dict]) -> dict:
        chosen = [tree.CaptionStep(step["name"], step["node"], step["channel"], step["params"]) for step in steps]
        try:
            for step in chosen:
                tree.channel_name(step.channel)  # the whole run is refused, not its second step after the first has captioned
            return tree.caption_graph(run.pop("dataset"), chosen, **run).as_dict()
        except (TypeError, ValueError) as err:
            raise InvalidQueryError(f"the captioning was refused: {err}") from err
