"""The captioners API: saving, renaming and deleting captioners against the node catalog, and the graph that runs some of them."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.bootstrap import build_container
from backend.config import Settings
from backend.presentation.app import create_app
from backend.tests.support import asgi_request, check, finish


def main() -> None:
    root = Path(tempfile.mkdtemp())
    app = create_app(build_container(Settings(project_root=root, db_path=root / "b.db")).services)

    def call(path: str, method: str = "GET", body: dict | None = None):
        status, _, payload = asgi_request(app, f"/api/v1/captioners{path}", method=method, json_body=body)
        return status, payload

    tagger = {"node": "WdTaggerNode", "params": {"folder": "/models/wd", "batch_size": 4}}
    check(call("") == (200, {"captioners": []}), "no captioners to begin with")
    check(call("/wd", "PUT", {"node": "WdTaggerNode", "params": {}})[0] == 422, "a captioner without its model folder is refused")
    check(call("/wd", "PUT", {"node": "TrainerNode", "params": {}})[0] == 422, "a node that is not a captioner is refused")
    check(call("/wd", "PUT", {"node": "WdTaggerNode", "params": {"folder": "/m", "channel": "x"}})[0] == 422, "what is chosen at each run is not saved with it")
    check(call("/wd", "PUT", {"node": "WdTaggerNode", "params": {"folder": "/m", "threshold": 0.5}})[0] == 422, "what is tuned at each captioning is not saved either")
    status, saved = call("/wd", "PUT", tagger)
    check(status == 200 and saved["captioners"] == [{"name": "wd", **tagger}], f"a captioner is saved ({status} {saved})")
    call("/joy", "PUT", {"node": "JoyCaptionNode", "params": {"folder": "/models/joy"}})
    check(call("/joy", "PUT", tagger)[0] == 422 and call("/wd", "PUT", {**tagger, "replaces": "joy"})[0] == 422, "a name another captioner has is refused")
    status, renamed = call("/wd%20v3", "PUT", {**tagger, "replaces": "wd"})
    check(status == 200 and [c["name"] for c in renamed["captioners"]] == ["joy", "wd v3"], f"renaming keeps one entry ({renamed})")

    steps = [{"captioner": "wd v3", "channel": "tags", "options": {"threshold": 0.5, "max_length": 200}}, {"captioner": "joy", "channel": "text"}]
    status, doc = call("/graph", "POST", {"dataset": "toy", "steps": steps, "limit": 5})
    check(status == 200 and [n["class_name"] for n in doc["nodes"]] == ["DatasetLibraryNode", "WdTaggerNode", "JoyCaptionNode"] and len(doc["edges"]) == 2,
          f"the steps become a chain after the dataset ({status} {doc})")
    tag = doc["nodes"][1]["params"]
    check(tag == {"folder": "/models/wd", "batch_size": 4, "threshold": 0.5, "max_length": 200, "channel": "tags", "overwrite": False, "limit": 5}
          and doc["nodes"][1]["title"] == "1. wd v3", f"a step carries the saved settings and what was chosen for it ({tag})")
    for options, why in (({"style": "x"}, "an option the model has not"), ({"folder": "/other"}, "a saved setting given as an option")):
        check(call("/graph", "POST", {"dataset": "toy", "steps": [{"captioner": "wd v3", "channel": "tags", "options": options}]})[0] == 422, f"{why} is refused")
    twice = [{"captioner": "wd v3", "channel": "text"}, {"captioner": "joy", "channel": "text"}]
    check(call("/graph", "POST", {"dataset": "toy", "steps": twice})[0] == 422, "two steps cannot write into one channel")
    for refused, why in (([], "no step"), ([{"captioner": "ghost", "channel": "text"}], "an unknown captioner"), ([{"captioner": "joy", "channel": "No Good"}], "a malformed channel")):
        check(call("/graph", "POST", {"dataset": "toy", "steps": refused})[0] == 422, f"{why} is refused")

    status, left = call("/joy", "DELETE")
    check(status == 200 and [c["name"] for c in left["captioners"]] == ["wd v3"] and call("/joy", "DELETE")[0] == 422, "a captioner is deleted once")
    finish()


if __name__ == "__main__":
    main()
