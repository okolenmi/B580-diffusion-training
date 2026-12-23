"""The universal saver (engine/savable.py): round trip, the refusals that make it safe to point at any folder, kind peeking, and Load's output typed by kind."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from engine.savable import Savable, SaveError, peek_kind, read, write
from storage.names import clean_name
from tests.support import check, raises, run


class Thing(Savable):
    KIND = "test_thing"

    def __init__(self, weights, settings, tag="step../3"):
        self.weights, self.settings, self.tag = weights, settings, tag

    def parts(self):
        return self.weights, self.settings

    @classmethod
    def from_parts(cls, tensors, settings):
        return cls(tensors, settings)

    def label(self):
        return self.tag


class Other(Savable):
    KIND = "test_other"

    def parts(self):
        return {}, {}

    @classmethod
    def from_parts(cls, _tensors, _settings):
        return cls()

    def label(self):
        return "other"


def saver() -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        thing = Thing({"w": torch.arange(6.0).reshape(2, 3)}, {"step": 3, "nested": {"a": [1, 2.5, None, "x"]}})
        path = write(thing, tmp / "out", "../../evil name")
        check(path.parent == tmp / "out" and path.name == "evil_name_step._3.safetensors", f"the name is cleaned and stays in the folder ({path.name})")
        back = read(path, Thing)
        check(torch.equal(back.weights["w"], thing.weights["w"]) and back.settings == thing.settings, "tensors and settings come back")
        raises(SaveError, lambda: write(thing, tmp / "out", "../../evil name"), "an existing file is not replaced", "exists")
        write(thing, tmp / "out", "../../evil name", overwrite=True)
        raises(SaveError, lambda: write(Thing({}, {"f": object()}), tmp, "x"), "settings that are not plain data are refused", "plain data")
        raises(SaveError, lambda: write(Thing({}, {"f": float("nan")}), tmp, "x"), "NaN in settings is refused", "plain data")
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
        raises(SaveError, lambda: read(path), "a file changed after writing fails its hash", "sha256")
        plain = write(thing, tmp / "out", "plain", hashed=False)
        check(not plain.with_name(plain.name + ".sha256").exists() and read(plain, Thing).settings == thing.settings, "without a hash no .sha256 is written and the file still reads")
        write(thing, tmp / "out", "plain", overwrite=True)
        write(thing, tmp / "out", "plain", overwrite=True, hashed=False)
        check(read(plain, Thing).settings == thing.settings, "an unhashed rewrite removes the old .sha256 instead of failing against it")
        (tmp / "pickle.safetensors").write_bytes(b"\x80\x04not safetensors")
        raises(Exception, lambda: read(tmp / "pickle.safetensors"), "something that is not safetensors is not read", "")
        link = tmp / "out" / "link.safetensors"
        link.symlink_to(path)
        raises(SaveError, lambda: write(Thing({}, {}, ""), tmp / "out", "link", overwrite=True), "a link is not written through", "link")
        check(clean_name("a/b\\c:d") == "a_b_c_d" and clean_name("...") == "file", "names lose separators and dots")
        check(peek_kind(path) == "test_thing", "the kind is peeked from a saved file's header (hash damage included)")
        check(peek_kind(tmp / "missing.safetensors") is None and peek_kind(tmp / "pickle.safetensors") is None,
              "a missing or foreign file peeks as an unknown kind")
        from nodes.model.load import LoadNode

        shaped = LoadNode.resolve({"path": str(path), "kind": ""})
        check(shaped.state == "ready" and shaped.outputs["item"].type is Thing, "Load types its item by the file's kind")
        check("test_thing" in shaped.inputs["kind"].choices, "Load offers the known kinds as choices for its kind field")
        check(LoadNode.resolve({"path": "", "kind": "test_thing"}).outputs["item"].type is Thing,
              "Load types its item by the kind field before a file is chosen")
        shaped = LoadNode.resolve({"path": "", "kind": "nope"})
        check(shaped.state == "error" and "unknown kind" in shaped.message, "Load refuses a kind it does not know")
        check(LoadNode.resolve({}).outputs == {} and LoadNode.resolve({}).state == "ready",
              "Load has no output until a kind or a recognized file says otherwise")
        shaped = LoadNode.resolve({"path": str(tmp / "missing.safetensors"), "kind": ""})
        check(shaped.state == "error" and "can't be recognized" in shaped.message and shaped.focus == "path",
              "an unrecognized path is an error on the node, not a silent Any")
        other = write(Other(), tmp, "other")
        shaped = LoadNode.resolve({"path": str(other), "kind": "test_thing"})
        check(shaped.state == "error" and "not the kind chosen" in shaped.message,
              "Load refuses a file whose kind disagrees with the kind field")
        check(LoadNode.resolve({"path": str(other), "kind": ""}).outputs["item"].type is Other,
              "Load types its item by the other file's kind too")


if __name__ == "__main__":
    run(saver)
