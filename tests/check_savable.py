"""The universal saver (engine/savable.py): round trip, and the refusals that make it safe to point at any folder."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from engine.savable import Savable, SaveError, clean_name, read, write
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
        (tmp / "pickle.safetensors").write_bytes(b"\x80\x04not safetensors")
        raises(Exception, lambda: read(tmp / "pickle.safetensors"), "something that is not safetensors is not read", "")
        link = tmp / "out" / "link.safetensors"
        link.symlink_to(path)
        raises(SaveError, lambda: write(Thing({}, {}, ""), tmp / "out", "link", overwrite=True), "a link is not written through", "link")
        check(clean_name("a/b\\c:d") == "a_b_c_d" and clean_name("...") == "file", "names lose separators and dots")


if __name__ == "__main__":
    run(saver)
