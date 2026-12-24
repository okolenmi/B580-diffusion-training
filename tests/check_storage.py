"""The storage primitives (storage/): a file is either whole or absent, a fingerprint equals what ``hashlib`` makes of the same bytes, and a record has one plain form.

The digest checks use ``hashlib`` directly as the oracle in the exact forms the project already persisted (latent cache ids, conditioning keys, app graph hashes, resume
identities): a change here would silently orphan stored caches and published apps.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import torch

from storage.atomic import AtomicFile
from storage.digest import Digest
from storage.record import HIDDEN, Plain, Record, short_repr
from storage.tensors import TensorFile
from storage.text import items
from tests.support import check, raises, run


@dataclass(frozen=True)
class Card(Record):
    name: str
    tags: tuple = ()
    where: Path | None = None
    secret: str = field(default="", metadata=HIDDEN)


def files_in(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def atomic_write():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        target = folder / "deep" / "er" / "out.json"
        AtomicFile(target).write_json({"b": 1, "a": [2, 3]}, sort_keys=True, indent=2)
        check(json.loads(target.read_text(encoding="utf-8")) == {"a": [2, 3], "b": 1} and target.read_text().startswith('{\n  "a"'),
              "write_json passes its options to json.dumps and creates missing folders")
        check(files_in(target.parent) == ["out.json"], "no temporary file is left behind")
        AtomicFile(target).write_text("text é")
        AtomicFile(target.with_name("raw.bin")).write_bytes(b"\x00\x01")
        check(target.read_text(encoding="utf-8") == "text é" and target.with_name("raw.bin").read_bytes() == b"\x00\x01", "text and bytes are written as given")

        seen = {}

        def writer(temporary: Path) -> None:
            seen["name"], seen["target_then"] = temporary.name, target.read_text(encoding="utf-8")
            temporary.write_text("new")

        AtomicFile(target).write_with(writer)
        check(seen["target_then"] == "text é" and target.read_text() == "new", "the target keeps its old content until the temporary file is complete")
        check(seen["name"].startswith("out.json.") and seen["name"].endswith(".tmp"),
              "a temporary name starts with the target's name and ends in .tmp (name-prefix cleaners still find it, extension globs do not)")
        names = []
        AtomicFile(target).write_with(lambda t: (names.append(t.name), t.write_text("x"))[0])
        check(names[0] != seen["name"], "two writes use different temporary names")

        def failing(temporary: Path) -> None:
            temporary.write_text("half")
            raise RuntimeError("disk full")

        raises(RuntimeError, lambda: AtomicFile(target).write_with(failing), "a failing writer's error reaches the caller", "disk full")
        check(target.read_text() == "x" and files_in(target.parent) == ["out.json", "raw.bin"], "after a failure the earlier file is intact and the temporary file is gone")
        fresh = folder / "fresh.txt"
        raises(RuntimeError, lambda: AtomicFile(fresh).write_with(failing), "a failure while creating a file", "disk full")
        check(not fresh.exists() and not any(p.name.startswith("fresh") for p in folder.iterdir()), "a failed first write leaves nothing under the name or beside it")


def atomic_durable():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "state.bin"
        calls = []
        real = os.fsync
        os.fsync = lambda fd: calls.append(fd) or real(fd)
        try:
            AtomicFile(target).write_bytes(b"a")
            plain = len(calls)
            AtomicFile(target, durable=True).write_bytes(b"b")
            durable = len(calls) - plain
        finally:
            os.fsync = real
        check(plain == 0, "a plain write does not flush to disk")
        check(durable == 2 and target.read_bytes() == b"b", "a durable write flushes the file and its folder")


def digest_matches_hashlib():
    value = {"layout": [["a.weight", [4, 4], "F16"]], "spec": {"scale": 0.5, "name": "é"}, "z": None}
    check(Digest().add_text("a prompt é").hex() == hashlib.sha256("a prompt é".encode()).hexdigest(), "text: the conditioning store's key")
    check(Digest().add_json(value).hex(16) == hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16],
          "json: the default form (latent cache identities, resume identities)")
    check(Digest().add_json(value, compact=True).hex() == hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")).hexdigest(),
          "json, compact: the form the published apps' graph hashes were made in")
    odd = {"path": Path("a/b"), "n": 3}
    check(Digest().add_json(odd, default=str).hex(16) == hashlib.sha256(json.dumps(odd, sort_keys=True, default=str).encode()).hexdigest()[:16],
          "json with default=str: what cannot be written is converted")
    check(Digest().add_json(value).hex(16) != Digest().add_json(value, compact=True).hex(16), "the two JSON forms are different fingerprints")
    chained = Digest().add_json(value).add(b"\x01\x02").add_text("tail")
    plain = hashlib.sha256(json.dumps(value, sort_keys=True).encode())
    plain.update(b"\x01\x02")
    plain.update(b"tail")
    check(chained.hex() == plain.hexdigest() and chained.raw() == plain.digest(), "pieces are hashed in the order they were added; raw() is the binary digest")
    check(len(Digest().hex(8)) == 8 and Digest().hex() == hashlib.sha256().hexdigest(), "hex(length) cuts to its first characters")


def digest_of_files():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "big.bin"
        data = os.urandom((1 << 20) * 2 + 12345)
        path.write_bytes(data)
        check(Digest().add_file(path).hex() == hashlib.sha256(data).hexdigest(), "a file bigger than one read block")
        check(Digest().add_text("head").add_file(path).hex() == hashlib.sha256(b"head" + data).hexdigest(), "a file after other pieces")
        empty = Path(tmp) / "empty"
        empty.write_bytes(b"")
        check(Digest().add_file(empty).hex() == hashlib.sha256().hexdigest(), "an empty file")


def records():
    card = Card("a", ("x", "y"), Path("/p"), "s")
    plain = card.as_dict()
    check(plain == {"name": "a", "tags": ["x", "y"], "where": str(Path("/p"))}, "a record's plain form is its fields, hidden ones left out")
    check(Card.from_dict({**plain, "added_later": 1}) == Card("a", ("x", "y"), str(Path("/p"))), "and comes back, unknown keys ignored")
    handle = object()
    check(Plain()(handle) is handle, "an exact converter passes an unknown value on, so that writing it fails")
    bounded = Plain(max_depth=1, max_items=2, unknown=short_repr)
    check(bounded(Card("a", (handle, 1, 2))) == {"name": "a", "tags": [short_repr(handle), 1]}, "the bounds and the description reach inside a record")
    check(bounded({"a": [[0]]}) == {"a": ["[0]"]}, "what lies too deep is described")


def tensor_files():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        target = folder / "t.safetensors"
        base = torch.arange(12.0).reshape(3, 4)
        view = base.t()  # not contiguous
        grad = torch.ones(2, requires_grad=True) * 2
        written = TensorFile.write(target, {"view": view, "grad": grad}, {"info": '{"k": 1}'}, digest=True)
        back = TensorFile.read(target)
        check(torch.equal(back["view"], view) and torch.equal(back["grad"], grad.detach()), "non-contiguous and grad-carrying tensors are stored as their values")
        check(TensorFile.metadata(target) == {"info": '{"k": 1}'}, "metadata round-trips")
        check(written.path == target and written.size == target.stat().st_size and written.sha256 == Digest().add_file(target).hex(), "Written reports the final file's size and sha256")
        check(files_in(folder) == ["t.safetensors"], "no temporary file is left behind")
        check(TensorFile.write(target, {"a": base}).sha256 is None and TensorFile.metadata(target) == {}, "no digest unless asked for; no metadata reads as empty")
        before = target.read_bytes()
        raises(Exception, lambda: TensorFile.write(target, {"bad": "not a tensor"}), "a write that cannot be completed raises")
        check(target.read_bytes() == before and files_in(folder) == ["t.safetensors"], "a failed tensor write leaves the earlier file and no temporary file")
        durable = TensorFile.write(folder / "d.safetensors", {"a": base}, durable=True)
        check(torch.equal(TensorFile.read(durable.path)["a"], base), "a durable tensor write is readable")
        TensorFile.write(folder / "p.safetensors", {"te.a.weight": torch.ones(2), "te.b.weight": torch.zeros(2), "other.n": torch.arange(3)})
        got = TensorFile.read(folder / "p.safetensors", "te.", exclude=("b.",), dtype=torch.float16)
        check(list(got) == ["a.weight"] and got["a.weight"].dtype == torch.float16, "a read slices by prefix, excludes sub-prefixes and casts")
        check(TensorFile.read(folder / "p.safetensors", "other.", dtype=torch.float16)["n"].dtype == torch.int64, "only floating tensors are cast")


def text_lists():
    check(items("a, b c,\n d ,") == ("a", "b c", "d"), "entries are split at commas and lines, stripped, empty ones left out")
    check(items("1|2", int, separators="|") == (1, 2) and items(None) == (), "another separator and a conversion; no text is no entries")


if __name__ == "__main__":
    run(atomic_write, atomic_durable, digest_matches_hashlib, digest_of_files, records, tensor_files, text_lists)
