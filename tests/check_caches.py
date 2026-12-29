"""The trainer's memory parts: how the Cache Manager divides room between caches, and how captions too many for their cache are
encoded a window at a time, in the order the batches are served."""

from __future__ import annotations

from unittest import mock

from data.conditioning_cache import ConditioningCache
from engine import caches
from engine.caches import RESERVE_MB, CacheManager, CachePart, host_room_mb
from engine.conditioner import Conditioner
from engine.step.precompute import CaptionPrecompute
from graph.catalog import node_info
from graph.registry import NodeRegistry
from graph.resolve import resolve_node

from .check_engine import FakeKit
from .support import check, raises, run


class Sized(CachePart):
    def __init__(self, size_mb=None):
        self.size_mb = size_mb

    def open(self, run_, max_bytes):
        return lambda batch: None


def sockets():
    """A part can only be filled by wiring its node, so the editor must be given a socket for it."""
    registry = NodeRegistry(packages=("nodes",))
    classes, _ = registry.load()
    resolved = resolve_node(registry, "DiffusionTrainerNode", {})
    for info in (node_info(classes["DiffusionTrainerNode"]), resolved):
        labels = {p["name"]: p["label"] for p in info["inputs"] if p["name"].startswith("slot:")}
        check(labels == {"slot:budget": "Trainer Budget", "slot:caches": "Cache Manager", "slot:order": "Batch Order"},
              f"the trainer offers a socket for each part, named as the part's node is ({labels})")


def shares():
    def allot(sizes, budget, room):
        return CacheManager([Sized(s) for s in sizes]).allot(budget, room)

    check(allot([None], None, 3000) == [3000], "an adaptive cache takes what the host has room for")
    check(allot([None], 1000, 3000) == [1000] and allot([None], 5000, 3000) == [3000],
          "with a trainer budget it takes the smaller of the budget and the room")
    check(allot([400, None, None], 1000, None) == [400, 300, 300], "fixed caches come first and adaptive ones split the rest")
    check(allot([400, 100], None, None) == [400, 100], "fixed sizes need no reading of the host")
    check(allot([None], None, 0) == [64] and allot([None], 1000, 0) == [64], "a host short of room still gives an adaptive cache the minimum")
    raises(ValueError, lambda: allot([2000], 1000, 8000), "fixed sizes above the budget are refused", "may use")
    raises(ValueError, lambda: allot([990, None], 1000, None), "an adaptive cache with too little left is refused", "each needs")
    raises(ValueError, lambda: allot([None], None, None), "adaptive with nothing to size from is refused", "cannot be read")
    raises(ValueError, lambda: CacheManager([]), "a manager without caches is refused", "at least one")


def host_room():
    def room(free, held, ceiling):
        with mock.patch.object(caches, "available_mb", lambda: free), mock.patch.object(caches, "process_held_mb", lambda: held):
            return host_room_mb(ceiling)

    check(room(10000, 3000, None) == 10000 - RESERVE_MB, "without a ceiling: what is free less a reserve")
    check(room(10000, 3000, 4000) == 1000, "a RAM ceiling on the run leaves only what it has not used")
    check(room(1000, 3000, None) == 0 and room(None, None, 4000) is None, "never negative, and unknown when nothing can be read")


class Captions:
    """Six pictures with a caption each, read in the order of their names."""

    samples = [f"p{i}" for i in range(6)]

    def universe(self, epoch):
        return {self.prompt_at(sample, epoch) for sample in self.samples}

    def prompt_at(self, sample, epoch):
        return f"caption of {sample}"


class Stream:
    """Batches of two, served in order."""

    def upcoming(self, epoch, index):
        return Captions.samples[index * 2:]


def windows():
    kit = FakeKit()
    encoded: list[str] = []
    encode = kit.encode_text
    kit.encode_text = lambda prompts: (encoded.extend(prompts), encode(prompts))[1]

    def serve(room: int, epochs: int = 1, ahead: bool = True) -> list[int]:
        """How many prompts were encoded by the time each batch had arrived, with a cache that holds ``room`` of them."""
        encoded.clear()
        conditioner = Conditioner(ConditioningCache(kit, max_bytes=room * kit.bytes_per_prompt()), captions=Captions())
        precompute = CaptionPrecompute(conditioner, Stream(), ahead=ahead, task=lambda *a, **k: mock.MagicMock(), note=lambda *a, **k: None)
        counts = []
        for epoch in range(epochs):
            for index in range(3):
                batch = {"epoch": epoch, "index": index, "samples": Captions.samples[index * 2:index * 2 + 2]}
                precompute(batch)
                counts.append(len(encoded))
                conditioner.texts(batch["samples"], epoch)
                check(not ahead or room < len(batch["samples"]) or all(conditioner.cache.has(conditioner.captions.prompt_at(s, epoch)) for s in batch["samples"]),
                      f"room {room}: the captions of batch {index} are encoded before its step")
        return counts

    check(serve(10, epochs=2) == [6] * 6, "an epoch that fits is encoded at its first batch, and only once")
    check(serve(4, epochs=2) == [4, 4, 6, 10, 10, 12], "one that does not is encoded as far as the cache holds, again when a batch is missing")
    check(serve(1) == [2, 4, 6], "a window is never smaller than the batch that is arriving, even in a cache too small to keep it")
    check(serve(10, ahead=False) == [0, 0, 0], "without encoding ahead nothing is encoded before it is read")


if __name__ == "__main__":
    run(sockets, shares, host_room, windows)
