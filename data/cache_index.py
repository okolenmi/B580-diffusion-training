"""The part of a latent cache that needs no torch: its index, the names of its shards and the upkeep of both."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path

from storage.sqlite import SqliteFile

from .ids import image_of

INDEX = "index.sqlite"
SHARDS = "shard_*.safetensors"
_SHARD_NUMBER = re.compile(r"shard_(\d+)\.safetensors$")


class CacheIndex(SqliteFile):
    """``<folder>/index.sqlite``: what the cache is, which shard holds each sample and which images are complete.

    ``sqlite3.Error`` from any call means the index is damaged.
    """

    SCHEMA = """
    create table if not exists meta(key text primary key, value text not null);
    create table if not exists done(image text not null, policy text not null, crops integer not null,
        primary key(image, policy));
    create table if not exists entries(sample text not null, policy text not null, shard text not null,
        h integer not null, w integer not null, primary key(sample, policy));
    """
    THREADED = True  # a build writes while the loader thread reads

    def __init__(self, folder: str | Path, *, create: bool = False):
        self.folder = Path(folder)
        super().__init__(self.folder / INDEX, create=create)

    def meta(self) -> dict[str, str]:
        with self._lock:
            return dict(self._db.execute("select key, value from meta"))

    def describe(self, values: Mapping[str, str]) -> None:
        """Record what the cache holds; done once, when it is made."""
        with self._lock:
            self._db.executemany("insert into meta values(?,?)", list(values.items()))
            self._db.commit()

    def done(self, policy: str) -> set[str]:
        """The images whose every crop is stored for ``policy``."""
        with self._lock:
            return {r[0] for r in self._db.execute("select image from done where policy=?", (policy,))}

    def next_shard(self) -> str:
        """One past the highest number in use: shards may be deleted, so counting them would name one that exists."""
        numbers = [int(m.group(1)) for p in self.folder.glob(SHARDS) if (m := _SHARD_NUMBER.search(p.name))]
        return f"shard_{max(numbers, default=-1) + 1:05d}.safetensors"

    def add(self, policy: str, shard: str, shapes: Mapping[str, tuple[int, int]], crops_of: Mapping[str, int]) -> None:
        """Enter the samples (name -> latent height and width) of one written shard. ``crops_of`` says how many samples make an
        image complete."""
        by_image: dict[str, int] = {}
        for sample in shapes:
            by_image[image_of(sample)] = by_image.get(image_of(sample), 0) + 1
        with self._lock:
            self._db.executemany("insert or replace into entries values(?,?,?,?,?)",
                                 [(sample, policy, shard, h, w) for sample, (h, w) in shapes.items()])
            # An image counts as done only when all of its crops landed in the index.
            for image, count in by_image.items():
                stored = self._db.execute("select count(*) from entries where policy=? and (sample=? or sample like ?)",
                                          (policy, image, image + "#%")).fetchone()[0]
                if stored >= crops_of.get(image, count):
                    self._db.execute("insert or replace into done values(?,?,?)", (image, policy, stored))
            self._db.commit()

    def entries(self) -> list[tuple[str, str, str]]:
        """``(sample, policy, shard)`` of every stored latent."""
        with self._lock:
            return self._db.execute("select sample, policy, shard from entries").fetchall()

    def located(self, policy: str) -> dict[str, tuple[str, tuple[int, int]]]:
        """Sample -> (shard, latent height and width) of everything stored for ``policy``."""
        with self._lock:
            rows = self._db.execute("select sample, shard, h, w from entries where policy=?", (policy,)).fetchall()
        return {sample: (shard, (h, w)) for sample, shard, h, w in rows}

    def forget(self, samples: Iterable[tuple[str, str]]) -> None:
        """Remove ``(sample, policy)`` entries and the "done" mark of their images, so the next build encodes them again."""
        rows = list(samples)
        with self._lock:
            self._db.executemany("delete from entries where sample=? and policy=?", rows)
            self._db.executemany("delete from done where image=? and policy=?", {(image_of(sample), policy) for sample, policy in rows})
            self._db.commit()


def cache_label(folder: str | Path) -> str:
    """The readable name stored with one cache, or "" when it has none or its index cannot be read (a damaged cache must
    stay listable so it can be deleted)."""
    try:
        with CacheIndex(folder) as index:
            return index.meta().get("label", "")
    except sqlite3.Error:
        return ""
