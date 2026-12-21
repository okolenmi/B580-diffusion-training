"""The part of a latent cache that needs no torch: its layout on disk, the name stored in it and the upkeep of its index."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from .ids import image_of

INDEX = "index.sqlite"
SHARDS = "shard_*.safetensors"
_SHARD_NUMBER = re.compile(r"shard_(\d+)\.safetensors$")

SCHEMA = """
create table if not exists meta(key text primary key, value text not null);
create table if not exists done(image text not null, policy text not null, crops integer not null,
    primary key(image, policy));
create table if not exists entries(sample text not null, policy text not null, shard text not null,
    h integer not null, w integer not null, primary key(sample, policy));
"""


def next_shard_name(folder: str | Path) -> str:
    """One past the highest number in use: shards may be deleted, so counting them would name one that exists."""
    numbers = [int(m.group(1)) for p in Path(folder).glob(SHARDS) if (m := _SHARD_NUMBER.search(p.name))]
    return f"shard_{max(numbers, default=-1) + 1:05d}.safetensors"


def cache_label(folder: str | Path) -> str:
    """The readable name stored with one cache, or "" when it has none or its index cannot be read (a damaged cache must
    stay listable so it can be deleted)."""
    index = Path(folder) / INDEX
    if not index.is_file():
        return ""
    try:
        db = sqlite3.connect(index)
        try:
            return dict(db.execute("select key, value from meta")).get("label", "")
        finally:
            db.close()
    except sqlite3.Error:
        return ""


class CacheIndex:
    """The index of an existing cache. ``sqlite3.Error`` from any call means it is damaged."""

    def __init__(self, folder: str | Path):
        path = Path(folder) / INDEX
        if not path.is_file():
            raise sqlite3.OperationalError(f"{folder} has no index")
        self._db = sqlite3.connect(path)

    def close(self) -> None:
        self._db.close()

    def entries(self) -> list[tuple[str, str, str]]:
        """``(sample, policy, shard)`` of every stored latent."""
        return self._db.execute("select sample, policy, shard from entries").fetchall()

    def forget(self, samples: Iterable[tuple[str, str]]) -> None:
        """Remove ``(sample, policy)`` entries and the "done" mark of their images, so the next build encodes them again."""
        rows = list(samples)
        self._db.executemany("delete from entries where sample=? and policy=?", rows)
        self._db.executemany("delete from done where image=? and policy=?", {(image_of(sample), policy) for sample, policy in rows})
        self._db.commit()
