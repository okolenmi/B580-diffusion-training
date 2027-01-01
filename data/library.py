"""The image library: images and their captions, independent of any model.

One SQLite file per library. Images are identified by content hash (``ids.hash_file``), so moving a
folder or re-ingesting keeps captions and latent caches attached. Captions live in *channels*
a list each library keeps for itself (``channels``), so a captioner can write one channel without
overwriting another. An image may also carry *scores*: numbers in named channels (``set_scores``) for what a number can say about it.
An image may also carry a *noise range*: the part of the noise scale it should teach
(``0`` pure noise ... ``1`` clean image; no row means all of it). ``ImageSet`` is an immutable snapshot that
the rest of the pipeline reads.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable, Iterable, Mapping

from storage.sqlite import SqliteFile

from .ids import hash_file
from .channels import channel_name, is_channel_name

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_CHANNEL = "text"  # what a plain ``a.txt`` sidecar holds
DEFAULT_SET = "all"
TAG_SPLIT = re.compile(r"\s*,\s*")
COVERAGE_BINS = 20  # equal parts of the noise scale the coverage of the ranges is counted in

_SCHEMA = """
create table if not exists images(
    id text primary key, path text not null, width integer not null, height integer not null,
    bytes integer not null, added real not null);
create table if not exists captions(
    id text not null references images(id) on delete cascade, channel text not null, text text not null,
    primary key(id, channel));
create table if not exists ranges(
    id text primary key references images(id) on delete cascade, low real not null, high real not null);
create table if not exists scores(
    id text not null references images(id) on delete cascade, channel text not null, value real not null,
    primary key(id, channel));
create table if not exists sets(name text primary key);
create table if not exists channels(name text primary key);
create table if not exists members(
    set_name text not null references sets(name) on delete cascade,
    id text not null references images(id) on delete cascade, primary key(set_name, id));
"""


def split_tags(caption: str) -> list[str]:
    return [t for t in TAG_SPLIT.split(caption.strip()) if t]


@dataclass(frozen=True)
class ImageSet:
    """Metadata only: no pixels, no latents. ``captions[channel][id]`` may be missing or empty."""

    ids: tuple[str, ...]
    paths: Mapping[str, str]
    sizes: Mapping[str, tuple[int, int]]  # (width, height)
    captions: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)  # image id -> (low, high) clean fraction; absent = the whole scale
    dataset: str = ""  # the library the images belong to, so a node that writes beside them need not ask for it again
    scores: Mapping[str, Mapping[str, float]] = field(default_factory=dict)  # channel -> image id -> number (how bright, how well drawn, ...); absent = unscored

    def __len__(self) -> int:
        return len(self.ids)

    def caption(self, image_id: str, channel: str = "text") -> str:
        return self.captions.get(channel, {}).get(image_id, "")


@dataclass(frozen=True)
class IngestResult:
    added: int
    known: int
    skipped: list[tuple[str, str]]  # (path, reason)


SCHEMA_VERSION = 3  # raise it when _SCHEMA gains a table; a library older than this is brought up to date the next time it is opened
COMMIT_EVERY = 0.5  # seconds: an import releases the write lock this often, so the page can go on reading and writing while it runs


class ImageLibrary(SqliteFile):
    SCHEMA = _SCHEMA
    VERSION = SCHEMA_VERSION

    def _configure(self) -> None:
        self._db.execute("pragma foreign_keys = on")

    def _upgrade(self) -> None:
        self._db.execute("pragma journal_mode = wal")  # readers never wait for a writer, and the setting stays with the file
        super()._upgrade()
        self._db.execute("insert or ignore into sets(name) values(?)", (DEFAULT_SET,))
        self._db.execute("insert or ignore into members select ?, id from images", (DEFAULT_SET,))  # the default set holds every image; pictures imported into another set once missed it

        # A library from before channels were listed has the ones its captions are in.
        self._db.execute("insert or ignore into channels select channel from captions group by channel "
                         "order by case channel when 'text' then 0 when 'tags' then 1 else 2 end, channel")

    def channels(self) -> list[str]:
        """This library's caption channels, oldest first."""
        return [name for name, in self._db.execute("select name from channels order by rowid")]

    def _known_channel(self, channel: str) -> str:
        if channel not in self.channels():
            raise ValueError(f"unknown caption channel {channel!r}; this dataset has {', '.join(self.channels()) or 'none'}")
        return channel

    def _declare_channel(self, channel: str) -> None:
        self._db.execute("insert or ignore into channels values(?)", (channel_name(channel),))

    def add_channel(self, channel: str) -> None:
        self._declare_channel(channel)
        self._db.commit()

    def rename_channel(self, channel: str, new: str) -> None:
        """Give a channel another name, keeping its captions and its place in the list."""
        self._known_channel(channel)
        if channel_name(new) == channel:
            return
        if new in self.channels():
            raise ValueError(f"this dataset already has a channel {new!r}")
        with self._db as db:
            db.execute("update channels set name=? where name=?", (new, channel))
            db.execute("update captions set channel=? where channel=?", (new, channel))

    def delete_channel(self, channel: str) -> int:
        """Remove a channel and its captions; returns how many captions held text."""
        self._known_channel(channel)
        with self._db as db:
            lost = db.execute("select count(*) from captions where channel=? and trim(text) != ''", (channel,)).fetchone()[0]
            db.execute("delete from captions where channel=?", (channel,))
            db.execute("delete from channels where name=?", (channel,))
        return lost

    def _sidecars(self, images: list[Path]) -> dict[Path, list[tuple[str, Path]]]:
        """Per image, its ``(channel, file)`` sidecars: ``a.txt`` is the default channel, ``a.<name>.txt`` channel ``name``."""
        stems = {p.with_suffix("") for p in images}
        by_stem: dict[Path, list[tuple[str, Path]]] = {}
        for folder in {p.parent for p in images}:
            for file in sorted(folder.glob("*.txt")):
                base = file.with_suffix("")
                if base in stems:  # also when the name has a dot: it is that image's own caption
                    by_stem.setdefault(base, []).append((DEFAULT_CHANNEL, file))
                elif base.with_suffix("") in stems and is_channel_name(base.suffix[1:]):
                    by_stem.setdefault(base.with_suffix(""), []).append((base.suffix[1:], file))
        return {p: by_stem.get(p.with_suffix(""), []) for p in images}

    def ingest(self, folder: str | Path, *, set_name: str = DEFAULT_SET, recursive: bool = True,
               progress: Callable[[int, int], None] | None = None) -> IngestResult:
        """Register every image under ``folder`` and read sidecar captions (``a.txt``, ``a.<channel>.txt``).

        Captions already in the library are replaced only by a sidecar that exists; an image without
        sidecars keeps whatever it had.
        """
        from .images import image_size

        root = Path(folder)
        files = sorted(p for p in (root.rglob("*") if recursive else root.glob("*"))
                       if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        self._db.execute("insert or ignore into sets(name) values(?)", (set_name,))
        added = known = 0
        skipped: list[tuple[str, str]] = []
        released = time.monotonic()
        sidecars = self._sidecars(files)
        for n, file in enumerate(files, 1):
            try:
                image_id = hash_file(file)
                exists = self._db.execute("select 1 from images where id=?", (image_id,)).fetchone()
                if exists:
                    known += 1
                    self._db.execute("update images set path=? where id=?", (str(file), image_id))
                else:
                    width, height = image_size(file)
                    self._db.execute("insert into images values(?,?,?,?,?,?)",
                                     (image_id, str(file), width, height, file.stat().st_size, time.time()))
                    added += 1
                for channel, sidecar in sidecars[file]:
                    self.set_caption(image_id, sidecar.read_text(encoding="utf-8").strip(), channel, commit=False)
                self._db.execute("insert or ignore into members values(?,?)", (set_name, image_id))
                self._db.execute("insert or ignore into members values(?,?)", (DEFAULT_SET, image_id))
            except Exception as exc:  # one unreadable image must not stop the folder
                skipped.append((str(file), f"{type(exc).__name__}: {exc}"))
            if time.monotonic() - released >= COMMIT_EVERY:  # hashing a folder takes long; the write lock must not be held for all of it
                self._db.commit()
                released = time.monotonic()
            if progress:
                progress(n, len(files))
        self._db.commit()
        return IngestResult(added, known, skipped)

    def set_caption(self, image_id: str, text: str, channel: str = DEFAULT_CHANNEL, *, commit: bool = True) -> None:
        """Writing to a channel the library does not have yet adds it."""
        self._declare_channel(channel)
        self._db.execute("insert into captions values(?,?,?) on conflict(id, channel) do update set text=excluded.text",
                         (image_id, channel, text))
        if commit:
            self._db.commit()

    def set_scores(self, channel: str, values: Mapping[str, float]) -> int:
        """Write one number per image into a score channel (replacing what the images had there); returns how many were written."""
        channel_name(channel)
        known = {i for i, in self._db.execute("select id from images")}
        rows = [(i, channel, float(v)) for i, v in values.items() if i in known]
        with self.transaction() as db:
            db.executemany("insert into scores values(?,?,?) on conflict(id, channel) do update set value=excluded.value", rows)
        return len(rows)

    def commit(self) -> None:
        self._db.commit()

    def sets(self) -> list[str]:
        return [r[0] for r in self._db.execute("select name from sets order by name")]

    # ----- reading for a browser -----

    def count(self, set_name: str = DEFAULT_SET, *, query: str = "", missing: str = "") -> int:
        where, args = self._filter(set_name, query, missing)
        return self._db.execute(f"select count(*) from images i {where}", args).fetchone()[0]

    def page(self, set_name: str = DEFAULT_SET, *, query: str = "", missing: str = "", offset: int = 0, limit: int = 60) -> list[dict]:
        """Images of one set, newest ingest first, each with its captions and the sets it is in (besides ``all``).

        ``query`` matches any caption or the path; ``missing`` keeps only images without a caption in that channel.
        """
        where, args = self._filter(set_name, query, missing)
        rows = self._db.execute(
            f"select i.id, i.path, i.width, i.height, i.bytes from images i {where} order by i.added desc, i.id limit ? offset ?",
            (*args, limit, offset)).fetchall()
        return self._describe(rows)

    def items(self, ids: Iterable[str]) -> list[dict]:
        """The same description as ``page`` gives, for the given ids, in the order given; unknown ids are left out."""
        wanted = list(dict.fromkeys(ids))
        rows = {r[0]: r for r in self._db.execute(
            f"select id, path, width, height, bytes from images where id in ({','.join('?' * len(wanted))})", wanted)} if wanted else {}
        return self._describe([rows[i] for i in wanted if i in rows])

    def _describe(self, rows: list) -> list[dict]:
        marks = {r[0]: [r[1], r[2]] for r in self._db.execute(
            f"select id, low, high from ranges where id in ({','.join('?' * len(rows))})", [r[0] for r in rows])} if rows else {}
        caps: dict[str, dict[str, str]] = {r[0]: {} for r in rows}
        for image_id, channel, text in self._db.execute(
                f"select id, channel, text from captions where id in ({','.join('?' * len(rows))})", [r[0] for r in rows]) if rows else ():
            caps[image_id][channel] = text
        scores: dict[str, dict[str, float]] = {r[0]: {} for r in rows}
        for image_id, channel, value in self._db.execute(
                f"select id, channel, value from scores where id in ({','.join('?' * len(rows))}) order by channel", [r[0] for r in rows]) if rows else ():
            scores[image_id][channel] = value
        member_of: dict[str, list[str]] = {r[0]: [] for r in rows}
        for image_id, name in self._db.execute(
                f"select id, set_name from members where set_name != ? and id in ({','.join('?' * len(rows))}) order by set_name",
                [DEFAULT_SET, *member_of]) if rows else ():
            member_of[image_id].append(name)
        return [{"id": i, "path": p, "width": w, "height": h, "bytes": b, "captions": caps[i], "sets": member_of[i], "range": marks.get(i), "scores": scores[i]}
                for i, p, w, h, b in rows]

    def set_ranges(self, ids: Iterable[str], low: float | None, high: float | None = None) -> int:
        """Give images a noise range (``low`` and ``high`` as the clean fraction, ``0`` pure noise to ``1`` clean); ``low`` None, or the whole
        scale, takes it away. Returns how many images were touched."""
        ids = list(ids)
        if low is None or (low <= 0.0 and (high is None or high >= 1.0)):
            with self.transaction() as db:
                db.executemany("delete from ranges where id=?", [(i,) for i in ids])
        else:
            high = 1.0 if high is None else high
            if not 0.0 <= low < high <= 1.0:
                raise ValueError(f"a noise range needs 0 <= low < high <= 1, got {low} and {high}")
            with self.transaction() as db:
                db.executemany("insert into ranges values(?,?,?) on conflict(id) do update set low=excluded.low, high=excluded.high",
                               [(i, low, high) for i in ids])
        return len(ids)

    def noise_coverage(self, set_name: str = DEFAULT_SET) -> dict:
        """How many images of a set teach each part of the noise scale: ``bins`` equal parts, from pure noise to clean, with the number
        of images whose range covers the middle of the part; ``ranged`` is how many images have a range at all."""
        total, = self._db.execute("select count(*) from members where set_name=?", (set_name,)).fetchone()
        rows = self._db.execute("select r.low, r.high from ranges r join members m on m.id=r.id where m.set_name=?", (set_name,)).fetchall()
        centers = [(k + 0.5) / COVERAGE_BINS for k in range(COVERAGE_BINS)]
        return {"images": total, "ranged": len(rows),
                "bins": [total - sum(1 for low, high in rows if not low <= c <= high) for c in centers]}

    def files(self) -> list[tuple[str, str, int, int, int]]:
        """``(id, path, width, height, bytes)`` of every image, as recorded when it was added."""
        return self._db.execute("select id, path, width, height, bytes from images order by path, id").fetchall()

    def relocate(self, image_id: str, path: str | Path) -> None:
        """Point an image at another file holding the same content."""
        with self.transaction() as db:
            db.execute("update images set path=? where id=?", (str(path), image_id))

    def replace_content(self, image_id: str) -> str:
        """The file at an image's path was changed: register what it holds now under its own id, with the old image's captions, noise
        range, scores and sets (an image already known by that id keeps its own and only gains the sets). Returns the new id."""
        from .images import image_size

        path = self.path_of(image_id)
        if path is None:
            raise LookupError(f"no image {image_id!r}")
        new_id = hash_file(path)
        if new_id == image_id:
            return new_id
        width, height = image_size(path)
        with self.transaction():
            added = self._db.execute("insert or ignore into images select ?, path, ?, ?, ?, added from images where id=?",
                                     (new_id, width, height, Path(path).stat().st_size, image_id)).rowcount
            if added:
                for table in ("captions", "ranges", "scores"):
                    self._db.execute(f"update {table} set id=? where id=?", (new_id, image_id))
            else:
                self._db.execute("update images set path=? where id=?", (path, new_id))
            self._db.execute("insert or ignore into members select set_name, ? from members where id=?", (new_id, image_id))
            self._db.execute("delete from images where id=?", (image_id,))
        return new_id

    def path_of(self, image_id: str) -> str | None:
        row = self._db.execute("select path from images where id=?", (image_id,)).fetchone()
        return row[0] if row else None

    def _filter(self, set_name: str, query: str, missing: str = "") -> tuple[str, list]:
        where, args = "join members m on m.id=i.id where m.set_name=?", [set_name]
        if missing:
            self._known_channel(missing)
            where += " and not exists(select 1 from captions c where c.id=i.id and c.channel=? and trim(c.text) != '')"
            args.append(missing)
        if query.strip():
            like = f"%{query.strip()}%"
            where += " and (i.path like ? or exists(select 1 from captions c where c.id=i.id and c.text like ?))"
            args += [like, like]
        return where, args

    def ids(self, set_name: str = DEFAULT_SET, *, query: str = "", missing: str = "") -> list[str]:
        where, args = self._filter(set_name, query, missing)
        return [r[0] for r in self._db.execute(f"select i.id from images i {where} order by i.added desc, i.id", args)]

    def select(self, ids: Iterable[str] | None = None, set_name: str = DEFAULT_SET, *, query: str = "", missing: str = "") -> list[str]:
        """The images an operation works on: ``ids`` when given (those the library has, in the order given), else what the set and filters select."""
        if ids is None:
            return self.ids(set_name, query=query, missing=missing)
        known = {i for i, in self._db.execute("select id from images")}
        return [i for i in dict.fromkeys(ids) if i in known]

    def uncaptioned(self, ids: Iterable[str]) -> dict[str, int]:
        """Per caption channel, how many of ``ids`` have no caption there."""
        wanted = set(ids)
        filled = {channel: set() for channel in self.channels()}
        for image_id, channel in self._db.execute("select id, channel from captions where trim(text) != ''"):
            filled[channel].add(image_id)
        return {channel: len(wanted - have) for channel, have in filled.items()}

    def shapes(self, set_name: str = DEFAULT_SET, *, query: str = "", missing: str = "") -> list[tuple[str, float]]:
        """Every selected image as ``(id, width / height)``, in the order of ``ids``: enough to lay a whole set out before any of it is loaded."""
        where, args = self._filter(set_name, query, missing)
        return [(i, w / max(h, 1)) for i, w, h in self._db.execute(f"select i.id, i.width, i.height from images i {where} order by i.added desc, i.id", args)]

    def stats(self) -> dict:
        images, = self._db.execute("select count(*) from images").fetchone()
        sets = {n: c for n, c in self._db.execute("select set_name, count(*) from members group by set_name")}
        captioned = {ch: n for ch, n in self._db.execute("select channel, count(*) from captions where trim(text) != '' group by channel")}
        total_bytes, = self._db.execute("select coalesce(sum(bytes), 0) from images").fetchone()
        shape = {k: n for k, n in self._db.execute(
            "select case when width*10 < height*9 then 'portrait' when width*9 > height*10 then 'landscape' else 'square' end, count(*) "
            "from images group by 1")}
        covers = [r[0] for r in self._db.execute("select id from images order by added desc, id limit 4")]
        return {"images": images, "bytes": total_bytes, "sets": {n: sets.get(n, 0) for n in self.sets()}, "captioned": captioned, "channels": self.channels(),
                "orientation": {k: shape.get(k, 0) for k in ("portrait", "square", "landscape")}, "covers": covers,
                "noise": self.noise_coverage()}

    # ----- editing -----

    def edit_captions(self, ids: Iterable[str], channel: str, mode: str, text: str = "", find: str = "") -> int:
        """Change one channel of many images: ``set`` | ``prepend`` | ``append`` | ``replace`` (``find`` -> ``text``) | ``clear``.

        ``prepend`` / ``append`` skip an image that already has the text there, so repeating a trigger word is harmless.
        """
        if mode not in ("set", "prepend", "append", "replace", "clear"):
            raise ValueError(f"unknown caption edit {mode!r}")
        if mode in ("set", "prepend", "append"):
            self._declare_channel(channel)  # these can start a channel; the others change what is there
        else:
            self._known_channel(channel)
        changed = 0
        for image_id in ids:
            row = self._db.execute("select text from captions where id=? and channel=?", (image_id, channel)).fetchone()
            old = row[0] if row else ""
            if mode == "set": new = text
            elif mode == "clear": new = ""
            elif mode == "replace": new = old.replace(find, text) if find else old
            elif mode == "prepend": new = old if old.startswith(text) else f"{text}{', ' if old and text else ''}{old}"
            else: new = old if old.endswith(text) else f"{old}{', ' if old and text else ''}{text}"
            if new != old:
                self.set_caption(image_id, new, channel, commit=False)
                changed += 1
        self._db.commit()
        return changed

    def remove(self, ids: Iterable[str], set_name: str | None = None) -> int:
        """Take images out of one set, or out of the library when ``set_name`` is None (their files stay on disk)."""
        ids = list(ids)
        with self.transaction() as db:
            if set_name in (None, DEFAULT_SET):
                db.executemany("delete from images where id=?", [(i,) for i in ids])
            else:
                db.executemany("delete from members where set_name=? and id=?", [(set_name, i) for i in ids])
        return len(ids)

    def add_to_set(self, set_name: str, ids: Iterable[str]) -> int:
        with self.transaction() as db:
            db.execute("insert or ignore into sets(name) values(?)", (set_name,))
            db.executemany("insert or ignore into members values(?,?)", [(set_name, i) for i in ids])
        return self._db.execute("select count(*) from members where set_name=?", (set_name,)).fetchone()[0]

    def delete_set(self, set_name: str) -> None:
        if set_name == DEFAULT_SET:
            raise ValueError(f"the {DEFAULT_SET!r} set holds every image and cannot be deleted")
        with self.transaction() as db:
            db.execute("delete from sets where name=?", (set_name,))

    def snapshot(self, set_name: str = DEFAULT_SET, *, min_side: int = 0, caption_required: Iterable[str] = (), only: Iterable[str] | None = None) -> ImageSet:
        """An immutable ``ImageSet`` of one set, optionally filtered by size, to the images with a caption in every channel of ``caption_required``,
        or to the ids of ``only``."""
        rows = self._db.execute(
            "select i.id, i.path, i.width, i.height from images i join members m on m.id=i.id "
            "where m.set_name=? and min(i.width, i.height) >= ? order by i.id", (set_name, min_side)).fetchall()
        caps: dict[str, dict[str, str]] = {c: {} for c in self.channels()}
        for image_id, channel, text in self._db.execute(
                "select c.id, c.channel, c.text from captions c join members m on m.id=c.id where m.set_name=?",
                (set_name,)):
            caps[channel][image_id] = text
        if only is not None:
            wanted = set(only)
            rows = [r for r in rows if r[0] in wanted]
        for channel in caption_required:
            self._known_channel(channel)
            rows = [r for r in rows if caps[channel].get(r[0], "").strip()]
        ids = tuple(r[0] for r in rows)
        kept = set(ids)
        ranges = {i: (low, high) for i, low, high in self._db.execute("select r.id, r.low, r.high from ranges r join members m on m.id=r.id where m.set_name=?", (set_name,))
                  if i in kept}
        scores: dict[str, dict[str, float]] = {}
        for image_id, channel, value in self._db.execute("select s.id, s.channel, s.value from scores s join members m on m.id=s.id where m.set_name=?", (set_name,)):
            if image_id in kept:
                scores.setdefault(channel, {})[image_id] = value
        return ImageSet(ids, {r[0]: r[1] for r in rows}, {r[0]: (r[2], r[3]) for r in rows},
                        {c: {i: t for i, t in m.items() if i in kept} for c, m in caps.items() if m}, ranges, scores=scores)


def report(images: ImageSet, channel: str = "text", top_tags: int = 30) -> dict:
    """Problems worth seeing before a long run: size spread, empty captions, repeated captions, tag counts."""
    channel_name(channel)
    sizes = Counter(images.sizes[i] for i in images.ids)
    captions = {i: images.caption(i, channel).strip() for i in images.ids}
    same: dict[str, list[str]] = {}
    for image_id, text in captions.items():
        if text:
            same.setdefault(text, []).append(image_id)
    tags = Counter(t for text in captions.values() for t in split_tags(text))
    short_sides = sorted(min(images.sizes[i]) for i in images.ids)
    return {
        "images": len(images),
        "sizes": [{"width": w, "height": h, "count": n} for (w, h), n in sizes.most_common(20)],
        "distinct_sizes": len(sizes),
        "smallest_side": short_sides[0] if short_sides else 0,
        "empty_captions": [i for i, t in captions.items() if not t],
        "repeated_captions": [{"text": t[:80], "count": len(v)} for t, v in same.items() if len(v) > 1][:20],
        "distinct_captions": len(same),
        "tags": tags.most_common(top_tags),
        "distinct_tags": len(tags),
    }
