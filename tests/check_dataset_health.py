"""The dataset check (data/health.py): every kind of broken reference is found, each offered repair mends exactly that, and a healthy dataset is left alone."""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from PIL import Image

from data import health
from data.health import DatasetHealth
from data.images import SizePolicy
from data.latent_cache import LatentCache
from data.store import DatasetStore
from families.sdxl.latents import LATENTS
from research.hex.heximage import HexStore
from tests.check_data import FakeEncoder
from tests.support import check, raises, run

POLICY = SizePolicy(base=64, mode="fit", multiple=8)


class Dataset:
    """A small dataset with everything derived from it: four pictures, their thumbnails, a latent cache and a hex folder."""

    def __init__(self, tmp: Path):
        self.pictures = tmp / "pictures"
        self.pictures.mkdir()
        for i in range(4):
            Image.new("RGB", (96, 64) if i % 2 == 0 else (64, 96), (i * 60, 10, 200)).save(self.pictures / f"p{i}.png")
        self.store = DatasetStore(tmp / "datasets")
        self.store.create("d")
        library = self.library()
        library.ingest(self.pictures)
        self.ids = {Path(path).name: image_id for image_id, path, *_ in library.files()}
        images = library.snapshot()
        library.close()
        for name, image_id in self.ids.items():
            self.store.thumbnails("d").get(image_id, self.pictures / name, 32)
        cache = LatentCache(self.store.caches("d"), "vae0", LATENTS)
        cache.build(images, POLICY, FakeEncoder())
        cache.close()
        HexStore(self.store.hexes("d") / "spec").build(images)

    def library(self):
        return self.store.library("d")

    def health(self) -> DatasetHealth:
        return DatasetHealth(self.store, "d", grace=0)

    def kinds(self, **kwargs) -> list[str]:
        return sorted({f"{p.area}:{p.kind}" for p in self.health().report(**kwargs)})


def with_dataset(body):
    def test():
        with tempfile.TemporaryDirectory() as raw:
            body(Dataset(Path(raw)))

    test.__name__ = body.__name__
    return test


@with_dataset
def healthy(data: Dataset):
    check(data.kinds() == [] and data.kinds(deep=True) == [], f"a healthy dataset has nothing to report (got {data.kinds(deep=True)})")


@with_dataset
def moved_file(data: Dataset):
    away = data.pictures.parent / "elsewhere"
    away.mkdir()
    shutil.move(data.pictures / "p0.png", away / "renamed.png")
    check(data.kinds() == ["images:missing_file"], f"a moved picture is reported (got {data.kinds()})")
    lost = data.health().repair("relink")
    check(lost.fixed == 0 and "folder to search" in lost.failed[0][1], "relinking without a folder says what is missing")
    check(data.health().repair("relink", search=data.pictures).fixed == 0, "a folder without the picture mends nothing")
    mended = data.health().repair("relink", search=away)
    check(mended.fixed == 1 and not mended.failed and data.kinds() == [], f"it is found by its content under another name (got {mended})")


@with_dataset
def removed_picture_takes_what_was_made_of_it(data: Dataset):
    (data.pictures / "p1.png").unlink()
    check(data.health().repair("remove").fixed == 1, "the missing picture is taken out of the library")
    check(data.kinds() == ["hex:unused_picture", "latents:unused_latents"], f"its thumbnail goes with it; the latents and hex pictures are then reported (got {data.kinds()})")
    done = data.health().repair("clean")
    check(done.fixed == 2 and not done.failed and data.kinds() == [], f"and one clean removes it all (got {done}, {data.kinds()})")


@with_dataset
def replaced_content(data: Dataset):
    library = data.library()
    old = data.ids["p2.png"]
    library.set_caption(old, "a caption")
    library.set_ranges([old], 0.2, 0.8)
    library.add_to_set("best", [old])
    library.close()
    Image.new("RGB", (64, 64), (1, 2, 3)).save(data.pictures / "p2.png")
    check(data.kinds() == ["images:changed_file", "thumbnails:stale"], f"a replaced file is reported, and its thumbnail as stale (got {data.kinds()})")
    check(data.health().repair("adopt").fixed == 1, "the new content is adopted")
    library = data.library()
    images = library.snapshot("best")
    check(len(images) == 1 and images.ids[0] != old and images.caption(images.ids[0]) == "a caption" and images.ranges[images.ids[0]] == (0.2, 0.8)
          and images.sizes[images.ids[0]] == (64, 64), "captions, noise range and sets move to the new picture, with its own size")
    check(len(library.snapshot()) == 4, "the old entry is gone")
    library.close()
    data.health().repair("clean")
    check(data.kinds() == [], f"cleaning then leaves nothing (got {data.kinds()})")


@with_dataset
def same_size_change_needs_a_deep_look(data: Dataset):
    path = data.pictures / "p3.png"
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(bytes(content))
    check("images:changed_file" not in data.kinds(), "a change that keeps the size is not seen by the quick look")
    check("images:changed_file" in data.kinds(deep=True), "the thorough one reads the file and sees it")


@with_dataset
def unreadable_file(data: Dataset):
    real = health.hash_file

    def bad_block(path):
        if path.name == "p3.png":
            raise OSError(errno.EIO, "Input/output error")
        return real(path)

    with mock.patch.object(health, "hash_file", bad_block):
        found = data.health().report(deep=True)
        check([p.key.rsplit(":", 1)[0] for p in found] == ["images:unreadable_file"] and "p3.png" in found[0].detail,
              f"a file the disk cannot read is reported by name, and the others are still checked (got {[p.detail for p in found]})")
        check(data.health().repair("remove", keys=[found[0].key], deep=True).fixed == 1, "it can be taken out of the dataset")


@with_dataset
def broken_latents(data: Dataset):
    cache = data.store.caches("d") / "vae0"
    shard = next(cache.glob("shard_*.safetensors"))
    shutil.copy(shard, cache / "shard_00007.safetensors")
    check(data.kinds() == ["latents:unused_shard"], f"a shard nothing points into is reported (got {data.kinds()})")
    shard.write_bytes(shard.read_bytes()[:40])
    check("latents:lost_latents" in data.kinds(), "so are entries whose shard is cut short")
    done = data.health().repair("clean")
    check(not done.failed and data.kinds() == [], f"cleaning forgets them and drops both shards (got {done}, {data.kinds()})")
    check(not list(cache.glob("shard_*.safetensors")), "no shard is left")
    library = data.library()
    images = library.snapshot()
    library.close()
    again = LatentCache(data.store.caches("d"), "vae0", LATENTS)
    check(len(again.missing(images, POLICY)) == 4, "the next build encodes those pictures again")
    again.close()


@with_dataset
def shard_names_skip_nothing_in_use(data: Dataset):
    cache_dir = data.store.caches("d") / "vae0"
    first = next(cache_dir.glob("shard_*.safetensors"))
    shutil.copy(first, cache_dir / "shard_00005.safetensors")
    first.rename(cache_dir / "shard_00001.safetensors")
    before = (cache_dir / "shard_00005.safetensors").read_bytes()
    Image.new("RGB", (64, 64), (9, 9, 9)).save(data.pictures / "new.png")
    library = data.library()
    library.ingest(data.pictures)
    images = library.snapshot()
    library.close()
    cache = LatentCache(data.store.caches("d"), "vae0", LATENTS)
    cache.build(images, SizePolicy(base=128, mode="fit", multiple=8), FakeEncoder())
    cache.close()
    check((cache_dir / "shard_00006.safetensors").is_file() and (cache_dir / "shard_00005.safetensors").read_bytes() == before,
          "a new shard is numbered after the highest one, so deleting shards never makes a build overwrite one")


@with_dataset
def damaged_folders(data: Dataset):
    (data.store.caches("d") / "vae0" / "index.sqlite").write_bytes(b"not a database at all, and long enough to be read as one" * 4)
    (data.store.hexes("d") / "spec" / "index.json").write_text("{half")
    check(data.kinds() == ["hex:unreadable_folder", "latents:unreadable_cache"], f"damaged indexes are reported (got {data.kinds()})")
    done = data.health().repair("clean")
    check(done.fixed == 2 and data.kinds() == [], "and the folders are removed, to be built again")


@with_dataset
def stray_files(data: Dataset):
    thumbs = data.store.thumbnails("d")
    thumbnail = next(iter(thumbs.files()))[2]
    thumbnail.write_bytes(b"junk")
    (thumbs.folder / "x.webp.123.0.tmp").write_bytes(b"half")
    shutil.copy(list(thumbs.files())[1][2], thumbs.path("0123456789abcdef", 32))
    hexes = data.store.hexes("d") / "spec"
    (hexes / "stray.safetensors").write_bytes(b"stray")
    check(data.kinds() == ["hex:unlisted_file", "thumbnails:orphan", "thumbnails:unfinished_file", "thumbnails:wrong"], f"junk, half-written and unlisted files are reported (got {data.kinds()})")
    check(DatasetHealth(data.store, "d").report() == [p for p in DatasetHealth(data.store, "d").report() if p.kind in ("orphan", "wrong")],
          "a fresh unreferenced file is left alone: a run may be about to record it")
    data.health().repair("clean")
    check(data.kinds() == [], f"cleaned (got {data.kinds()})")


@with_dataset
def only_what_was_named(data: Dataset):
    (data.pictures / "p0.png").unlink()
    (data.pictures / "p1.png").unlink()
    first = data.health().report()[0]
    result = data.health().repair("remove", keys=[first.key, "images:missing_file:nothing"])
    check(result.fixed == 1 and result.failed == [("images:missing_file:nothing", "not a problem any more")], f"only the named problem is mended (got {result})")
    wrong = data.health().repair("clean", keys=[data.health().report()[0].key])
    check(wrong.fixed == 0 and "cannot be mended" in wrong.failed[0][1], "an action a problem does not offer is refused")
    raises(LookupError, lambda: DatasetHealth(data.store, "none").report(), "an unknown dataset", "does not exist")


@with_dataset
def outside_paths_are_not_deleted(data: Dataset):
    from data.hex_index import HexIndex

    victim = data.store.root / "victim.safetensors"
    victim.write_bytes(b"keep me")
    index = HexIndex(data.store.hexes("d") / "spec")
    spec, pictures = index.read()
    pictures["ghost"] = {"file": os.path.relpath(victim, index.folder), "preview": str(victim)}
    index.write(spec, pictures)
    data.health().repair("clean")
    check(victim.is_file() and "ghost" not in index.read()[1], "an index entry that points outside its folder is dropped, its target is not touched")


if __name__ == "__main__":
    run(healthy, moved_file, removed_picture_takes_what_was_made_of_it, replaced_content, same_size_change_needs_a_deep_look, unreadable_file, broken_latents,
        shard_names_skip_nothing_in_use, damaged_folders, stray_files, only_what_was_named, outside_paths_are_not_deleted)
