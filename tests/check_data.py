"""Data pipeline contract: what must keep holding when the library, caches, prompts or batcher change.

    python -m tests.check_data

Covers the epoch barrier and its event order, per-VAE cache refusal, prompt determinism across epochs
(including resume), and the join between latents and prompts, on synthetic images with a fake encoder.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from PIL import Image

from data.batcher import Batcher
from data.conditioning_cache import ConditioningCache
from engine.conditioner import Conditioner
from data.ids import vae_identity
from data.images import SizePolicy, image_size, load_crops
from data.cache_index import INDEX
from data.latent_cache import CacheMismatch, LatentCache
from data.library import ImageLibrary, report
from data.noise import Noiser
from data.order import BatchOrder
from data.prompts import CaptionDropout, PromptTable, TagShuffle, TagSwap
from families.api.header import read_header
from families.sdxl.latents import LATENTS
from diffusion.ddpm import DDPMObjective
from graph.events import EpochEnding
from .support import check, raises, run

TAGS = ["a girl", "red hair", "smiling", "outdoors", "sunset", "hat"]


class FakeEncoder:
    """Stands in for the VAE codec: one latent value per 8x8 block, so shapes follow the real ones."""

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.avg_pool2d(images.float() / 255.0, 8)
        return pooled[:, :1].repeat(1, 4, 1, 1)


def make_images(root: Path) -> None:
    for i in range(6):
        size = (96, 64) if i % 2 == 0 else (64, 96)
        Image.new("RGB", size, (i * 40, 10, 200)).save(root / f"img{i}.png")
        (root / f"img{i}.txt").write_text(", ".join(TAGS[: 3 + i % 3] + [f"tag{i}"]))


def build(tmp: Path, **batcher_kwargs):
    folder = tmp / "images"
    folder.mkdir(parents=True, exist_ok=True)
    make_images(folder)
    library = ImageLibrary(tmp / "lib.sqlite")
    result = library.ingest(folder)
    images = library.snapshot()
    cache = LatentCache(tmp / "caches", "vae0", LATENTS, label="test-vae")
    policy = SizePolicy(base=64, mode="fit", multiple=8)
    stats = cache.build(images, policy, FakeEncoder(), batch_size=2)
    latents = cache.view(images, policy)
    events: list = []
    prompts = PromptTable.from_images(images, seed=3).with_stage(TagSwap("random", keep_first=1))
    kwargs = dict(batch_size=2, shuffle=True, keep_incomplete=True, seed=5)
    kwargs.update(batcher_kwargs)
    batcher = Batcher(latents, Noiser(DDPMObjective()), emit=events.append, **kwargs)
    return library, images, cache, latents, prompts, batcher, events, result, stats


def main() -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        library, images, cache, latents, prompts, batcher, events, result, stats = build(tmp)

        print("library and cache")
        check(result.added == 6 and not result.skipped, "six images ingested with sidecar captions")
        again = library.ingest(tmp / "images")
        check(again.added == 0 and again.known == 6, "re-ingest keeps content-hash ids")
        check(len(report(images)["empty_captions"]) == 0, "report finds no empty captions")
        check(stats.encoded_images == 6 and len(latents) == 6, "every image encoded once")
        check(not cache.missing(images, SizePolicy(base=64, mode="fit", multiple=8)), "second build has nothing to do")
        raises(LookupError, lambda: cache.view(images, SizePolicy(base=128, mode="fit", multiple=8)),
               "a policy that was never built is refused", "build the cache first")
        other = LatentSpecLike(channels=16)
        raises(CacheMismatch, lambda: LatentCache(tmp / "caches", "vae0", other), "cache refuses another latent space",
               "graph's VAE")

        print("epoch barrier")
        order = []
        batcher.emit = lambda e: (order.append(type(e).__name__), events.append(e))
        seen = []
        for batch in batcher:
            order.append("batch")
            seen.append(batch["samples"])
        check(order[0] == "EpochStarted" and order[-1] == "EpochEnding", "events frame the epoch")
        check(sorted(s for b in seen for s in b) == sorted(latents.samples), "each sample served once")
        check(batcher.epoch == 1, "epoch advances after the last batch")
        ending = [e for e in events if isinstance(e, EpochEnding)][-1]
        check(ending.samples == 6, "EpochEnding counts served samples")

        print("prompts")
        first, second = prompts.at(0), prompts.at(1)
        check(first != second, "tag swap picks different tags in the next epoch")
        check(all(prompts.prompt_at(i, 1) == second[i] for i in second), "any epoch can be asked for, in any order, with the same answer")
        shuffled = PromptTable.from_images(images, seed=3).with_stage(TagShuffle(keep_first=1))
        check(all(p.split(", ")[0] == "a girl" for p in shuffled.at(0).values()), "shuffle keeps leading tags")
        dropout = PromptTable.from_images(images, seed=3).with_stage(CaptionDropout(1.0, "empty"))
        check(set(dropout.at(0).values()) == {""}, "dropout with p=1 empties every prompt")

        print("batch contents")
        batch = next(iter(batcher))
        check(batch["x_t"].shape == batch["target"].shape and batch["x_t"].shape[1] == 4, "x_t and target share a shape")
        check(len(batch["samples"]) == batch["x_t"].shape[0] == len(batch["t"]), "one sample name and one t per sample")
        check("sigma" in batch and "epoch" in batch, "batch carries sigma and the epoch its captions are read for")

        print("shape bucketing")
        _, _, _, latents2, _, padded, _, _, _ = build(tmp / "b", multiple=16, batch_size=3)
        padded2 = list(padded)
        shapes = {tuple(b["x_t"].shape[-2:]) for b in padded2}
        check(shapes == {(16, 16)} and all("valid_mask" in b for b in padded2), "mixed latent shapes bucket to one 16x16 shape with a valid mask")
        from .check_engine import FakeKit
        raises(ValueError, lambda: Conditioner(ConditioningCache(FakeKit()), captions=PromptTable({})).require(latents2.samples),
               "samples without captions are refused before training", "no caption entry")

        print("nodes")
        from families.api.parts import PartInfo, PartKind, make_part
        from graph import ExecutionContext, Environment, SettingsRegistry
        from data.store import DatasetStore
        from nodes.dataset.batching import BatcherNode, BucketerNode, NoiserNode
        from nodes.dataset.images import DatasetLibraryNode
        from nodes.conditioning.conditioner import ConditionerNode
        from nodes.dataset.prompts import CaptionsNode, TagSwapNode

        store = DatasetStore(tmp / "store")
        lib = store.library("demo", create=True)
        lib.ingest(tmp / "images")
        lib.close()
        ctx = ExecutionContext(env=Environment({"datasets": store}))
        node = lambda cls: cls(ctx.scoped("n", cls.READS_SETTINGS, cls.__name__))  # noqa: E731
        got = node(DatasetLibraryNode).build(dataset="demo")["dataset"]
        check(len(got) == 6, "Dataset Library node returns the set")
        table = node(TagSwapNode).build(prompts=node(CaptionsNode).build(dataset=got, seed=1)["prompts"])["prompts"]
        check(len(table.stages) == 1, "stage node appends to the table")
        lib = store.library("demo")
        for image_id in got.ids:
            lib.set_caption(image_id, "1girl", channel="tags")
        lib.close()
        got = node(DatasetLibraryNode).build(dataset="demo")["dataset"]
        tags_chain = node(CaptionsNode).build(dataset=got, channel="tags", seed=1)["prompts"]
        raises(ValueError, lambda: node(CaptionsNode).build(dataset=got, channel="desc", seed=1),
               "a caption channel empty for every image while another is filled is refused", "empty for every image")
        ports = ConditionerNode.resolve({}, wired={"encoders": ["clip_l", "clip_g"]}).inputs
        check([n for n in ports if n.startswith("captions_")] == ["captions_clip_l", "captions_clip_g"]
              and not any(n.startswith("captions_") for n in ConditionerNode.resolve({}).inputs),
              "the Conditioner offers one captions input for every encoder wired into it")
        check(tags_chain.empty_like().at(0) == dict.fromkeys(got.ids, ""), "an encoder left without captions reads nothing for the same images")
        seeded = lambda base, uid: ExecutionContext(settings=SettingsRegistry().snapshot({"seed.base": base})).scoped(  # noqa: E731
            uid, ("seed.base",), "n")
        resolve = lambda base, uid, value=None: CaptionsNode(seeded(base, uid)).resolve_seed(value)  # noqa: E731
        check(resolve(7, "a") == resolve(7, "b") == 7 and resolve(8, "a") == 8 and resolve(7, "a", 3) == 3 and resolve(7, "a", 0) == 0,
              "a node seed left empty is the graph's, whatever the node's id; an explicit seed wins, 0 included")
        info = PartInfo(PartKind.DENOISER, "denoiser", "", 1, "F16", 1)
        noiser = node(NoiserNode).build(denoiser=make_part("sdxl", "x.safetensors", info), parameterization="v")["noiser"]
        denoiser = make_part("sdxl", "x.safetensors", info)
        drawn = node(NoiserNode).build(denoiser=denoiser, mode="logit_normal")["noiser"]
        check(drawn.policy.mode == "logit", "the Noiser node's logit_normal is the SDXL objective's logit draw")
        from graph.inputs import Inputs
        advice = lambda mode, wired=denoiser: node(NoiserNode).diagnostics(  # noqa: E731
            Inputs("NoiserNode", NoiserNode.INPUTS, {"denoiser": wired, "mode": mode}, strict=False))
        check(advice("logit_normal") == {} and "uniform" in advice("sigmoid")["mode"][0] and "logit_normal" in advice("sigmoid")["mode"][0],
              "a mode the connected model does not take is explained before the run, with the ones it takes")
        buckets = node(BucketerNode).build(latents=latents, multiple=1)["buckets"]
        fed = node(BatcherNode).build(latents=latents, noiser=noiser, buckets=buckets, batch_size=2)["batches"]
        check(len(list(fed)) == len(fed), "Batcher node serves one epoch of the planned length")

        print("vae identity")
        from safetensors.torch import save_file
        a, b = tmp / "a.safetensors", tmp / "b.safetensors"
        save_file({"first_stage_model.w": torch.zeros(4, 4)}, str(a))
        save_file({"first_stage_model.w": torch.ones(4, 4)}, str(b))
        check(vae_identity(read_header(a), "first_stage_model.", LATENTS)
              != vae_identity(read_header(b), "first_stage_model.", LATENTS),
              "same layout, different weights: different identity")
        memory_pressure(tmp / "pressure")
        training_pictures(tmp / "pictures")


class FakeVAE:
    """Decodes a latent value back to an 8x8 grey block, the inverse of ``FakeEncoder``."""

    dtype = torch.float32

    def release(self) -> None:
        pass

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        grey = (latents[:, :1].clamp(0, 1) * 255).round().to(torch.uint8)
        return grey.repeat(1, 3, 1, 1).repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)


class FakeFamily:
    def load_vae(self, part, device="cpu", dtype=torch.float32):
        return FakeVAE()


def training_pictures(tmp: Path) -> None:
    """The picture check: what the step sees of a padded batch, without the padding, and written to files."""
    print("training pictures")
    import json

    from families.api.parts import PartInfo, PartKind, make_part
    from graph import Environment, ExecutionContext
    from nodes.dataset.pictures import TrainingPicturesNode, batch_indices

    *_, latents, prompts, padded, _, _, _ = build(tmp, multiple=16, batch_size=3)
    seen = list(padded.examples(0, range(len(padded))))
    check(len(seen) == 6 and {e.canvas for e in seen} == {(16, 16)}, "every picture of the epoch comes once, on the bucket's 16x16 canvas")
    check(all(e.latent.shape[-2:] == (e.size_px[0] // 8, e.size_px[1] // 8) and e.latent.shape[-2:] != (16, 16) for e in seen),
          "each is cut to its own size: the padding is not in it")
    batch = next(iter(padded))
    first = next(iter(padded.examples(0, [0])))
    top, left = first.offset
    placed = [k for k, s in enumerate(batch["samples"]) if s == first.sample][0]
    check(torch.equal(batch["valid_mask"][placed, :, top:top + first.latent.shape[-2], left:left + first.latent.shape[-1]],
                      torch.ones(1, *first.latent.shape[-2:])) and float(batch["valid_mask"][placed].sum()) == first.latent.shape[-2] * first.latent.shape[-1],
          "the offset and size are those of the validity mask the step gets")
    check(list(map(tuple, batch["sizes_px"][placed].tolist() if hasattr(batch["sizes_px"], "tolist") else [batch["sizes_px"][placed]])) == [tuple(first.size_px)],
          "and the true size is the one the batch reports")
    check(batch_indices(10, 4) == [0, 3, 6, 9] and batch_indices(2, 5) == [0, 1] and batch_indices(5, 0) == list(range(5)),
          "batches are spread evenly over the epoch; 0 or too many means all")

    ctx = ExecutionContext(env=Environment({"families": lambda _id: FakeFamily()}))
    node = TrainingPicturesNode(ctx.scoped("n", TrainingPicturesNode.READS_SETTINGS, "TrainingPicturesNode"))
    part = make_part("sdxl", "vae.safetensors", PartInfo(PartKind.VAE, "vae", "", 1, "F16", 1))
    out = tmp / "out"
    from .check_engine import FakeKit
    conditioner = Conditioner(ConditioningCache(FakeKit()), captions=prompts)
    saved = node.build(batches=padded, conditioner=conditioner, vae=part, batches_shown=0, directory=str(out))["saved"]
    index = json.loads((out / "index.json").read_text(encoding="utf8"))
    sizes = {Image.open(out / e["file"]).size for e in index}
    check(saved == 6 and len(index) == 6 and sizes == {(64, 96), (96, 64)}, f"six PNGs at the pictures' own sizes, not the canvas's ({sizes})")
    check(all(e["prompt"] == prompts.prompt_at(e["sample"], 0) and e["canvas_latent"] == [16, 16] and "offset_latent" in e for e in index), "the index lists prompt, canvas and offset of each")
    node.build(batches=padded, vae=part, batches_shown=1, directory=str(out))
    check(len(list(out.glob("*.png"))) == 3 and len(json.loads((out / "index.json").read_text(encoding="utf8"))) == 3,
          "a second export replaces the files of the first")


class TightEncoder(FakeEncoder):
    """Runs out of memory for more than ``room`` images at a time, like a card that is nearly full."""

    def __init__(self, room: int):
        self.room, self.calls = room, []

    def encode(self, images):
        self.calls.append(len(images))
        if len(images) > self.room:
            raise torch.OutOfMemoryError("XPU out of memory")
        return super().encode(images)


def memory_pressure(tmp: Path) -> None:
    print("encoding under memory pressure")
    folder = tmp / "images"
    folder.mkdir(parents=True)
    make_images(folder)
    images = ImageLibrary(tmp / "lib.sqlite")
    images.ingest(folder)
    snapshot = images.snapshot()
    policy = SizePolicy(base=64, mode="fit", multiple=8)
    reference = LatentCache(tmp / "ref", "v", LATENTS)
    reference.build(snapshot, policy, FakeEncoder(), batch_size=4)
    cache, tight, recovered = LatentCache(tmp / "tight", "v", LATENTS), TightEncoder(room=1), []
    stats = cache.build(snapshot, policy, tight, batch_size=4, recover=lambda: recovered.append(1))
    got, want = cache.view(snapshot, policy), reference.view(snapshot, policy)
    same = got.samples == want.samples and all(torch.equal(got.get(s), want.get(s)) for s in got.samples)
    check(stats.encoded_images == 6 and same and recovered, "an out-of-memory encode is halved down to what fits, with the same latents")
    check(set(tight.calls[-4:]) == {1}, f"once a size is known to fit it is kept ({tight.calls})")
    raises(RuntimeError, lambda: LatentCache(tmp / "never", "v", LATENTS).build(snapshot, policy, TightEncoder(room=0), batch_size=2),
           "one image that never fits is an error that says so", "does not fit")


class LatentSpecLike:
    scale, spatial_factor, shift = 0.13025, 8, 0.0

    def __init__(self, channels: int):
        self.channels = channels


def shape_limit():
    from data.bucketing import bucket_map, padding_stats

    shapes = [(12 + 4 * i, 20 + 4 * j) for i in range(5) for j in range(5)] * 2 + [(12, 12)]
    free = bucket_map(shapes, 4)
    check(len(set(free.values())) == 25 + 1 and all(free[s] == s for s in shapes), "without a limit, shapes keep their own padded size")
    few = bucket_map(shapes, 4, 6)
    check(len(set(few.values())) == 6 and all(b[0] >= s[0] and b[1] >= s[1] for s, b in few.items()), "a limit merges shapes, and every sample still fits in its bucket")
    stats = padding_stats(shapes, 4, 6)
    check(stats["shapes_out"] == 6 and stats["pad_mean"] < 0.3, f"merging the cheapest pairs first keeps the padding small ({stats['pad_mean']:.0%})")
    check(bucket_map([(8, 8), (8, 8)], 4, 3) == {(8, 8): (8, 8)}, "a limit above the shape count changes nothing")


def batch_area_limit():
    import random

    from data.bucketing import make_plan

    def size_of(h: int, w: int, batch: int) -> int:
        plan = make_plan({f"a{i}": (h, w) for i in range(batch)}, batch_size=batch, full_batch_area=96 * 96, shuffle=False, keep_incomplete=True,
                         rng=random.Random(0))
        return len(plan.batches[0][0])

    check([size_of(96, 96, 4), size_of(96, 100, 4), size_of(96, 144, 4), size_of(96, 193, 4), size_of(96, 400, 4)] == [4, 3, 2, 1, 1],
          "a batch holds as many samples as fit the pixel budget of the full batch, rounded down, and at least one")
    check(size_of(96, 120, 2) == 1 and size_of(96, 96, 2) == 2 and size_of(96, 150, 3) == 1, "small batches follow the same rule")
    plain = make_plan({f"a{i}": (96, 400) for i in range(4)}, batch_size=4, shuffle=False, keep_incomplete=True, rng=random.Random(0))
    check(len(plain.batches[0][0]) == 4, "without a limit batches stay full")


def batch_ramp():
    """A smaller batch at the start of a run: the plan is cut, every sample still appears once per epoch, sizing stays at the full batch."""
    import random

    from data.bucketing import make_plan
    from data.ramp import BatchRamp

    plan = make_plan({f"a{i}": (8, 8) for i in range(8)}, batch_size=4, shuffle=False, keep_incomplete=True, rng=random.Random(0))
    cut = plan.split_front(1, 4)
    check([len(ids) for ids, _ in cut.batches] == [1, 1, 1, 1, 4] and [i for ids, _ in cut.batches for i in ids] == [i for ids, _ in plan.batches for i in ids],
          "the first planned batch is cut into singles, the rest stay whole, and the samples keep their order")
    check([len(ids) for ids, _ in plan.split_front(2, 0).batches] == [4, 4] and [len(ids) for ids, _ in plan.split_front(3, 5).batches] == [3, 1, 3, 1],
          "no count cuts nothing; a size that does not divide the batch leaves a short piece")
    raises(ValueError, lambda: BatchRamp(0, 5), "a ramp needs a size of at least 1", "at least 1")
    check(BatchRamp(1, 10).left(4) == 6 and BatchRamp(1, 10).left(12) == 0 and BatchRamp(1, 10, skip=7).left(1) == 2, "the batches left small count down from the run's start, and a continued run skips ahead")
    with tempfile.TemporaryDirectory() as raw:
        *_, batcher, _events, _result, _stats = build(Path(raw), batch_size=2, shuffle=False, ramp=BatchRamp(1, 4))
        sizes = [len(b["samples"]) // (int(b["region"].max()) + 1) for b in batcher]
        full = batcher.base_plan(0)
        check(sizes[:4] == [1, 1, 1, 1] and sum(sizes) == sum(len(i) for i, _ in full.batches) and len(sizes) > len(full),
              f"the first four batches of the run hold one sample, the epoch still covers every sample once ({sizes})")
        check(batcher.max_batch_size() == 2 * 1 and batcher.largest_units() >= 2 * 8 * 8 * 1 and batcher.batches_before(1) == len(sizes),
              "memory planning sizes for the full batch, and the batches handed out are counted")
        later = [len(b["samples"]) // (int(b["region"].max()) + 1) for b in batcher]
        check(max(later) == 2 and batcher.batches_in(2) == len(full) * 2, f"after the small batches the full size returns ({later[:6]})")


def resumed_stream():
    """A Batcher told how many batches were already handed out continues the very same stream, in the middle of an epoch if need be."""
    from data.ramp import BatchRamp

    def take(tmp: Path, count: int, **kwargs) -> tuple[list, int]:
        *_, batcher, _events, _result, _stats = build(tmp, batch_size=2, **kwargs)
        out = []
        while len(out) < count:
            for batch in batcher:
                out.append((tuple(batch["samples"]), batch["t"].tolist(), batch["x_t"].sum().item()))
                if len(out) == count:
                    break
        return out, batcher.position

    for label, ramp in (("plain", None), ("with a ramp", BatchRamp(1, 4))):
        with tempfile.TemporaryDirectory() as raw:
            whole, position = take(Path(raw) / "a", 9, ramp=ramp)
            for skip in (2, 4, 7):  # inside the first epoch, at a ramp edge, inside the second epoch
                tail, start = take(Path(raw) / f"b{skip}", 9 - skip, order=BatchOrder(skip=skip), ramp=ramp)
                check(tail == whole[skip:] and start == 9, f"{label}: after {skip} batches the stream continues exactly where it was ({len(tail)} batches compared)")
    check(position == 9, "the position counts the batches handed out")
    with tempfile.TemporaryDirectory() as raw:
        raises(ValueError, lambda: BatchOrder(skip=3, start_epoch=1), "an epoch and a batch count cannot both say where to start", "not both")


def batch_order():
    """An order changes when batches are served, never what is in them, and can move the stream while a run holds the batcher."""
    with tempfile.TemporaryDirectory() as raw:
        *_, batcher, _events, _result, _stats = build(Path(raw), batch_size=2, multiple=1)
        planned = list(batcher.plan_for(0).batches)
        weight = lambda batch: len(batch[0]) * batch[1][0] * batch[1][1]  # noqa: E731
        batcher.follow(BatchOrder("largest-first"))
        served = [tuple(b["samples"]) for b in batcher]
        check(sorted(served) == sorted(ids for ids, _ in planned) and served == [ids for ids, _ in sorted(planned, key=lambda b: -weight(b))],
              "largest-first serves the planned batches, heaviest first")
        batcher.order.sequence = "planned"
        check([tuple(b["samples"]) for b in batcher] == [ids for ids, _ in batcher.plan_for(1).batches],
              "a changed setting applies from the next epoch that is laid out")
        batcher.seek(1)
        check([tuple(b["samples"]) for b in batcher] == [ids for ids, _ in planned[1:]] and batcher.position == len(planned),
              "seeking back serves an earlier part of the run again")
        batcher.seek(1)
        check(all(batcher.upcoming(b["epoch"], b["index"])[:len(b["samples"])] == b["samples"] for b in batcher),
              "each batch says where it is, so what comes after it can be listed in the order it is served")


def padding_fill():
    """Mirror padding reflects the noisy valid block into the padding, changes nothing inside it, and adds no information; mirror-signal reflects the clean one."""
    from data.padding import mirror_fill, mirror_index

    check(mirror_index(6, 1, 3).tolist() == [2, 1, 2, 3, 2, 1] and mirror_index(5, 1, 1).tolist() == [1] * 5,
          "positions outside the block reflect into it, and repeat when the padding is longer than the block")
    canvas = torch.arange(36.0).reshape(1, 6, 6)
    filled = mirror_fill(canvas, 1, 2, 3, 3)
    block = canvas[:, 1:4, 2:5]
    rows, cols = [2, 1, 2, 3, 2, 1], [4, 3, 2, 3, 4, 3]
    check(torch.equal(filled[:, 1:4, 2:5], block) and torch.equal(filled, canvas[:, rows][:, :, cols]),
          "the valid block is untouched and the rest is its reflection")
    tmp = Path(tempfile.mkdtemp())
    plain = list(build(tmp / "z", multiple=16, batch_size=3)[5])
    mirrored = list(build(tmp / "m", multiple=16, batch_size=3, fill="mirror")[5])
    same_inside = all(torch.equal(a["x_t"] * a["valid_mask"], b["x_t"] * b["valid_mask"]) for a, b in zip(plain, mirrored))
    differs_outside = any(not torch.equal(a["x_t"] * (1 - a["valid_mask"]), b["x_t"] * (1 - b["valid_mask"])) for a, b in zip(plain, mirrored))
    check(same_inside and differs_outside and all(torch.equal(a["target"], b["target"]) for a, b in zip(plain, mirrored)),
          "through the batcher, mirroring changes only the padded part of the input (valid part and target are the same)")
    signal = list(build(tmp / "s", multiple=16, batch_size=3, fill="mirror-signal")[5])
    inside = all(torch.equal(a["x_t"] * a["valid_mask"], b["x_t"] * b["valid_mask"]) for a, b in zip(plain, signal))
    strip_differs = any(not torch.equal(a["x_t"] * (1 - a["valid_mask"]), b["x_t"] * (1 - b["valid_mask"])) for a, b in zip(mirrored, signal))
    check(inside and strip_differs, "mirror-signal leaves the valid part as it is and fills the strip differently from mirror (its noise is its own)")
    raises(ValueError, lambda: build(tmp / "bad", fill="blur"), "an unknown fill is refused", "fill must be")


def packing():
    """Left-over samples fill short batches: into larger existing shapes, or into their bounding shape."""
    import random

    from data.bucketing import make_plan

    shapes = {f"a{i}": (96, 96) for i in range(6)}
    shapes.update({f"b{i}": (96, 144) for i in range(3)})
    shapes.update({f"c{i}": (144, 96) for i in range(3)})
    shapes.update({f"d{i}": (88, 96) for i in range(2)})

    def plan(pack, area=0, shapes=shapes, batch=4):
        return make_plan(shapes, batch_size=batch, full_batch_area=area, pack=pack, shuffle=True, keep_incomplete=True, rng=random.Random(1))

    off, on = plan(0.0), plan(0.3)
    used = sorted(s for ids, _ in on.batches for s in ids)
    check(len(off.batches) == 5 and len(on.batches) == 4 and used == sorted(shapes) and on.packed == 2,
          f"two 88x96 samples top up the short 96x96 batch: 5 batches become 4 ({[(len(i), s) for i, s in on.batches]})")
    fits = all(shapes[s][0] <= h and shapes[s][1] <= w and 1 - shapes[s][0] * shapes[s][1] / (h * w) <= 0.3 for ids, (h, w) in on.batches for s in ids)
    check(fits, "every sample fits its batch shape and no sample is more than 30% padding")
    check(plan(0.05).packed == 0 and len(plan(0.05).batches) == 5, "a sample whose padding would pass the limit stays where it was")
    two = {**{f"p{i}": (96, 128) for i in range(2)}, **{f"q{i}": (128, 96) for i in range(2)}}
    check(plan(0.3, shapes=two).packed == 0, "leftovers that no existing shape holds together are not combined into a new shape")
    hosted = {**{f"h{i}": (128, 128) for i in range(4)}, "p": (96, 128), "q": (128, 96)}
    joined = plan(0.3, shapes=hosted)
    check(sorted((len(i), s) for i, s in joined.batches) == [(2, (128, 128)), (4, (128, 128))] and len(plan(0.0, shapes=hosted).batches) == 3
          and {s for _, s in joined.batches} <= {(128, 128)},
          "a portrait and a landscape leftover share the existing shape that holds both, and no new shape appears")
    check({s for _, s in plan(0.3).batches} <= {s for _, s in plan(0.0).batches},
          "packing never produces a shape the plan did not have without it")
    limited = plan(0.4, area=96 * 96 * 3 // 2, shapes={**{f"p{i}": (96, 144) for i in range(2)}, **{f"q{i}": (96, 192) for i in range(3)}})
    check(all(len(ids) <= max(1, 4 * (96 * 96 * 3 // 2) // (h * w)) for ids, (h, w) in limited.batches),
          "packed batches never exceed the size the batch-area limit allows for their shape")
    dropping = make_plan(shapes, batch_size=4, pack=0.3, shuffle=True, keep_incomplete=False, rng=random.Random(1))
    check(dropping.dropped == 6 and sum(len(i) for i, _ in dropping.batches) == len(shapes) - 6,
          "with short batches dropped, packing keeps the samples that fill a batch")


def captioning() -> None:
    """A caption model fills only what is empty, writes into the chosen channel, resumes, honours a limit and a stop."""
    from data.captioning import Captioner, caption_images, clean_caption

    check(clean_caption("  a  cat sitting.\n", "xyz", "photo", True) == "xyz, a cat sitting, photo" and clean_caption("  . ", "xyz") == "",
          "captions are tidied; nothing from the model stays empty")
    tags, prose = "1girl, solo, looking at viewer", "A cat. It sits on a mat, asleep. Dr. No."
    check([clean_caption(tags, max_length=n, tags=True) for n in (100, 27, 11, 4)] == [tags, "1girl, solo", "1girl, solo", ""],
          "a tag list under a length limit loses whole tags from its end")
    check([clean_caption(prose, max_length=n) for n in (35, 12, 4)] == ["A cat. It sits on a mat, asleep", "A cat", "A"],
          "prose loses whole sentences; a first sentence too long is cut at a comma or a word")
    check(clean_caption("1girl, solo, smile", "xyz", "photo", max_length=23, tags=True) == "xyz, 1girl, solo, photo", "the trigger words are kept and count")
    raises(ValueError, lambda: clean_caption("a", "a long trigger", max_length=10), "a limit the trigger words fill is refused", "no room")

    class Stub(Captioner):
        def caption(self, image):
            return f"a {image.size[0]}x{image.size[1]} picture"

    tmp = Path(tempfile.mkdtemp())
    folder = tmp / "images"
    folder.mkdir()
    make_images(folder)
    for sidecar in list(folder.glob("img[0-2].txt")):
        sidecar.unlink()
    library = ImageLibrary(tmp / "lib.sqlite")
    library.ingest(folder)
    images = library.snapshot()
    done = caption_images(library, images, Stub(), limit=2)
    check(done.captioned == 2, f"existing captions are kept and the limit holds ({done.summary()})")
    again = library.snapshot()
    check(sum(bool(again.caption(i).strip()) for i in again.ids) == 5, "what was written is in the library")
    rest = caption_images(library, again, Stub())
    check(rest.captioned == 1 and rest.kept == 5 and all(library.snapshot().caption(i).strip() for i in images.ids), "a rerun resumes with what is left")
    tags = caption_images(library, library.snapshot(), Stub(), channel="desc")
    check(tags.captioned >= 5 and library.snapshot().caption(images.ids[0], "desc") and "desc" in library.snapshot().captions, "another channel is filled on its own")
    swapped = caption_images(library, library.snapshot(), Stub(), overwrite=True, prefix="trig")
    check(swapped.kept == 0 and library.snapshot().caption(images.ids[0]).startswith("trig, "), "overwrite replaces captions, with the trigger words")
    stopped = caption_images(library, library.snapshot(), Stub(), overwrite=True, should_stop=lambda: True)
    check(stopped.cancelled and stopped.captioned == 0, "a stop request ends the pass")
    silent = type("Silent", (Captioner,), {"caption": lambda self, image: ""})
    nothing = caption_images(library, library.snapshot(), silent(), channel="tags")
    check(nothing.empty == 6 and nothing.captioned == 0 and not library.snapshot().caption(images.ids[0], "tags"), "a model that says nothing writes nothing")
    library.close()


def prompt_lifetimes_and_store() -> None:
    """Prompts say how long they are worth keeping; only stable ones reach the disk store, and a second run reads them."""
    from data.conditioning_cache import ConditioningCache
    from data.conditioning_store import ConditioningStore
    from data.prompts import CaptionDropout, Lifetime, Prompt, PromptTable, TagShuffle, lifetime_of

    from .check_engine import FakeKit

    tmp = Path(tempfile.mkdtemp())
    base = {"a": "red, round, small", "b": "blue, square, big", "c": "green, flat, wide"}
    plain = PromptTable(base)
    check(all(lifetime_of(t) is Lifetime.STABLE for t in plain.at(0).values()), "base captions are stable")
    shuffled = PromptTable(base, (TagShuffle(),), seed=3)
    kinds = {t: lifetime_of(t) for t in shuffled.at(0).values()}
    check(any(k is Lifetime.FLEETING for k in kinds.values()) and all(isinstance(t, str) for t in kinds),
          "a shuffled caption is fleeting, and still an ordinary string")
    swapped = PromptTable(base, (CaptionDropout(p=1.0, mode="substitute"),), seed=5)
    own = 0
    for epoch in range(30):
        own += sum(swapped.prompt_at(i, epoch) == base[i] for i in base)
    check(own == 0, "a substituted caption is always another image's, never the image's own")
    drop = PromptTable(base, (CaptionDropout(p=1.0, mode="empty"),))
    check(all(lifetime_of(t) is Lifetime.STABLE for t in drop.at(0).values()), "dropout draws from a few results and stays stable")
    check(lifetime_of("plain str") is Lifetime.STABLE and Prompt("x", Lifetime.FLEETING) == "x", "a plain str counts as stable and a Prompt equals its text")

    from data.prompts import SplitTable
    tags = PromptTable(base)
    descriptions = PromptTable({"a": "a red ball, on grass, sunny", "b": "a blue box, on sand, cloudy", "c": "a green mat, on wood, dim"}, (TagShuffle(),), seed=1)
    split = SplitTable({"clip_l": tags, "clip_g": descriptions})
    sample = split.at(0)["a"]
    check(sample.text_for("clip_l") == "red, round, small" and sample.text_for("clip_g") and lifetime_of(sample) is Lifetime.FLEETING,
          "a split table gives each role its own chain; one fleeting part makes the prompt fleeting")
    check(len(split) == 3 and len(split.universe(0)) == 3 and split.at(0)["b"] != split.at(0)["c"], "one split prompt per image")
    raises(ValueError, lambda: split.with_stage(TagShuffle()), "stages after the pairing are refused", "before the captions are paired")

    kit = FakeKit()
    store = ConditioningStore(tmp / "cond", "ident", kit)
    raises(ValueError, lambda: ConditioningCache(kit).get(["a", "b"], [(64, 64)]), "a batch asked with fewer sizes than prompts is refused, not shortened", "2 prompts but 1 sizes")
    first = ConditioningCache(kit, store=store)
    prompts = [Prompt("keep me"), Prompt("let go", Lifetime.FLEETING)]
    check(first.warm(prompts) == 2 and len(store) == 1, "only the stable prompt is written to disk")
    second = ConditioningCache(kit, store=ConditioningStore(tmp / "cond", "ident", kit))
    check(second.warm(prompts) == 1 and second.loaded == 1, "a later run reads the stable prompt and encodes only the fleeting one")
    a, b = first.get(["keep me"]), second.get(["keep me"])
    check(torch.equal(a.ctx, b.ctx) and torch.equal(a.y, b.y), "what comes back from disk is what was stored")
    other = ConditioningCache(kit, store=ConditioningStore(tmp / "cond", "other-encoder", kit))
    check(other.warm(prompts) == 2, "another encoder identity never reads these entries")
    small = ConditioningStore(tmp / "small", "ident", kit, max_bytes=1)
    ConditioningCache(kit, store=small).warm(prompts)
    check(small.full and len(small) == 0, "a full store stops writing and says so; the run continues from memory")


def library_while_importing() -> None:
    """A page open, a poll or a thumbnail while an import runs must not wait for it: opening a library that is up to date does not write, and an import
    gives the write lock back between its batches."""
    import sqlite3
    from unittest import mock

    import data.library as library_module
    import storage.sqlite as sqlite_module

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        (tmp / "pictures").mkdir()
        for n in range(6):
            Image.new("RGB", (32, 32), (n * 40, 10, 200)).save(tmp / "pictures" / f"p{n}.png")
        ImageLibrary(tmp / "lib.sqlite").close()
        with mock.patch.object(sqlite_module, "BUSY_SECONDS", 0.2):
            writer = ImageLibrary(tmp / "lib.sqlite")
            writer._db.execute("insert or ignore into sets(name) values('held')")  # a write in progress, not yet committed
            try:
                reader = ImageLibrary(tmp / "lib.sqlite")
                seen = reader.sets()
                reader.close()
            except sqlite3.OperationalError as error:
                seen = f"locked: {error}"
            check(seen == ["all"], f"a library opens and reads while another connection is writing ({seen})")
            writer._db.rollback()
            writer.close()

            blocked: list[bool] = []

            def probe(done: int, total: int) -> None:
                other = sqlite3.connect(tmp / "lib.sqlite", timeout=0.05)
                try:
                    other.execute("insert or ignore into sets(name) values('probe')")
                    other.commit()
                    blocked.append(False)
                except sqlite3.OperationalError:
                    blocked.append(True)
                finally:
                    other.close()

            with mock.patch.object(library_module, "COMMIT_EVERY", 0.0):
                importer = ImageLibrary(tmp / "lib.sqlite")
                result = importer.ingest(tmp / "pictures", progress=probe)
                importer.close()
            check(result.added == 6 and len(blocked) == 6 and not any(blocked), f"an import lets other writers in between its pictures ({blocked})")
        old = sqlite3.connect(tmp / "old.sqlite")
        old.executescript(library_module._SCHEMA.split("create table if not exists scores")[0])
        old.commit()
        old.close()
        upgraded = ImageLibrary(tmp / "old.sqlite")
        check(upgraded.set_scores("brightness", {}) == 0, "a library made before a table existed gets it when it is opened")
        upgraded.close()


def default_set_holds_everything() -> None:
    """The default set is every image: pictures imported into another set are in it as well, and a library made when they were not is repaired when it is opened."""
    import sqlite3

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        (tmp / "pictures").mkdir()
        for n in range(3):
            Image.new("RGB", (16, 16), (n * 60, 9, 99)).save(tmp / "pictures" / f"p{n}.png")
        library = ImageLibrary(tmp / "lib.sqlite")
        library.ingest(tmp / "pictures", set_name="fresh")
        check(library.count("all") == 3 and library.count("fresh") == 3 and len(library.snapshot().ids) == 3, "pictures imported into a new set are in 'all' too")
        library.remove(library.ids("fresh")[:1], "fresh")
        check(library.count("all") == 3 and library.count("fresh") == 2, "taking one out of its set leaves it in 'all'")
        library.close()
        raw_db = sqlite3.connect(tmp / "lib.sqlite")
        raw_db.execute("delete from members where set_name='all'")
        raw_db.execute("pragma user_version = 1")
        raw_db.commit()
        raw_db.close()
        repaired = ImageLibrary(tmp / "lib.sqlite")
        check(repaired.count("all") == 3, "a library whose pictures missed 'all' gets them back when it is opened")
        repaired.close()


def library_browsing() -> None:
    """What the Datasets page relies on: paging with search, caption edits, sets, removal, and the store's create/delete/caches."""
    from data.store import DatasetStore

    tmp = Path(tempfile.mkdtemp())
    for n in range(5):
        Image.new("RGB", (64 + n, 64), (n * 40, 10, 10)).save(tmp / f"p{n}.png")
        (tmp / f"p{n}.txt").write_text(f"girl, tag{n}")
    store = DatasetStore(tmp / "datasets")
    store.create("mine")
    raises(FileExistsError, lambda: store.create("mine"), "creating a library twice")
    lib = store.library("mine")
    lib.ingest(tmp)
    check(lib.count() == 5 and len(lib.page(limit=2)) == 2 and len(lib.page(offset=4, limit=2)) == 1, "paging counts and slices")
    check(lib.count(query="tag3") == 1 and lib.page(query="tag3")[0]["captions"]["text"] == "girl, tag3", "search matches captions")
    ids = lib.ids()
    check(lib.edit_captions(ids, "text", "prepend", "trigger") == 5 and lib.edit_captions(ids, "text", "prepend", "trigger") == 0,
          "prepending a trigger word is idempotent")
    lib.edit_captions(ids, "text", "replace", "boy", find="girl")
    check(all("boy" in i["captions"]["text"] for i in lib.page()), "find and replace changes every caption")
    check(lib.add_to_set("pick", ids[:2]) == 2 and lib.count("pick") == 2 and lib.count() == 5, "a set holds some of the images")
    check(sorted(i["sets"] for i in lib.page() if i["id"] in ids[:2]) == [["pick"], ["pick"]] and lib.page(limit=1)[0]["sets"] in ([], ["pick"]),
          "each image lists the sets it is in, besides all")
    lib.set_caption(ids[4], "", "text")
    lib.add_channel("tags")
    lib.add_channel("desc")
    check(lib.count(missing="text") == 1 and lib.ids(missing="text") == [ids[4]] and lib.count(missing="tags") == 5, "missing keeps images without a caption in that channel")
    check(lib.select([ids[2], "gone", ids[0], ids[2]]) == [ids[2], ids[0]], "a scope of ids keeps their order and drops unknown and repeated ones")
    check(lib.select(None, "pick", missing="tags") == lib.ids("pick") and lib.select(None, missing="text") == [ids[4]], "a scope without ids is what the set and filters select")
    check(lib.uncaptioned(ids[3:]) == {"text": 1, "tags": 2, "desc": 2}, f"captions missing are counted per channel ({lib.uncaptioned(ids[3:])})")
    check(lib.snapshot(only=ids[1::-1]).ids == tuple(sorted(ids[:2])) and lib.snapshot("pick", only=ids[2:]).ids == (), "a snapshot can be narrowed to given ids of the set")
    lib.set_scores("sharp", {ids[0]: 0.5})
    check(lib.items([ids[0]])[0]["scores"] == {"sharp": 0.5} and lib.items([ids[1]])[0]["scores"] == {}, "an image's description carries its scores")
    raises(ValueError, lambda: lib.count(missing="nope"), "a missing filter on an unknown channel")
    stats = lib.stats()
    check(stats["bytes"] > 0 and sum(stats["orientation"].values()) == 5 and len(stats["covers"]) == 4, "stats carry size, orientation and cover images")
    lib.remove(ids[:1], "pick")
    check(lib.count("pick") == 1 and lib.count() == 5, "removing from a set keeps the image in the library")
    lib.remove(ids[1:2])
    check(lib.count() == 4 and lib.count("pick") == 0, "removing from the library removes it from every set")
    raises(ValueError, lambda: lib.delete_set("all"), "deleting the all set")
    lib.delete_set("pick")
    check("pick" not in lib.sets() and lib.stats()["images"] == 4, "a deleted set is gone and the stats follow")
    lib.close()
    (store.caches("mine") / "vae1").mkdir(parents=True)
    (store.caches("mine") / "vae1" / "a.bin").write_bytes(b"x" * 10)
    check(store.cache_report("mine") == [{"vae": "vae1", "label": "", "files": 1, "bytes": 10}], "a cache is listed with its size")
    LatentCache(store.caches("mine"), "vae2", LATENTS, label="SDXL VAE x.safetensors").close()
    check({r["vae"]: r["label"] for r in store.cache_report("mine")} == {"vae1": "", "vae2": "SDXL VAE x.safetensors"}, "a cache is listed by the label of its VAE")
    (store.caches("mine") / "vae3").mkdir()
    (store.caches("mine") / "vae3" / INDEX).write_bytes(b"not a database")
    check({r["vae"]: r["label"] for r in store.cache_report("mine")}["vae3"] == "", "a damaged cache is still listed, so it can be deleted")
    raises(LookupError, lambda: store.delete_cache("mine", "../x"), "a cache name that escapes the folder")
    store.delete_cache("mine", "vae1")
    store.delete("mine")
    check(store.names() == [] and (tmp / "p0.png").is_file(), "deleting a library leaves the image files alone")


def caption_channels() -> None:
    """Every library keeps its own caption channels: sidecars make them, they can be renamed and deleted."""
    tmp = Path(tempfile.mkdtemp())
    src = tmp / "src"
    src.mkdir()
    for n, name in enumerate(("a", "a.v2", "b")):
        Image.new("RGB", (64, 64), (n * 40,) * 3).save(src / f"{name}.png")
    for name, text in (("a.txt", "plain a"), ("a.v2.txt", "own of a.v2"), ("b.tags.txt", "x, y"), ("b.Bad Name.txt", "no"), ("b.mood.txt", "calm")):
        (src / name).write_text(text)
    lib = ImageLibrary(tmp / "lib.db")
    check(lib.channels() == [], "a new dataset has no caption channels")
    lib.ingest(src)
    check(sorted(lib.channels()) == ["mood", "tags", "text"], f"sidecar files make the channels their names say ({lib.channels()})")
    check(sorted(lib.snapshot().captions["text"].values()) == ["own of a.v2", "plain a"], "an image's own name wins over another image's channel sidecar")
    lib.rename_channel("mood", "feel")
    check("feel" in lib.channels() and "mood" not in lib.channels() and list(lib.snapshot().captions["feel"].values()) == ["calm"], "a renamed channel keeps its captions")
    check(lib.delete_channel("feel") == 1 and "feel" not in lib.channels(), "deleting a channel says how many captions went with it")
    raises(ValueError, lambda: lib.page(missing="nope"), "a filter on a channel the dataset lacks")
    raises(ValueError, lambda: lib.rename_channel("tags", "text"), "renaming onto an existing channel")
    raises(ValueError, lambda: lib.add_channel("No Good"), "a channel name with spaces and capitals")
    raises(ValueError, lambda: lib.snapshot(caption_required=["nope"]), "requiring a channel the dataset lacks")
    lib._db.execute("drop table channels")
    lib._db.execute("pragma user_version = 2")
    lib._db.commit()
    lib.close()
    lib = ImageLibrary(tmp / "lib.db")
    check(lib.channels() == ["text", "tags"], f"a library from before channel lists keeps those that hold captions ({lib.channels()})")
    lib.close()


def broken_encoder() -> None:
    print("a VAE that overflows is refused, not cached")

    class Overflowing(FakeEncoder):
        def encode(self, images):
            latents = super().encode(images)
            latents[-1, 0, 0, 0] = float("nan")
            return latents

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        folder = tmp / "images"
        folder.mkdir()
        make_images(folder)
        images = ImageLibrary(tmp / "lib.sqlite")
        images.ingest(folder)
        snapshot = images.snapshot()
        cache = LatentCache(tmp / "cache", "v", LATENTS)
        policy = SizePolicy(base=64, mode="fit", multiple=8)
        raises(RuntimeError, lambda: cache.build(snapshot, policy, Overflowing(), batch_size=4), "NaN latents are not written")
        check(len(cache.missing(snapshot, policy)) == len(snapshot.ids), "nothing from the failed build is kept")


def image_decoding() -> None:
    print("image decoding: orientation, transparency")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        policy = SizePolicy(base=64, mode="stretch", multiple=8)

        wide = Image.new("RGB", (96, 48), (200, 30, 30))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways: shown rotated a quarter turn, so 48 x 96
        wide.save(tmp / "rotated.jpg", exif=exif)
        check(image_size(tmp / "rotated.jpg") == (48, 96), "the library records the upright size")
        wide.save(tmp / "plain.jpg")
        check(image_size(tmp / "plain.jpg") == (96, 48), "an image without orientation keeps its size")

        grid = Image.new("RGB", (64, 32), (0, 0, 255))
        grid.paste((255, 0, 0), (0, 0, 32, 32))  # left half red
        grid.save(tmp / "grid.png", exif=exif)
        upright = load_crops(tmp / "grid.png", SizePolicy(base=64, mode="fit", multiple=8, max_aspect=4.0))[0]
        check(upright.shape[0] > upright.shape[1], "a rotated photo is cut upright, not sideways")
        check(upright[2, 32, 0] > 200 and upright[-3, 32, 2] > 200, "orientation 6 turns the left half to the top")

        ghost = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        ghost.putpixel((0, 0), (10, 200, 10, 255))
        ghost.save(tmp / "ghost.png")
        flat = load_crops(tmp / "ghost.png", policy)[0]
        check(flat[-1, -1].tolist() == [255, 255, 255], "transparent pixels become white, not the colour hidden under them")

        palette = Image.new("P", (16, 16), 0)
        palette.putpalette([0, 0, 0] + [0] * 765)
        palette.save(tmp / "palette.png", transparency=0)
        check(load_crops(tmp / "palette.png", policy)[0][4, 4].tolist() == [255, 255, 255], "a palette image with a transparent index is flattened too")


if __name__ == "__main__":
    run(main, broken_encoder, image_decoding, shape_limit, batch_area_limit, batch_ramp, resumed_stream, batch_order, packing, padding_fill, captioning, prompt_lifetimes_and_store, library_while_importing, default_set_holds_everything, library_browsing)
