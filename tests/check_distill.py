"""Distillation data (``research/distill``, ``research/hex/rotations.py``, ``research/hex/sixview.py``), on a CPU with stand-ins: the sampler's path trace, the plan, the
shard folders and their resume, the six turns of a hex field and a picture read through them, and the two passes (teacher states, hex views) over a stand-in teacher
and a tiny random Hex VAE. What no stand-in can say (how well a trained Hex VAE reads noisy states) is left to a run on the card."""

from __future__ import annotations

import hashlib
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from engine.generate.denoising import Denoising
from engine.generate.recipe import Recipe
from engine.generate.sampling import DPMPP2M, Euler
from research.distill.plan import TrajectoryPlan
from research.distill.shards import FolderMismatch, ShardStore
from research.distill.teacher import KIND as TRAJECTORIES, TeacherPass, fingerprint
from research.distill.views import KIND as VIEWS, HexViewPass, weights_digest
from research.distill import views as views_module
from research.hex.rotations import Rotations
from research.hex.sixview import SixViews
from research.hex.spec import GridSpec, VAESpec
from research.hex.saved import HexVAEModel
from tests.support import check, raises, run


class _Spec:
    pixel_multiple = 8

    def noise_shape(self, height: int, width: int) -> tuple[int, ...]:
        return (1, 4, height // 8, width // 8)


class _Family:
    generation = "eps"
    latent_spec = _Spec()


class _Teacher:
    """Predicts noise from the state and the prompt's number, and can be made to stop after some predictions."""

    def __init__(self, stop_after: int | None = None):
        self.calls, self.stop_after = 0, stop_after

    def predict(self, x_in, _t, conditioning):
        self.calls += 1
        return 0.3 * x_in + conditioning.view(-1, 1, 1, 1)


class _Text:
    def encode(self, prompts, _size=None):
        return torch.tensor([int(hashlib.md5(p.encode()).hexdigest()[:4], 16) / 65535.0 for p in prompts])


def _template(**kw) -> Recipe:
    return Recipe("", steps=5, cfg=4.0, sampler="euler", scheduler="normal", width=32, height=32, **kw)


def path_trace() -> None:
    sigmas = torch.tensor([10.0, 4.0, 1.0, 0.0])
    x0 = torch.randn(2, 4, 4, 4)
    seen = []
    clean = Euler().run(lambda x, s: x * 0.5, x0.clone(), sigmas, lambda i, x, s: seen.append((i, x.clone(), s)))
    check([i for i, _, _ in seen] == [0, 1, 2, 3] and [s for _, _, s in seen] == [10.0, 4.0, 1.0, 0.0], "Euler hands over every state of its path, the finished one with sigma 0")
    check(torch.equal(seen[0][1], x0) and torch.equal(seen[-1][1], clean), "the first state is the noise it starts from and the last is what it returns")
    step = seen[0][1] + (seen[0][1] - seen[0][1] * 0.5) / 10.0 * (4.0 - 10.0)
    check(torch.allclose(seen[1][1], step), "consecutive states follow the Euler step (the next state is a function of the current one)")
    check(torch.equal(Euler().run(lambda x, s: x * 0.5, x0.clone(), sigmas), clean), "tracing does not change the result")
    raises(ValueError, lambda: DPMPP2M().run(lambda x, s: x, x0, sigmas, lambda *a: None), "a multistep sampler refuses to be traced", "history")
    raises(ValueError, lambda: Denoising(_Family(), "cpu").check(Recipe("x", sampler="dpmpp_2m"), traced=True), "and so does the denoising check", "euler")
    Denoising(_Family(), "cpu").check(Recipe("x", sampler="euler"), traced=True)


def plan() -> None:
    prompts = tuple(f"p{i}" for i in range(5))
    a = TrajectoryPlan(prompts, 12, seed=7, shard=5)
    check(a.shards == 3 and list(a.of_shard(2)) == [10, 11], "12 trajectories in shards of 5 are 3 shards, the last with 2")
    check(len({a.trajectory(k)[0] for k in range(5)}) == 5 and len({a.trajectory(k)[1] for k in range(12)}) == 12, "the first round covers every prompt once and every seed is its own")
    check(all(a.trajectory(k) == TrajectoryPlan(prompts, 99, seed=7, shard=5).trajectory(k) for k in range(12)), "a longer plan keeps the trajectories of the shorter one")
    check(a.order == TrajectoryPlan(prompts, 3, seed=7).order and a.order != TrajectoryPlan(prompts, 3, seed=8).order, "the prompt order depends on the seed and the prompts only")
    raises(IndexError, lambda: a.trajectory(12), "no trajectory past the count")


def shards() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = ShardStore(tmp, "trajectories", {"steps": 5, "model": "a"}).open({"count": 3})
        store.write(1, {"states": torch.arange(6.0).view(2, 3)}, {"prompts": ["x", "y"]})
        (Path(tmp) / "shard-000002.safetensors.123.0.tmp").write_bytes(b"half")
        again = ShardStore(tmp, "trajectories", {"steps": 5, "model": "a"}).open()
        tensors, record = again.read(1)
        check(again.done() == {1} and record == {"prompts": ["x", "y"]} and torch.equal(tensors["states"], torch.arange(6.0).view(2, 3)), "a shard reads back whole")
        check(not list(Path(tmp).glob("*.tmp")) and again.info == {"count": 3}, "a half-written file is cleaned up and the manifest's notes are kept")
        raises(FolderMismatch, lambda: ShardStore(tmp, "trajectories", {"steps": 6, "model": "a"}).open(), "other settings are refused and named", "steps")
        raises(FolderMismatch, lambda: ShardStore(tmp, "hex-views", {"steps": 5, "model": "a"}).open(), "another kind of data is refused", "hex-views")


def _harvest(directory: Path, stop_after: int | None = None, count: int = 6) -> tuple[ShardStore, TeacherPass, _Teacher]:
    prompts = tuple(f"caption {i}" for i in range(4))
    template, plan = _template(), TrajectoryPlan(prompts, count, seed=3, shard=2)
    store = ShardStore(directory, TRAJECTORIES, fingerprint(plan, template, "stand-in")).open()
    teacher = _Teacher()

    def should_stop() -> bool:
        return stop_after is not None and teacher.calls >= stop_after

    harvest = TeacherPass(store, plan, template, Denoising(_Family(), "cpu", should_stop), teacher, _Text(), batch=2)
    return store, harvest, teacher


def teacher_pass() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        whole, harvest, _ = _harvest(Path(tmp) / "whole")
        check(harvest.run() == 3 and whole.done() == {0, 1, 2}, "the teacher pass writes every shard of the plan")
        tensors, record = whole.read(0)
        states = tensors["states"]
        check(states.shape == (2, 6, 4, 4, 4) and states.dtype == torch.float16, f"a shard holds (trajectories, steps + 1, C, h, w) float16 states ({tuple(states.shape)})")
        check(len(record["sigmas"]) == 6 and record["sigmas"][-1] == 0.0 and len(record["prompts"]) == 2, "with the sigma of every state and the prompt and seed of every trajectory")
        check(float(states[:, 0].float().std()) > 10, f"the first state is the sampler's large noise (std {float(states[:, 0].float().std()):.1f})")

        broken, harvest, teacher = _harvest(Path(tmp) / "cut", stop_after=15)
        try:
            harvest.run()
        except InterruptedError:
            pass
        kept = broken.done()
        check(kept == {0}, f"a stop in the middle keeps the finished shards and loses only the one in progress ({sorted(kept)})")
        resumed, harvest, _ = _harvest(Path(tmp) / "cut")
        check(harvest.run() == 3 - len(kept) and resumed.done() == {0, 1, 2}, "a restart writes only the missing shards")
        same = all(torch.equal(whole.read(i)[0]["states"], resumed.read(i)[0]["states"]) for i in range(3))
        check(same, "and the data equals an uninterrupted run's: the same prompts and seeds, whenever it stopped")
        _, harvest, _ = _harvest(Path(tmp) / "cut", count=8)
        check(harvest.run() == 1, "a longer plan adds shards to the same folder")


def _model(levels: int = 3) -> HexVAEModel:
    grid = GridSpec("hex", rows=32, columns=48, density=1.0, levels=levels, tight=True)
    spec = VAESpec((8,) + (16,) * levels, 1, 4, 3, 4)
    torch.manual_seed(0)
    return HexVAEModel(dict(spec.build(grid.build()).state_dict()), 0, {}, {"grid": grid.as_dict(), "vae": spec.as_dict(), "latent_scale": 1.5})


def turns() -> None:
    patch, big = (16, 32), (32, 64)
    rot = Rotations(patch, big, "cpu")
    field = torch.randn(2, 3, 2, *big)
    frames = rot.frames(field)
    check(frames.shape == (12, 3, 2, *patch) and rot.complete, "six frames per field, every cell of them real content")
    check(torch.equal(frames[:2], rot.centre(field)), "turn 0 is the unturned window")
    check(torch.allclose(rot.average(frames, 2), rot.centre(field), atol=1e-6), "turning the frames back and averaging them returns the window exactly")
    check(not Rotations(patch, patch, "cpu").complete, "a field no bigger than the window leaves empty corners in the turned frames")
    raises(ValueError, lambda: Rotations((16, 32), (33, 64), "cpu"), "a big field off the window's centre cell is refused", "centre")


def six_views() -> None:
    model = _model()
    for height, width in ((96, 96), (80, 160)):
        views = SixViews(model, height, width, "cpu")
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij")
        pictures = torch.stack([torch.stack([(2 * xx + k * yy).sin().mul(0.8) for k in range(3)]), torch.stack([(yy * 3 - xx).cos().mul(0.7) for _ in range(3)])])
        field = views.turns.average(views.frames(pictures), 2)
        back = views.picture(field)
        mse = float((back - pictures).pow(2).mean())
        check(back.shape == pictures.shape and 10 * math.log10(4 / mse) > 30, f"{height}x{width}: the six turns averaged back read as the picture, aligned to the pixel ({10 * math.log10(4 / mse):.1f} dB)")
        latents = views.encode(pictures)
        check(latents.shape == (2, *views.latent_shape) and latents.shape[1] == 6, f"{height}x{width}: six latents per picture, {tuple(latents.shape[1:])}")
        check(views.decode(latents).shape == pictures.shape, f"{height}x{width}: and six decodes make a picture of the same size")
        check(not torch.allclose(latents[:, 0], latents[:, 1]), f"{height}x{width}: the turns differ")
    raises(ValueError, lambda: SixViews(HexVAEModel({}, 0, {}, {"grid": GridSpec("square", 32, 32, 1.0, 2).as_dict(), "vae": {}}), 64, 64, "cpu"), "a square-grid VAE is refused", "hex")


def hex_pass() -> None:
    model = _model()
    views = SixViews(model, 64, 64, "cpu")
    decoded = []

    def decode(latent):  # a stand-in picture decoder: upsample the four channels' first three
        decoded.append(latent.clone())
        return ((F.interpolate(latent[:, :3], size=(64, 64)).tanh() + 1) * 127.5).round().to(torch.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        source, harvest, _ = _harvest(Path(tmp) / "t")
        harvest.run()
        shown = []
        for scaling in ("network", "state"):
            destination = ShardStore(Path(tmp) / scaling, VIEWS, views_module.fingerprint(source, views, scaling, weights_digest(model.state))).open()
            decoded.clear()
            hexes = HexViewPass(source, destination, views, decode, scaling, group=3, show=lambda a, b: shown.append((a.shape, b.shape)))
            check(hexes.run() == 3 and destination.done() == {0, 1, 2}, f"{scaling}: one hex shard for every trajectory shard")
            tensors, record = destination.read(0)
            check(tensors["views"].shape == (2, 6, 6, *views.latent_shape[1:]) and tensors["views"].dtype == torch.bfloat16 and record["scaling"] == scaling,
                  f"{scaling}: (trajectories, steps + 1, 6, C, 2, r, j) bfloat16 ({tuple(tensors['views'].shape)})")
            first_state = source.read(0)[0]["states"][0, 0].float()
            expected = first_state / math.sqrt(source.read(0)[1]["sigmas"][0] ** 2 + 1) if scaling == "network" else first_state
            check(torch.allclose(decoded[0][0], expected, atol=1e-3), f"{scaling}: the decoder is given the state {'divided by sqrt(sigma^2 + 1)' if scaling == 'network' else 'as it is'}")
        check(shown and shown[0] == ((6, 3, 64, 64), (6, 3, 64, 64)), "the first path of the first shard is handed over, with its six-view rebuild, to be shown")
        part = ShardStore(Path(tmp) / "part", VIEWS, views_module.fingerprint(source, views, "network", weights_digest(model.state))).open()
        (Path(tmp) / "network" / "shard-000001.safetensors").replace(part.path(1))
        resumed = HexViewPass(source, part, views, decode, "network", group=3)
        check(resumed.pending() == [0, 2] and resumed.run() == 2 and part.done() == {0, 1, 2}, "a restart converts only the trajectory shards without a hex shard")
        other = _model()
        other.state["stem.weight"] = other.state["stem.weight"] + 1.0 if "stem.weight" in other.state else other.state[next(iter(other.state))] + 1.0
        check(weights_digest(other.state) != weights_digest(model.state), "a VAE that has trained on has another identity")
        raises(FolderMismatch, lambda: ShardStore(Path(tmp) / "network", VIEWS, views_module.fingerprint(source, views, "network", weights_digest(other.state))).open(),
               "so its views never mix into a folder made with the old one", "vae")


def nodes() -> None:
    """The two nodes, wired the way a graph wires them, on a fake family: shards appear, a second run adds nothing, other settings are refused, the first path is pictured."""
    from data.library import ImageSet
    from engine.conditioner import Conditioner
    from engine.generate.spec import SamplingSpec
    from families.api.parts import PartInfo, PartKind, make_part
    from graph import Environment, ExecutionContext
    from graph.settings import SettingsRegistry
    from nodes.research.hex_views import HexViewsNode
    from nodes.research.teacher_trajectories import TeacherTrajectoriesNode

    class Net:
        def __init__(self):
            self.teacher = _Teacher()
            self.predict = self.teacher.predict

        def module(self):
            return torch.nn.Identity()

        def to(self, *_):
            return self

        def eval(self):
            return self

    class Codec:
        def release(self):
            pass

        def decode(self, latents):
            return ((F.interpolate(latents[:, :3], size=(64, 64)).tanh() + 1) * 127.5).round().to(torch.uint8)

    class Family:
        generation = "eps"
        latent_spec = _Spec()

        def load_denoiser(self, *_, **__):
            return Net()

        def load_vae(self, *_, **__):
            return Codec()

    class Text(Conditioner):
        def __init__(self):
            self.text = _Text()

        def encode(self, prompts, sizes=None):
            return self.text.encode(prompts, sizes)

    imgs = ImageSet(("a", "b", "c"), {}, {}, {"text": {"a": "a red cat", "b": "a blue dog", "c": ""}})
    denoiser = make_part("sdxl", "unet.safetensors", PartInfo(PartKind.DENOISER, "denoiser", "", 1, "F16", 1))
    vae = make_part("sdxl", "vae.safetensors", PartInfo(PartKind.VAE, "vae", "", 1, "F16", 1))
    ctx = ExecutionContext(env=Environment({"families": lambda _id: Family()}), settings=SettingsRegistry().snapshot({"device.default": "cpu", "precision.vae": "fp32"}))
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        sampling = SamplingSpec(Recipe("", steps=5, cfg=4.0, sampler="euler", scheduler="normal", width=64, height=64))
        node = TeacherTrajectoriesNode(ctx.scoped("t", TeacherTrajectoriesNode.READS_SETTINGS, "TeacherTrajectoriesNode"))
        args = dict(denoiser=denoiser, conditioner=Text(), sampling=sampling, dataset=imgs, trajectories=5, shard=2, batch=2, directory=str(tmp / "t"))
        folder = node.build(**args)["folder"]
        store = ShardStore.existing(folder, TRAJECTORIES)
        check(store.done() == {0, 1, 2} and store.info["prompts"] == 2, f"Teacher Trajectories wrote 3 shards for 2 distinct non-empty captions ({sorted(store.done())})")
        shape = store.read(2)[0]["states"].shape
        check(shape == (1, 6, 4, 8, 8), f"in the sampler's latent shape, the last shard holding the one trajectory left ({tuple(shape)})")
        before = (store.path(0).stat().st_mtime_ns, store.path(2).stat().st_mtime_ns)
        node.build(**args)
        check(before == (store.path(0).stat().st_mtime_ns, store.path(2).stat().st_mtime_ns), "a second run with the same settings writes nothing")
        node.build(**{**args, "trajectories": 7})
        check(store.done() == {0, 1, 2, 3}, "a longer plan adds the shards it needs")
        different = SamplingSpec(Recipe("", steps=6, cfg=4.0, sampler="euler", scheduler="normal", width=64, height=64))
        raises(Exception, lambda: node.build(**{**args, "sampling": different}), "other sampling settings are refused for the same folder", "settings")
        raises(Exception, lambda: node.build(**{**args, "sampling": SamplingSpec(Recipe("", sampler="dpmpp_2m", width=64, height=64)), "directory": str(tmp / "x")}),
               "a multistep sampler is refused", "euler")

        views = HexViewsNode(ctx.scoped("v", HexViewsNode.READS_SETTINGS, "HexViewsNode"))
        out = views.build(trajectories=folder, hex_vae=_model(), vae=vae, scaling="network", group=3, directory=str(tmp / "v"))["folder"]
        converted = ShardStore.existing(out, VIEWS)
        check(converted.done() == {0, 1, 2, 3} and converted.info["latent_scale"] == 1.5, f"Hex Views wrote a hex shard for each of the 4 trajectory shards ({sorted(converted.done())})")
        check((tmp / "v" / "previews" / "first_path.png").is_file(), "and pictured the first path")
        raises(Exception, lambda: views.build(trajectories=str(tmp / "nothing"), hex_vae=_model(), vae=vae, directory=str(tmp / "v2")), "a folder that is not a harvest is refused", "manifest")


if __name__ == "__main__":
    run(path_trace, plan, shards, teacher_pass, turns, six_views, hex_pass, nodes)
