"""LoRA training graphs for SDXL and Anima."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from graph import GraphDoc

from .builder import Builder


@dataclass(frozen=True)
class SdxlLoraOptions:
    """The choices of the SDXL LoRA starter, with the defaults the command line also uses. Optional features are off at their defaults."""

    name: str = "lora"
    resolution: int = 1024
    batch_size: int = 1
    accumulation: int = 1
    steps: int = 1000
    epochs: int = 0
    save_every: int = 250
    save_every_epoch: int = 0
    save_probe: bool = False
    lr: float = 1e-4
    schedule: str = "constant"
    warmup: int = 0
    warmup_start: float = 0.0
    warmup_scout: bool = False
    optimizer: str = "AdamWNode"
    fused: bool = False
    rank: int = 16
    alpha: float | None = None
    lora_plus: float = 1.0
    lora_compute: str = "activation"  # activation: bf16 low-rank path (fast); float32: full-precision adapter math (slower, cleaner)
    weighting: str = ""  # empty: the family's starter weighting (SDXL min_snr, Anima uniform)
    latent_mode: str = "fit"  # fit splits over-long images into crops; center_crop/pad/stretch keep one sample per image
    caption_channel: str = ""  # empty: the Captions node's own default; set to train only images captioned in that channel
    init_adapter: str = ""
    lr_regions: str = ""
    clean: float = 0.0
    clean_at: int = 0
    clean_steps: int = 200
    clean_mode: str = "element"
    clean_lr: float = 0.1
    clean_sparsity: float = 0.0
    clean_freeze: bool = True
    clean_scope: str = "global"
    clean_drop: str = ""
    clean_rescale: bool = False
    stages: tuple[str, ...] = ()
    stage_warmup: int = 20
    anchor: float = 0.0
    anchor_every: int = 2
    anchor_prompts: str = ""
    checkpointing: bool = True
    graph: bool = False
    persist_conditioning: bool = False
    max_shapes: int = 0
    batch_area: float = 0.0
    pack: float = 0.0
    fill: str = "zero"
    auto_caption: bool = False
    tag_swap: bool = False
    time_balance: str = "off"
    balance_sampling: float = 0.0
    regions: int = 1
    regions_from: int = 0
    regions_span: int = 120
    score_channel: str = ""  # empty: every image trains at strength 1; a score channel of the dataset makes each image train at the strength its score asks for
    score_at_middle: float = 1.0
    score_limit: float = 1.0
    score_normalise: str = "linear"
    range_soft: float | None = None  # None: the noise ranges set on images are ignored; a number switches them on, with that soft edge (0 = hard)
    resume_every: int = 0
    batch_first: int = 0
    batch_first_steps: int = 200
    ema: str = ""
    aligned_init: int = 0
    gradient_policy: str | None = None  # None: equal with several regions, mean otherwise
    policy_normalize: bool = True
    policy_floor: float = 0.0
    policy_calibrate_every: int = 0
    trend_boost: float = 0.0
    trend_mode: str = "trend"
    trend_penalty: float = 0.0
    samples_every: int = 0  # pictures of the samples_prompts after every this many steps, to compare the progress (0 = off)
    samples_prompts: str = ""  # separated by |
    samples_negative: str = ""
    samples_seeds: int = 1
    samples_steps: int = 20


@dataclass(frozen=True)
class Stage:
    """One stretch of a staged run: ``steps`` at ``lr`` (None: the run's rate), ended by a cleaning to ``keep`` of the adapter (0: none)."""

    steps: int
    lr: float | None = None
    keep: float = 0.0
    mode: str = "magnitude"


def parse_stages(specs: tuple[str, ...] | list[str]) -> tuple[Stage, ...]:
    """Reads ``STEPS[@LR][:KEEP[/MODE]]`` (for example ``600:0.08``, ``400@5e-5:0.15/product``)."""
    stages = []
    for spec in specs:
        head, _, tail = spec.partition(":")
        count, _, rate = head.partition("@")
        keep, _, mode = tail.partition("/")
        try:
            stage = Stage(int(count), float(rate) if rate else None, float(keep) if keep else 0.0, mode or "magnitude")
        except ValueError as error:
            raise ValueError(f"a stage is STEPS[@LR][:KEEP[/MODE]], for example 600:0.08 or 400@5e-5:0.15; got {spec!r}") from error
        if stage.steps < 1 or not 0.0 <= stage.keep < 1.0 or (stage.lr is not None and stage.lr <= 0) or (tail and not keep):
            raise ValueError(f"stage {spec!r}: steps must be at least 1, the learning rate above 0 and the kept share between 0 and 1 (exclusive)")
        stages.append(stage)
    kept = [stage.keep for stage in stages if stage.keep]
    if kept != sorted(kept):
        raise ValueError("stages: the kept share is the share of the whole adapter that is frozen in total, so it can only grow from stage to stage")
    return tuple(stages)


class _SdxlLora:
    """Builds the SDXL LoRA graph in groups: data, model and optimizer, trainer and saver, then the optional extras.

    A family with other model files, encoders or objective subclasses it and overrides the hooks below."""

    SCHEDULES = {"constant": "ConstantLRNode", "cosine": "CosineLRNode"}
    LATENT_STEP: dict = {"step": 64}  # sides snapped to the 64px grid inference buckets use, so shapes need no merged-shape padding
    BUCKET_MULTIPLE = 8  # latent px; 64px at SDXL's factor of 8
    WEIGHTING = "min_snr"
    SAMPLES_SAMPLER = "dpmpp_2m"
    vae_node = "model"

    def _load_models(self) -> None:
        src_class, src_params = self.source or ("LoadModelNode", {"file": self.model})
        self.b.add("model", src_class, **src_params)

    def _encoder_wires(self) -> list[tuple[str, str, str, str]]:
        return [("model", "clip_l", "conditioner", "encoders"), ("model", "clip_g", "conditioner", "encoders")]

    def _noiser_params(self) -> dict:
        return {}

    def __init__(self, model: str, dataset: str, output: str, options: SdxlLoraOptions, source: tuple[str, dict] | None):
        self.o, self.dataset, self.output, self.source, self.model = options, dataset, output, source, model
        self.b = Builder()
        self.prompts = "tag_swap" if options.tag_swap else "captions"
        self.stages = parse_stages(options.stages)
        if self.stages and options.clean:
            raise ValueError("--stage describes the cleanings of the run; it cannot be combined with --clean")

    def build(self, settings: dict | None, overrides: dict[str, dict] | None) -> GraphDoc:
        self._data()
        self._model_and_optimizer()
        self._training_and_saving()
        self._extras()
        self._samples()
        self._resume(settings, overrides)
        self._override(overrides or {})
        return self.b.doc(settings or {})

    def _data(self) -> None:
        o, b, dataset = self.o, self.b, self.dataset
        self._load_models()
        b.add("images", "DatasetLibraryNode", dataset=dataset,
              **({"caption_required": o.caption_channel} if o.caption_channel else {}))
        b.add("latents", "LatentCacheNode", base=o.resolution, mode=o.latent_mode, **self.LATENT_STEP)
        b.add("captions", "CaptionsNode", **({"channel": o.caption_channel} if o.caption_channel else {}))
        if o.auto_caption:  # fills empty captions in the library first, then the prompts read them
            b.add("autocaption", "AutoCaptionNode")
        if o.tag_swap:  # reduces every caption to one random tag per epoch: an experiment, not a default
            b.add("tag_swap", "TagSwapNode")
        b.add("buckets", "BucketerNode", multiple=self.BUCKET_MULTIPLE, max_shapes=o.max_shapes, batch_area=o.batch_area, pack=o.pack, fill=o.fill, keep_incomplete=True)
        b.add("noiser", "NoiserNode", **self._noiser_params(), **({"regions": o.regions, "layout": "strata"} if o.regions > 1 else {}))
        b.add("batcher", "BatcherNode", batch_size=o.batch_size)
        b.add("blend", "BlendConditioningNode")  # identity until its strength is raised
        b.add("conditioner", "ConditionerNode", persist=o.persist_conditioning)
        captioned = [("images", "dataset", "autocaption", "dataset"), ("autocaption", "dataset", "captions", "dataset")] if o.auto_caption \
            else [("images", "dataset", "captions", "dataset")]
        if o.tag_swap:
            b.wires.append(("captions", "prompts", "tag_swap", "prompts"))
        b.wires += [*captioned, (self.vae_node, "vae", "latents", "vae"), ("images", "dataset", "latents", "dataset"),
                    ("latents", "latents", "buckets", "latents"),
                    ("model", "denoiser", "noiser", "denoiser"), ("latents", "latents", "batcher", "latents"),
                    (self.prompts, "prompts", "batcher", "prompts"), ("noiser", "noiser", "batcher", "noiser"),
                    ("buckets", "buckets", "batcher", "buckets"), *self._encoder_wires(), (self.prompts, "prompts", "conditioner", "prompts")]
        b.events.append(("batcher", "prompts_changed", "conditioner", "prompts_changed"))

    def _model_and_optimizer(self) -> None:
        o, b = self.o, self.b
        b.add("adapter", "InjectAdapterNode", rank=o.rank, alpha=float(o.alpha if o.alpha is not None else o.rank), checkpointing=o.checkpointing, lora_plus=o.lora_plus, lora_compute=o.lora_compute,
              **({"lr_regions": o.lr_regions} if o.lr_regions else {}))
        trained = "adapter"
        if o.init_adapter:  # training continues an adapter made earlier
            b.add("start", "LoadAdapterNode", file=o.init_adapter)
            b.wires.append(("adapter", "model", "start", "model"))
            trained = "start"
        self.trained = trained
        b.add("optimizer", o.optimizer, fused=o.fused)
        if o.schedule not in self.SCHEDULES:
            raise ValueError(f"no schedule called {o.schedule!r}; choose from {', '.join(self.SCHEDULES)}")
        b.add("schedule", self.SCHEDULES[o.schedule], lr=o.lr)
        if o.warmup_scout and not o.warmup:
            raise ValueError("a scout needs a warmup: set --warmup to the number of scout steps")
        if o.warmup_scout and o.warmup_start <= o.lr:
            raise ValueError("--warmup-scout throws the warmup's weights away; set --warmup-start above --lr so the warmup "
                             "finds directions at a higher rate")
        if self.stages:
            ends = [sum(stage.steps for stage in self.stages[:i + 1]) for i in range(len(self.stages))]
            b.addon("schedule", "stages", "StagedRateAddon", boundaries=",".join(map(str, ends[:-1])), warmup=o.stage_warmup,
                    ratios=",".join(f"{(stage.lr or o.lr) / o.lr:g}" for stage in self.stages))
        b.add("weighting", "LossWeightingNode", kind=o.weighting or self.WEIGHTING)
        b.wires.append(("model", "denoiser", "adapter", "denoiser"))

    def _training_and_saving(self) -> None:
        o, b = self.o, self.b
        b.add("trainer", "DiffusionTrainerNode", steps=sum(stage.steps for stage in self.stages) if self.stages else o.steps, epochs=o.epochs, accumulation=o.accumulation, graph=o.graph)
        policy = o.gradient_policy or ("equal" if o.regions > 1 else "mean")
        if policy != "mean":
            b.addon("trainer", "policy", "GradientPolicyAddon", policy=policy, normalize=o.policy_normalize, floor=o.policy_floor,
                    calibrate_every=o.policy_calibrate_every)
        if o.trend_boost:
            b.addon("trainer", "trend", "TrendWeightingAddon", boost=o.trend_boost, mode=o.trend_mode, penalty=o.trend_penalty)
        if o.clean:
            b.addon("trainer", "cleaner", "CleanerAddon", keep=o.clean, at=o.clean_at, steps=o.clean_steps, mode=o.clean_mode, lr=o.clean_lr,
                    sparsity=o.clean_sparsity, freeze=o.clean_freeze, directory=f"{self.output}/clean", scope=o.clean_scope, drop=o.clean_drop,
                    rescale=o.clean_rescale)
        if any(stage.keep for stage in self.stages):
            ends = [sum(stage.steps for stage in self.stages[:i + 1]) for i in range(len(self.stages))]
            events = ",".join(f"{end}:{stage.keep:g}:{stage.mode}" for end, stage in zip(ends, self.stages, strict=True) if stage.keep)
            b.addon("trainer", "cleaner", "CleanerAddon", keep=next(s.keep for s in self.stages if s.keep), events=events, steps=o.clean_steps, lr=o.clean_lr,
                    sparsity=o.clean_sparsity, freeze=o.clean_freeze, directory=f"{self.output}/clean", scope=o.clean_scope, drop=o.clean_drop, rescale=o.clean_rescale)
        if o.anchor:
            b.addon("trainer", "anchor", "AnchorAddon", weight=o.anchor, every=o.anchor_every, prompts=o.anchor_prompts)
        if o.aligned_init and o.init_adapter:
            raise ValueError("--aligned-init sets the starting point of a fresh adapter; it cannot be combined with --init-adapter")
        if o.aligned_init:
            b.addon("trainer", "aligned_init", "AlignedInitAddon", batches=o.aligned_init)
        if o.warmup:
            b.addon("trainer", "warmup", "WarmupAddon", steps=o.warmup, start=o.warmup_start, scout=o.warmup_scout)
        b.addon("graph", "save_steps", "EveryNSteps", every=o.save_every)
        if o.save_every_epoch:
            b.addon("graph", "save_epochs", "EveryEpoch", every=o.save_every_epoch)
        b.add("saver", "SaveAdapterNode", directory=self.output, name=o.name, probe=o.save_probe)
        b.wires += [("batcher", "batches", "trainer", "batches"), (self.trained, "model", "trainer", "model"),
                    ("conditioner", "conditioner", "blend", "conditioner"), ("blend", "conditioner", "trainer", "conditioner"), ("optimizer", "optimizer", "trainer", "optimizer"),
                    ("schedule", "schedule", "trainer", "schedule"), ("weighting", "weighting", "trainer", "weighting"), ("trainer", "session", "saver", "session")]
        b.events.append(("trainer", "ended", "saver", "checkpoint"))
        if o.save_probe:
            b.wires.append(("blend", "conditioner", "saver", "conditioner"))

    def _extras(self) -> None:
        o, b = self.o, self.b
        if o.ema:  # averages of the adapter weights, written beside every saved file
            b.add("ema", "AdapterEmaNode", sigma_rel=o.ema)
            b.wires.append(("ema", "ema", "trainer", "ema"))
        if o.regions_from:
            b.addon("noiser", "ladder", "RegionLadderAddon", start=o.regions_from, span=o.regions_span)
        if o.score_channel:
            b.add("strengths", "ScoreStrengthNode", channel=o.score_channel, at_middle=o.score_at_middle, limit=o.score_limit, normalise=o.score_normalise)
            b.wires += [("images", "dataset", "strengths", "dataset"), ("strengths", "strengths", "trainer", "strengths")]
        if o.range_soft is not None:
            b.addon("noiser", "windows", "NoiseWindowsAddon", soft=o.range_soft)
        if o.batch_first:
            b.addon("batcher", "ramp", "BatchRampAddon", size=o.batch_first, batches=o.batch_first_steps)
        if o.time_balance != "off" or o.balance_sampling > 0:
            b.add("balance", "TimeBalanceNode", mode=o.time_balance, sample_bias=o.balance_sampling)
            b.wires += [("balance", "balance", "trainer", "balance"), ("balance", "balance", "noiser", "balance")]

    def _samples(self) -> None:
        """Training Samples with one Encode Prompt for each prompt: the same pictures drawn every ``samples_every`` steps, side by side."""
        o, b = self.o, self.b
        if not o.samples_every:
            return
        prompts = [prompt.strip() for prompt in o.samples_prompts.split("|") if prompt.strip()]
        if not prompts:
            raise ValueError("samples_every needs samples_prompts: what to draw, separated by |")
        b.add("sampling", "SamplingSettingsNode", steps=o.samples_steps, width=o.resolution, height=o.resolution, sampler=self.SAMPLES_SAMPLER)
        b.add("samples", "TrainingSamplesNode", every=o.samples_every, seeds=o.samples_seeds, directory=f"{self.output}/samples", name=o.name)
        b.wires += [("trainer", "session", "samples", "session"), (self.vae_node, "vae", "samples", "vae"), ("sampling", "sampling", "samples", "sampling")]
        for index, prompt in enumerate(prompts):
            uid = f"sample_prompt_{index}"
            b.add(uid, "EncodePromptNode", prompt=prompt, negative=o.samples_negative)
            b.wires += [(source, port, uid, "encoders") for source, port, _, _ in self._encoder_wires()]
            b.wires.append((uid, "encoding", "samples", "encodings"))

    def _resume(self, settings: dict | None, overrides: dict[str, dict] | None) -> None:
        """Periodic training states and continuing from the newest. The run's identity is a hash of everything that shapes it except how long it
        runs and when it saves, so a longer run may continue a shorter one and a different run never picks up this one's state."""
        o, b = self.o, self.b
        if not o.resume_every:
            return
        shaping = {k: v for k, v in asdict(o).items() if k not in ("steps", "epochs", "save_every", "save_every_epoch", "resume_every", "name") and not k.startswith("samples_")}
        identity = hashlib.sha256(json.dumps([shaping, self.model, self.dataset, settings, overrides, self.source], sort_keys=True, default=str).encode()).hexdigest()[:16]
        b.add("resume", "ResumePointNode", directory=f"{self.output}/resume", identity=identity)
        b.add("resume_saver", "ResumeSaverNode", every=o.resume_every)
        b.wires += [("trainer", "session", "resume_saver", "session"), ("resume", "point", "resume_saver", "point"),
                    ("resume", "start_step", "trainer", "start_step"), ("resume", "skip", "batcher", "skip")]
        b.events += [("trainer", "opening", "resume_saver", "opening"), ("trainer", "step_finished", "resume_saver", "step"),
                     ("trainer", "ended", "resume_saver", "checkpoint")]

    def _override(self, overrides: dict[str, dict]) -> None:
        names = [n for n, _, _ in self.b.nodes]
        addons = [i for _, i, _, _ in self.b.addons]
        for node, params in overrides.items():
            if node in names:
                next(p for n, _, p in self.b.nodes if n == node).update(params)
            elif node in addons:
                next(p for _, i, _, p in self.b.addons if i == node).update(params)
            else:
                raise ValueError(f"no node or addon called {node!r} in this graph (nodes: {', '.join(names)}; addons: {', '.join(addons)}); "
                                 f"settings such as memory.vram_max_mb are not node parameters")


@dataclass(frozen=True)
class AnimaLoraOptions(SdxlLoraOptions):
    """The Anima LoRA starter: SDXL's choices plus the two files Anima keeps apart from the DiT, and the flow objective's."""

    text_encoder: str = ""
    vae: str = ""
    sampler: str = "sigmoid"
    shift: float | None = None
    max_shapes: int = 16  # Anima keeps shape merging for now: its bucketing is not yet retuned or card-tested
    pack: float = 0.3


class _AnimaLora(_SdxlLora):
    """Anima: three files (DiT with its text adapter, Qwen3, VAE), flow matching, latents on a 16 px grid."""

    LATENT_STEP = {"step": 16}
    BUCKET_MULTIPLE = 4
    WEIGHTING = "uniform"
    SAMPLES_SAMPLER = "euler"
    vae_node = "vae"

    def _load_models(self) -> None:
        b, o = self.b, self.o
        if self.source:
            b.add("model", self.source[0], **self.source[1])
            self.vae_node, self.text_node = "model", "model"
            return
        if not (o.text_encoder and o.vae):
            raise ValueError("the Anima starter needs the text encoder (Qwen3) and VAE files beside the DiT")
        b.add("model", "LoadModelNode", scope="diffusion_models", file=self.model)
        b.add("text", "LoadModelNode", scope="text_encoders", file=o.text_encoder)
        b.add("vae", "LoadModelNode", scope="vae", file=o.vae)
        self.text_node = "text"

    def _encoder_wires(self) -> list[tuple[str, str, str, str]]:
        return [(self.text_node, "qwen3", "conditioner", "encoders")]

    def _noiser_params(self) -> dict:
        return {"mode": self.o.sampler, **({"shift": self.o.shift} if self.o.shift else {})}


def sdxl_lora(*, model: str, dataset: str, output: str, settings: dict | None = None, source: tuple[str, dict] | None = None,
              overrides: dict[str, dict] | None = None, **options) -> GraphDoc:
    """SDXL LoRA training: dataset, latent cache, prompts, buckets, conditioner, adapter, optimizer, trainer, saver.

    ``options`` are the fields of ``SdxlLoraOptions``. ``source`` replaces Load Model (tests hand in a stand-in); ``overrides`` sets extra
    parameters by node name."""
    return _SdxlLora(model, dataset, output, SdxlLoraOptions(**options), source).build(settings, overrides)


@dataclass(frozen=True)
class BestSoFarOptions(SdxlLoraOptions):
    """The SDXL LoRA starter with the tested combination as its defaults: three timesteps per image falling from nine over 120 batches (equal-length
    region gradients), a 50-step warmup, a gradient-aligned start from 4 batches, LoRA+ 4. Rate, steps and resolution stay the caller's."""

    regions: int = 3
    regions_from: int = 9
    regions_span: int = 120
    warmup: int = 50
    aligned_init: int = 4
    lora_plus: float = 4.0


def sdxl_best(*, model: str, dataset: str, output: str, settings: dict | None = None, source: tuple[str, dict] | None = None,
              overrides: dict[str, dict] | None = None, **options) -> GraphDoc:
    """``sdxl_lora`` with the defaults of ``BestSoFarOptions``: the same graph, every value of the combination an option that can be changed."""
    return _SdxlLora(model, dataset, output, BestSoFarOptions(**options), source).build(settings, overrides)


@dataclass(frozen=True)
class FixedBucketOptions(SdxlLoraOptions):
    """The route verified against Kohya on the card (512px, fixed bucketing, fp32 LoRA path, uniform weighting, tags channel, samples every 250 steps)."""

    resolution: int = 512
    weighting: str = "uniform"
    lora_compute: str = "float32"
    caption_channel: str = "tags"
    samples_every: int = 250
    samples_prompts: str = "1girl, solo, portrait, looking at viewer, detailed face, detailed eyes|scenery, sky, clouds, landscape, no humans"


def sdxl_fixed(*, model: str, dataset: str, output: str, settings: dict | None = None, source: tuple[str, dict] | None = None,
               overrides: dict[str, dict] | None = None, **options) -> GraphDoc:
    """``sdxl_lora`` with the defaults of ``FixedBucketOptions``: the Kohya-verified fixed-bucketing route, every value changeable."""
    return _SdxlLora(model, dataset, output, FixedBucketOptions(**options), source).build(settings, overrides)


def anima_lora(*, model: str, dataset: str, output: str, settings: dict | None = None, source: tuple[str, dict] | None = None,
               overrides: dict[str, dict] | None = None, **options) -> GraphDoc:
    """Anima LoRA training: the SDXL starter's graph with Anima's three model files and its flow-matching noiser.

    ``model`` is the DiT file; ``options`` (``text_encoder``, ``vae`` and the rest of ``AnimaLoraOptions``) as for ``sdxl_lora``."""
    return _AnimaLora(model, dataset, output, AnimaLoraOptions(**options), source).build(settings, overrides)
