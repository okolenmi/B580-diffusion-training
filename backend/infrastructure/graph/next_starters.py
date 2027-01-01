"""NextStarters -- the GraphStarters port over ``starters``.

The form of a starter is the few choices a person makes before the graph exists (what to train on, how long,
how fast); every other option stays a parameter of a node, edited on the canvas where it has its own help.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...application.errors import InvalidQueryError, StarterNotFoundError
from ...application.ports.graph_starters import GraphStarters
from . import tree

_COMMON = (
    # name, label, type, picker/choices, doc
    ("dataset", "Dataset", "string", {"picker": "dataset"}, "The dataset folder (images with captions)."),
    ("output", "Output folder", "string", {}, "Where adapters, samples and states are written."),
    ("name", "Adapter name", "string", {}, "File name stem of the saved adapters."),
    ("resolution", "Resolution", "int", {}, "Longest training side in pixels."),
    ("batch_size", "Batch size", "int", {}, "Images per step."),
    ("steps", "Steps", "int", {}, "Optimizer steps."),
    ("lr", "Learning rate", "float", {}, "Peak learning rate."),
    ("rank", "Rank", "int", {}, "LoRA rank."),
    ("schedule", "Schedule", "string", {"choices": ["constant", "cosine"]}, "Learning-rate schedule."),
    ("save_every", "Save every", "int", {}, "A checkpoint every N steps."),
    ("range_soft", "Noise ranges: soft edge", "float", {}, "Empty: the noise ranges set on images are ignored. A number (0 for hard edges) makes every image train only inside its range; "
                                                         "the number widens each window by that share of the noise scale, the loss fading out across it."),
    ("samples_every", "Draw samples every", "int", {}, "Pictures of the sample prompts after every N steps, side by side on the Training Samples node and in the monitor. 0 is off."),
    ("samples_prompts", "Sample prompts", "string", {"ui": {"widget": "textarea", "rows": 3}}, "What to draw, separated by |. Each is drawn with every seed, at the training resolution."),
    ("samples_seeds", "Seeds per prompt", "int", {}, "Pictures of each sample prompt."),
)


@dataclass(frozen=True)
class _Starter:
    name: str
    label: str
    doc: str
    fields: tuple
    required: tuple[str, ...]
    build: tree.Starter


_SDXL_FIELDS = (
    ("model", "Checkpoint", "string", {"picker": "model_file", "scope": "checkpoints"}, "The SDXL checkpoint to train on."), *_COMMON,
    ("caption_channel", "Caption channel", "string", {"picker": "channel"},
     "Captions the training prompts are read from; images without a caption in this channel are skipped. (default): the text channel, none skipped."),
    ("clip_g_channel", "CLIP-G caption channel", "string", {"picker": "channel"},
     "SDXL has two text encoders. Give CLIP-G captions of its own, say desc while CLIP-L reads tags; (default): both read the caption channel. "
     "Set, only images captioned in both channels train."))

_SDXL = _Starter(
    "sdxl-lora", "SDXL LoRA training",
    "Dataset, latent cache, prompts, buckets, conditioner, adapter, optimizer, trainer and saver, ready to run.",
    _SDXL_FIELDS, ("model", "dataset", "output"), tree.sdxl_lora)

_SDXL_BEST = _Starter(
    "sdxl-lora-best", "SDXL LoRA training: best so far",
    "The same graph with the combination that looked best by eye (docs/experiment-results.md, items 49 to 60) already in the form: every value of it can be changed here or on the canvas.",
    (*_SDXL_FIELDS,
     ("regions", "Timesteps per image", "int", {}, "Every image is trained at this many timesteps spread over the range, each region's gradient scaled to one length. 1 is the plain step."),
     ("regions_from", "Timesteps at the start", "int", {}, "A ladder: this many at the first batch, falling to the count above. 0 is no ladder."),
     ("regions_span", "Ladder length", "int", {}, "Batches the ladder takes to fall."),
     ("extra_one_in", "Extra passes: one image in", "int", {}, "One image (batch) in this many, at random, is trained at 3 timesteps far apart instead of one, each an update "
                                                               "of its own. 0 is none."),
     ("warmup", "Warmup steps", "int", {}, "Learning rate rising from zero over this many steps. 0 is none."),
     ("aligned_init", "Aligned start batches", "int", {}, "Before the first step the A factors are set to the main directions of the loss gradient of this many batches. 0 is a plain start."),
     ("lora_plus", "LoRA+ ratio", "float", {}, "How many times faster the up-projection matrices learn. 1 is the plain rate.")),
    ("model", "dataset", "output"), tree.sdxl_best)

_SDXL_FIXED = _Starter(
    "sdxl-lora-fixed", "SDXL LoRA training: fixed bucketing",
    "The fixed-bucketing route verified against Kohya on the card: 512px, 64px-grid buckets with no shape merging or packing, fp32 LoRA path, uniform loss weighting, tags caption channel (only images captioned there train), and sample pictures every 250 steps. Every value can be changed here or on the canvas.",
    (*_SDXL_FIELDS,
     ("lora_compute", "LoRA precision", "string", {"choices": ["float32", "activation"]}, "float32 keeps the adapter math in full precision; activation runs the low-rank path in bf16 (faster)."),
     ("weighting", "Loss weighting", "string", {"choices": ["uniform", "min_snr", "p2"]}, "How each sample counts by its noise level.")),
    ("model", "dataset", "output"), tree.sdxl_fixed)

_ANIMA = _Starter(
    "anima-lora", "Anima LoRA training",
    "The same graph for Anima: its DiT, Qwen3 text encoder and VAE as three Load Model nodes, flow-matching noiser, 16 px latent grid.",
    (("model", "DiT", "string", {"picker": "model_file", "scope": "diffusion_models"}, "The Anima transformer file (it holds the text adapter)."),
     ("text_encoder", "Text encoder", "string", {"picker": "model_file", "scope": "text_encoders"}, "The Qwen3-0.6B file."),
     ("vae", "VAE", "string", {"picker": "model_file", "scope": "vae"}, "The Wan 2.1 / Qwen-Image VAE file."),
     *_COMMON,
     ("sampler", "Timestep sampler", "string", {"choices": ["sigmoid", "logit_normal", "uniform", "cosmap"]}, "How training timesteps are drawn."),
     ("shift", "Shift", "float", {}, "Pushes timesteps toward noise; empty is the family's 3.0.")),
    ("model", "text_encoder", "vae", "dataset", "output"), tree.anima_lora)


_IMAGE = _Starter(
    "sdxl-image", "SDXL image generation",
    "Model, adapter stack, prompt, sampler, VAE decode and saved PNGs, ready to run. Make an app from it to use it without the graph.",
    (("model", "Checkpoint", "string", {"picker": "model_file", "scope": "checkpoints"}, "The SDXL checkpoint to generate with."),
     ("output", "Output folder", "string", {}, "Where the PNGs are written."),
     ("prompt", "Prompt", "string", {}, "What to draw."),
     ("negative", "Negative prompt", "string", {}, "What to move away from."),
     ("adapters", "Adapters", "list", {"picker": "model_file", "scope": "loras", "ui": {"widget": "adapter_list", "picker_scope": "loras"}},
      "LoRA files from the loras folder, each with a strength."),
     ("seed", "Seed", "int", {}, "The first image's seed."),
     ("steps", "Steps", "int", {}, "Denoising steps."),
     ("cfg", "Guidance", "float", {}, "How hard the image follows the prompt."),
     ("width", "Width", "int", {}, "Pixels, a multiple of 8 (16 for Anima)."),
     ("height", "Height", "int", {}, "Pixels, a multiple of 8 (16 for Anima)."),
     ("batch", "Images", "int", {}, "How many images, seeds counting up from the first.")),
    ("model", "output"), tree.sdxl_image)


_ANIMA_IMAGE = _Starter(
    "anima-image", "Anima image generation",
    "The same graph for Anima: its DiT, Qwen3 text encoder and VAE as three Load Model nodes, Euler on the shifted flow line, sizes in multiples of 16.",
    (("model", "DiT", "string", {"picker": "model_file", "scope": "diffusion_models"}, "The Anima transformer file (it holds the text adapter)."),
     ("text_encoder", "Text encoder", "string", {"picker": "model_file", "scope": "text_encoders"}, "The Qwen3-0.6B file."),
     ("vae", "VAE", "string", {"picker": "model_file", "scope": "vae"}, "The Wan 2.1 / Qwen-Image VAE file."),
     *_IMAGE.fields[1:]),
    ("model", "text_encoder", "vae", "output"), tree.anima_image)


_CAPTIONS = _Starter(
    "caption-dataset", "Caption a dataset",
    "Tags (Kagami-24k or a WD tagger) and descriptions (JoyCaption) written into caption channels of the dataset; only images without that caption are captioned, so a rerun resumes.",
    (("dataset", "Dataset", "string", {"picker": "dataset"}, "The dataset whose images are captioned."),
     ("set", "Set", "string", {}, "Only the images of this set; 'all' is every image."),
     ("only", "Only these images", "string", {}, "Image ids separated by spaces; empty is every image of the set. The Datasets page fills it in for a selection."),
     ("tags_folder", "Tagger folder", "string", {}, "The folder with model_prob.onnx and selected_tags.csv. Empty: no tags."),
     ("describe_folder", "Describer folder", "string", {}, "The folder of a downloaded JoyCaption. Empty: no descriptions."),
     ("tags_channel", "Tag channel", "string", {"picker": "new_channel"}, "The caption channel the tags are written into."),
     ("describe_channel", "Description channel", "string", {"picker": "new_channel"}, "The caption channel the descriptions are written into."),
     ("limit", "Limit", "int", {}, "Caption at most this many images per step; 0 is all. A cheap trial before the full pass."),
     ("overwrite", "Replace captions", "bool", {}, "Off: only empty captions are written. On: every caption of the channel is replaced."),
     ("threshold", "Tag threshold", "float", {}, "A tag is written above this score."),
     ("strict", "Stricter tags", "string", {}, "Tags that need a higher score, as 'tag=score, tag=score'."),
     ("exclude", "Tags never written", "string", {}, "Separated by commas."),
     ("tag_batch", "Tagging batch", "int", {}, "Images scored together."),
     ("style", "Description style", "string", {"choices": ["descriptive", "casual", "sd_prompt", "booru_tags"]}, "What the describer is asked."),
     ("describe_batch", "Describing batch", "int", {}, "Images described together; each takes about 0.16 GB of card memory."),
     ("max_new_tokens", "Longest description", "int", {}, "In tokens."),
     ("quantize_head", "Output layer in 6 bit", "bool", {}, "About 0.6 GB less card memory, with a small risk to the words chosen.")),
    ("dataset",), tree.caption_dataset)


class NextStarters(GraphStarters):
    def __init__(self) -> None:
        self._starters = {starter.name: starter for starter in (_SDXL, _SDXL_BEST, _SDXL_FIXED, _ANIMA, _IMAGE, _ANIMA_IMAGE, _CAPTIONS)}

    def starters(self) -> list[dict]:
        listed = []
        for starter in self._starters.values():
            defaults = starter.build.options()
            options = []
            for name, label, kind, extra, doc in starter.fields:
                entry = {"name": name, "label": label, "type": kind, "doc": doc, "required": name in starter.required, "advanced": False, **extra}
                if getattr(defaults, name, None) is not None:
                    entry["default"] = getattr(defaults, name)
                options.append(entry)
            listed.append({"name": starter.name, "label": starter.label, "doc": starter.doc, "options": options})
        return listed

    def build(self, name: str, values: dict) -> dict:
        starter = self._starters.get(name)
        if starter is None:
            raise StarterNotFoundError(f"no starter named {name!r}")
        known = {field[0] for field in starter.fields}
        stray = sorted(set(values) - known)
        if stray:
            raise InvalidQueryError(f"unknown options: {', '.join(stray)}")
        kept = {key: value for key, value in values.items() if value not in ("", None) or key in starter.required}
        missing = [field for field in starter.required if not str(kept.get(field, "")).strip()]
        if missing:
            raise InvalidQueryError(f"the starter needs: {', '.join(missing)}")
        try:
            return starter.build(**kept).as_dict()
        except (TypeError, ValueError) as err:
            raise InvalidQueryError(f"the starter refused these values: {err}") from err
