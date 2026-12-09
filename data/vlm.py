"""Captions from a LLaVA-style vision-language model (JoyCaption) run locally, its language layers stored as 6-bit weights.

``PromptStyles`` says what the model is asked, ``LlavaLoader`` builds the model on the device (converting the language layers while they move there,
so the card never holds the dense model), and ``VlmCaptioner`` runs images through it in left-padded batches and returns the text it wrote.
transformers is imported only when a model is loaded.
"""

from __future__ import annotations

from pathlib import Path

import torch

from families.registry import sixbit_quantizer

from .captioning import Captioner, register_captioner

SYSTEM = "You are a helpful image captioner."  # the system message JoyCaption was trained with


class PromptStyles:
    """The questions JoyCaption answers. Longer variants (the Danbooru and e621 tag lists, the length and extra options) are in its README;
    paste one into ``custom``."""

    STYLES = {
        "descriptive": "Write a long descriptive caption for this image in a formal tone.",
        "casual": "Write a descriptive caption for this image in a casual tone.",
        "sd_prompt": "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.",
        "booru_tags": "Write a list of Booru-like tags for this image.",
    }

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return (*cls.STYLES, "custom")

    @classmethod
    def resolve(cls, style: str, custom: str = "") -> str:
        if style == "custom":
            if not custom.strip():
                raise ValueError("the prompt style is 'custom' but the custom prompt is empty")
            return custom.strip()
        if style not in cls.STYLES:
            raise ValueError(f"unknown prompt style {style!r}; choose from {', '.join(cls.names())}")
        return cls.STYLES[style]


PAD_TOKEN = "<|finetune_right_pad_id|>"  # Llama 3 reserves it for this; the model never writes it


def prepare_tokenizer(tokenizer) -> None:
    """Batches need padding, and generation continues from the last token, so the padding goes in front. Llama 3 checkpoints ship without a pad token."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = PAD_TOKEN if PAD_TOKEN in tokenizer.get_vocab() else tokenizer.eos_token


class LlavaLoader:
    """Loads a LLaVA checkpoint folder and puts it on a device with its language layers in 6-bit storage."""

    def __init__(self, device: str, quantize: str = "sixbit", group: int = 32, quantize_head: bool = False, dtype: torch.dtype = torch.bfloat16,
                 min_params: int = 1 << 20, release=None, probe=None):
        if quantize not in ("sixbit", "none"):
            raise ValueError(f"quantize must be 'sixbit' or 'none', not {quantize!r}")
        self.device, self.quantize, self.group, self.quantize_head, self.dtype = device, quantize, group, quantize_head, dtype
        self.min_params, self.release = min_params, release
        self.notes: list[str] = []  # what the conversion did, for the run's report
        self.probe = probe  # () -> text on what the device holds; recorded in the trace with each step
        self.trace: list[str] = []  # where the load was, with that text: what a failure is reported with

    def load(self, folder: Path):
        try:
            from transformers import AutoProcessor, LlavaForConditionalGeneration
        except ImportError as error:
            raise RuntimeError(f"this captioner needs the transformers package (pip install transformers): {error}") from error
        processor = AutoProcessor.from_pretrained(folder)
        model = LlavaForConditionalGeneration.from_pretrained(folder, dtype=self.dtype)
        prepare_tokenizer(processor.tokenizer)
        return self.place(model), processor

    def place(self, model):
        """Move ``model`` to the device; the language layers (and optionally the output head) are converted on their way.
        A failure is raised again with the trace of the steps before it, because an out-of-memory message alone does not say where."""
        try:
            return self._place(model)
        except Exception as error:  # noqa: BLE001 -- anything is re-raised, with the trace added
            raise RuntimeError(f"{type(error).__name__}: {error}\nload trace:\n  " + "\n  ".join(self.trace)) from error

    def _place(self, model):
        self._mark("loaded on the host")
        if self.quantize == "sixbit":
            quantize_frozen = sixbit_quantizer()

            def convert(part, what):
                report = quantize_frozen(part, backend="auto", device=self.device, group=self.group, min_params=self.min_params, move_to=self.device,
                                         release=lambda layers: self._between(what, layers))
                self.notes.append(report.summary())

            convert(model.model.language_model, "language layers")
            if self.quantize_head:
                head = _Parent(model.lm_head)  # the quantizer replaces children, and the head has no parent that holds only it
                convert(head, "head")
                model.lm_head = head.child
        self._mark("moving the rest to the device")
        model = model.to(self.device).eval()
        if self.release is not None:
            self.release(0)
        self._mark("on the device")
        return model

    def _between(self, what: str, layers: int) -> None:
        self._mark(f"{what}: {layers} converted")  # before the release: what piled up is what the line is for
        if self.release is not None:
            self.release(layers)

    def _mark(self, step: str) -> None:
        self.trace.append(f"{step}: {self.probe()}" if self.probe is not None else step)


class _Parent(torch.nn.Module):
    def __init__(self, child: torch.nn.Module):
        super().__init__()
        self.child = child


class VlmCaptioner(Captioner):
    """Runs images and a prompt through the model; sampling is on (JoyCaption's own settings) unless ``temperature`` is 0."""

    def __init__(self, model, processor, prompt: str, *, max_new_tokens: int = 384, temperature: float = 0.6, top_p: float = 0.9,
                 batch_size: int = 4, dtype: torch.dtype = torch.bfloat16):
        self.model, self.processor, self.prompt = model, processor, prompt
        self.max_new_tokens, self.temperature, self.top_p, self.dtype = int(max_new_tokens), float(temperature), float(top_p), dtype
        self.batch_size = max(1, int(batch_size))
        self.notes: list[str] = []
        self._conversation = processor.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)

    def caption(self, image) -> str:
        return self.caption_batch([image])[0]

    def caption_batch(self, images: list) -> list[str]:
        device = next(self.model.parameters()).device
        inputs = self.processor(text=[self._conversation] * len(images), images=images, return_tensors="pt", padding=True)
        inputs = inputs.to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        tokenizer = self.processor.tokenizer
        eos = tokenizer.eos_token_id
        sampling = {"do_sample": True, "temperature": self.temperature, "top_p": self.top_p} if self.temperature > 0 else {"do_sample": False}
        with torch.inference_mode():
            produced = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, use_cache=True,
                                           pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos[0] if isinstance(eos, list) else eos),
                                           **sampling)
        new = produced[:, inputs["input_ids"].shape[1]:]
        return [text.strip() for text in tokenizer.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)]

    def close(self) -> None:
        self.model = self.processor = None


def make_joycaption(folder: str = "", device: str = "cpu", max_new_tokens: int = 384, style: str = "descriptive", custom_prompt: str = "",
                    quantize: str = "sixbit", group: int = 32, quantize_head: bool = False, batch_size: int = 4, temperature: float = 0.6,
                    top_p: float = 0.9, release=None, probe=None, **_ignored) -> VlmCaptioner:
    folder = Path(folder).expanduser()
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"{folder} has no config.json; folder must be the folder of the downloaded model")
    placed = LlavaLoader(device, quantize, group, quantize_head, release=release, probe=probe)
    model, processor = placed.load(folder)
    captioner = VlmCaptioner(model, processor, PromptStyles.resolve(style, custom_prompt), max_new_tokens=max_new_tokens, temperature=temperature,
                             top_p=top_p, batch_size=batch_size, dtype=placed.dtype)
    captioner.notes = placed.notes
    return captioner


register_captioner("joycaption", make_joycaption)
