"""Vision-language captioning with a tiny random LLaVA (real transformers classes, made-up weights): the 6-bit conversion of the language layers keeps the
model's answers close to the dense one, batched left-padded generation gives what single generation gives, and the prompt styles resolve. The real
JoyCaption weights, the real processor and the speed on the card are not tested here (``TESTING.md``)."""

from __future__ import annotations

import torch
from PIL import Image

from data.joycaption_prompts import LENGTHS, MODES, build_prompt
from data.vlm import VlmCaptioner, LlavaLoader
from families.general.quantize.weight import FrozenLinear
from .support import check, raises, run

IMAGE_TOKEN, PAD, BOS, EOS, VOCAB, PATCHES = 5, 0, 1, 2, 64, 4


def tiny_model(seed: int = 0):
    from transformers import LlamaConfig, LlavaConfig, LlavaForConditionalGeneration, SiglipVisionConfig

    torch.manual_seed(seed)
    vision = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14)
    text = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=VOCAB,
                       max_position_embeddings=256, pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS)
    config = LlavaConfig(vision_config=vision, text_config=text, image_token_index=IMAGE_TOKEN, image_seq_length=PATCHES,
                         vision_feature_layer=-1, vision_feature_select_strategy="full")
    return LlavaForConditionalGeneration(config).float().eval()


class FakeTokenizer:
    pad_token_id, eos_token_id, padding_side = PAD, EOS, "left"

    def batch_decode(self, rows, **_):
        return [" " + " ".join(str(int(t)) for t in row if int(t) not in (PAD, EOS)) + " " for row in rows]


class FakeProcessor:
    """Builds what the real processor builds: a prompt that starts with the image tokens, left-padded to the longest in the batch."""

    tokenizer = FakeTokenizer()

    def apply_chat_template(self, conversation, tokenize, add_generation_prompt):
        return "|".join(turn["content"] for turn in conversation)

    def __call__(self, text, images, return_tensors, padding):
        rows = []
        for template, image in zip(text, images, strict=True):
            tail = [10 + (hash(word) % 40) for word in template.split()][: 3 + image.size[0] % 3]  # prompts of different lengths
            rows.append([BOS] + [IMAGE_TOKEN] * PATCHES + tail)
        width = max(map(len, rows))
        ids = torch.tensor([[PAD] * (width - len(r)) + r for r in rows])
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])
        pixels = torch.stack([torch.from_numpy(_pixels(image)) for image in images])
        return _Batch(input_ids=ids, attention_mask=mask, pixel_values=pixels)


def _pixels(image):
    import numpy as np

    return (np.asarray(image.resize((28, 28)), dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0)


class _Batch(dict):
    def to(self, device):
        return _Batch({k: v.to(device) for k, v in self.items()})


def converted_model_stays_close():
    """6-bit language layers change the logits little, the vision tower stays as it was, the head is converted only when asked."""
    dense, sixbit = tiny_model(), tiny_model()
    LlavaLoader("cpu", "6bit", 32, False, torch.float32, min_params=0).place(sixbit)
    layers = [m for m in sixbit.model.language_model.modules() if isinstance(m, FrozenLinear)]
    check(len(layers) == 2 * 7, f"every attention and MLP linear of both layers is 6-bit ({len(layers)})")
    check(not any(isinstance(m, FrozenLinear) for m in sixbit.model.vision_tower.modules()) and not isinstance(sixbit.lm_head, FrozenLinear),
          "the vision tower and the head stay dense by default")
    ids = torch.tensor([[BOS, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 11, 12, 13]])
    pixels = torch.randn(1, 3, 28, 28)
    with torch.no_grad():
        a, b = dense(input_ids=ids, pixel_values=pixels).logits, sixbit(input_ids=ids, pixel_values=pixels).logits
    error = ((a - b).norm() / a.norm()).item()
    check(error < 0.1, f"logits of the 6-bit model are close to the dense model's ({error:.4f})")
    both = tiny_model()
    LlavaLoader("cpu", "6bit", 32, True, torch.float32, min_params=0).place(both)
    check(isinstance(both.lm_head, FrozenLinear), "the output head is converted on request")
    plain = tiny_model()
    LlavaLoader("cpu", "none", 32, False, torch.float32).place(plain)
    check(not any(isinstance(m, FrozenLinear) for m in plain.modules()), "'none' leaves the model dense")
    raises(ValueError, lambda: LlavaLoader("cpu", "int4"), "an unknown storage is refused", "int4")


def batches_match_single_runs():
    """Greedy generation of a batch with padding gives, per image, what that image alone gives; a batch returns one text per image."""
    model = tiny_model(1)
    LlavaLoader("cpu", "6bit", 32, False, torch.float32, min_params=0).place(model)
    captioner = VlmCaptioner(model, FakeProcessor(), "describe it", max_new_tokens=6, temperature=0.0, batch_size=3, dtype=torch.float32)
    images = [Image.new("RGB", (30 + i, 20), (40 * i, 10, 200 - 30 * i)) for i in range(3)]
    together = captioner.caption_batch(images)
    alone = [captioner.caption(image) for image in images]
    check(len(together) == 3 and all(text.strip() for text in together), f"one non-empty text per image ({together})")
    check(together == alone, f"left-padded batch generation equals one-by-one generation ({together} vs {alone})")
    check(not any(text != text.strip() for text in together), "texts are stripped")
    sampled = VlmCaptioner(model, FakeProcessor(), "describe it", max_new_tokens=4, temperature=0.8, dtype=torch.float32)
    check(len(sampled.caption_batch(images[:2])) == 2, "sampling runs too")
    captioner.close()
    check(captioner.model is None, "close releases the model")


def failure_carries_its_trace():
    """A failure while loading is raised with the steps before it and what the device held at each, so an out-of-memory says where."""
    def refuse(layers):
        raise MemoryError("out of memory")

    loader = LlavaLoader("cpu", min_params=0, release=refuse, probe=lambda: "held 123 MB")
    try:
        loader.place(tiny_model())
    except RuntimeError as error:
        text = str(error)
        check("MemoryError: out of memory" in text, "the original error is named")
        check("loaded on the host: held 123 MB" in text and "language layers: 8 converted: held 123 MB" in text, "and the steps before it, each with the probe's line")
    else:
        check(False, "a failing load raises")


def tokenizer_gets_a_pad_token():
    """Llama 3 checkpoints have no pad token and a padded batch fails without one: it is given the reserved pad id, or the end token when the vocabulary has none."""
    from data.vlm import PAD_TOKEN, prepare_tokenizer

    class Bare:
        pad_token, eos_token, padding_side = None, "<|eot_id|>", "right"

        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

    reserved, plain = Bare({PAD_TOKEN: 5, "<|eot_id|>": 6}), Bare({"<|eot_id|>": 6})
    for tokenizer in (reserved, plain):
        prepare_tokenizer(tokenizer)
    check(reserved.pad_token == PAD_TOKEN and plain.pad_token == "<|eot_id|>" and reserved.padding_side == "left", "a tokenizer without a pad token is given one, and pads on the left")
    kept = Bare({})
    kept.pad_token = "<pad>"
    prepare_tokenizer(kept)
    check(kept.pad_token == "<pad>", "a pad token the checkpoint has is kept")


def prompts():
    """A mode, a length and the extras make JoyCaption's question; 'custom' needs text and is asked as written."""
    check(build_prompt() == "Write a long detailed description for this image.", "the default is a long formal description")
    check(build_prompt("booru-like tags", "any") == "Write a list of Booru-like tags for this image.", "no length asks for none")
    asked = build_prompt("descriptive casual", "60 words", ["no_text", "lighting"], "Mia")
    check(asked == "Write a descriptive caption for this image in a casual tone within 60 words. If there is a person/character in the image you "
          "must refer to them as Mia. Include information about lighting. Do NOT mention any text that is in the image.",
          f"a word count, a name and the extras follow the question, in the list's order ({asked!r})")
    check(all(build_prompt(mode, length) and "{" not in build_prompt(mode, length) for mode in MODES for length in LENGTHS), "every mode has every length")
    check(build_prompt("custom", extras=["lighting"], custom="  Say it in French.  ") == "Say it in French.", "a custom prompt is used as written, trimmed")
    raises(ValueError, lambda: build_prompt("custom", custom=" "), "an empty custom prompt is refused", "custom")
    raises(ValueError, lambda: build_prompt("loud"), "an unknown mode lists the choices", "descriptive")
    raises(ValueError, lambda: build_prompt(extras=["sing"]), "an unknown extra is refused", "sing")


if __name__ == "__main__":
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("  skip: transformers is not installed (it is an optional package)")
        raise SystemExit(0)
    run(converted_model_stays_close, batches_match_single_runs, failure_carries_its_trace, tokenizer_gets_a_pad_token, prompts)
