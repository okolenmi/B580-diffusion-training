"""Ready-made graphs. Each returns a ``GraphDoc`` that the editor, the headless runner and the tests all use.

One module per task: ``lora`` (training), ``image`` (generation), ``captions`` (captioning a dataset); ``builder`` is what they write a document with.
"""

from .builder import Starter
from .captions import CaptionOptions, caption_dataset
from .image import AnimaImageOptions, SdxlImageOptions, anima_image, sdxl_image
from .lora import AnimaLoraOptions, BestSoFarOptions, FixedBucketOptions, SdxlLoraOptions, Stage, anima_lora, parse_stages, sdxl_best, sdxl_fixed, sdxl_lora

__all__ = [
    "CaptionOptions", "caption_dataset", "AnimaImageOptions", "AnimaLoraOptions", "BestSoFarOptions", "FixedBucketOptions", "SdxlImageOptions", "SdxlLoraOptions", "Stage", "Starter",
    "anima_image", "anima_lora", "parse_stages", "sdxl_best", "sdxl_fixed", "sdxl_image", "sdxl_lora",
]
