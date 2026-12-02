"""Ready-made graphs. Each returns a ``GraphDoc`` that the editor, the headless runner and the tests all use.

One module per task: ``lora`` (training), ``image`` (generation); ``builder`` is what they write a document with.
"""

from .image import AnimaImageOptions, SdxlImageOptions, anima_image, sdxl_image
from .lora import AnimaLoraOptions, SdxlLoraOptions, Stage, anima_lora, parse_stages, sdxl_lora
from .recipes import RECIPES, Recipe, recipe_options

__all__ = [
    "AnimaImageOptions", "AnimaLoraOptions", "RECIPES", "Recipe", "SdxlImageOptions", "SdxlLoraOptions", "Stage",
    "anima_image", "anima_lora", "parse_stages", "recipe_options", "sdxl_image", "sdxl_lora",
]
