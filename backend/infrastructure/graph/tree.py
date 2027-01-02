"""Where the graph part of the backend takes the trainer's packages (``graph``, ``families``, ``data``, ``engine``,
``starters``) from, so the adapters beside it import this module instead of each reaching into the trainer.
"""

from __future__ import annotations

from data.channels import channel_name
from data.export import KohyaExport
from data.health import DatasetHealth
from data.images import to_rgb
from data.library import report as library_report
from data.store import DatasetStore
from families.api.adapter_keys import summarize as summarize_adapter
from families.api.detection import detect
from families.api.header import ModelFileError, read_header
from families.api.library import ModelLibrary, comfy_folders
from families.registry import list_families, matchers
from graph.catalog import build_catalog
from graph.node import Environment
from graph.registry import NodeRegistry
from graph.resolve import diagnose_node, resolve_node
from graph.runtime import GraphRunner, RunObserver
from engine.generate.artifacts import ArtifactFolder
from starters import Starter, CaptionStep, caption_graph, AnimaImageOptions, AnimaLoraOptions, BestSoFarOptions, FixedBucketOptions, SdxlImageOptions, SdxlLoraOptions, anima_image, anima_lora, sdxl_best, sdxl_fixed, sdxl_image, sdxl_lora

__all__ = ["Starter", "CaptionStep", "caption_graph", "channel_name", "AnimaImageOptions", "AnimaLoraOptions", "BestSoFarOptions", "FixedBucketOptions", "ArtifactFolder", "DatasetHealth", "DatasetStore", "Environment", "GraphRunner", "KohyaExport", "ModelFileError", "ModelLibrary", "NodeRegistry", "RunObserver", "to_rgb", "SdxlImageOptions", "SdxlLoraOptions", "anima_image", "anima_lora",
           "build_catalog", "comfy_folders", "detect", "matchers", "read_header", "summarize_adapter", "diagnose_node", "library_report", "list_families", "make_runtime", "resolve_node", "sdxl_best", "sdxl_fixed", "sdxl_image", "sdxl_lora"]


def make_runtime(context, warm=None):
    """The run-wide residency and determinism runtime. Imported on the first run: the server never loads torch.
    ``warm`` is what a process that outlives its run keeps for the next one (engine.generate.warm)."""
    from engine.runtime.factory import make_runtime as make  # noqa: PLC0415

    return make(context, warm)
