"""Inject Adapter: describes the adapter to train on a denoiser part. Nothing is loaded here; the Trainer builds its own model from the plan."""

from __future__ import annotations

import re
from typing import Any

from engine.adapter_plan import BACKENDS, BASE_PRECISIONS, SCALING, AdapterPlan, Quantization
from families.api.adapters import GateWindow, TrainableSelection
from families.api.parts import DenoiserPart
from graph import Group, Inputs, Node, Port


def parse_regions(text: str) -> dict[str, float | None]:
    """``prefix=weight`` per line or comma; ``prefix=off`` turns a region off."""
    out: dict[str, float | None] = {}
    for item in re.split(r"[\n,]", text or ""):
        if not item.strip():
            continue
        prefix, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"region {item.strip()!r} needs the form prefix=weight or prefix=off")
        out[prefix.strip()] = None if value.strip().lower() == "off" else float(value)
    return out


def parse_lr_regions(text: str) -> dict[str, float]:
    """``prefix=multiplier`` per line or comma."""
    parsed = parse_regions(text)
    if any(v is None for v in parsed.values()):
        raise ValueError("Inject Adapter: lr_regions takes multipliers; to leave a region out use regions=prefix=off")
    return parsed  # type: ignore[return-value]


def parse_list(text: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in re.split(r"[\n,]", text or "") if p.strip())


class InjectAdapterNode(Node):
    DISPLAY_NAME = "Inject Adapter"
    CATEGORY = "Model"
    GROUPS = (Group("adapter", "Adapter"), Group("targets", "Targets", collapsed=True),
              Group("gate", "Timestep gate", collapsed=True, advanced=True),
              Group("memory", "Memory", collapsed=True, advanced=True))
    MEMORY_FIELDS = ("kind", "rank", "lora_compute", "checkpointing", "attention_fraction", "base_precision")
    INPUTS = {
        "denoiser": Port("denoiser", DenoiserPart),
        "kind": Port("kind", str, required=False, default="lora", choices=("lora", "dora"), group="adapter"),
        "rank": Port("rank", int, required=False, default=16, minimum=1, group="adapter"),
        "alpha": Port("alpha", float, required=False, default=16.0, minimum=0.0, group="adapter"),
        "dropout": Port("dropout", float, required=False, default=0.0, minimum=0.0, maximum=0.9, step=0.01, group="adapter"),
        "lora_compute": Port("lora_compute", str, required=False, default="activation", choices=("float32", "activation"), group="adapter",
                             doc="activation: the low-rank path runs in the activations' dtype (bf16) with the add fused into the matmul: fewer and smaller kernels, "
                                 "the low-rank intermediate and the factors' gradient are rounded to bf16 (the factors stay float32). "
                                 "float32: it runs in float32 (a float32 copy of the input, a float32 update cast back and added, per layer). DoRA always uses float32."),
        "scaling": Port("scaling", str, required=False, default="classic", choices=SCALING, group="adapter",
                        doc="classic: alpha / rank. rank_stabilized: alpha / sqrt(rank)."),
        "groups": Port("groups", str, required=False, default="", group="targets",
                       doc="Comma-separated module groups to train; empty uses the family's defaults."),
        "regions": Port("regions", str, required=False, default="", group="targets",
                        doc="prefix=weight or prefix=off, one per line: scale or switch off parts of the network."),
        "lr_regions": Port("lr_regions", str, required=False, default="", group="targets", advanced=True,
                           doc="prefix=multiplier, one per line: the learning rate of the modules under a prefix is the run's rate times the multiplier (the longest prefix decides), "
                               "for example middle_block=0.3 or output_blocks.0=0.5. Times LoRA+ and the per-group multipliers."),
        "include": Port("include", str, required=False, default="", group="targets",
                        doc="Regular expressions (full match on the module path) for extra modules to train."),
        "exclude": Port("exclude", str, required=False, default="", group="targets",
                        doc="Regular expressions for modules to leave out; exclusion wins."),
        "gate": Port("gate", bool, required=False, default=False, group="gate",
                     doc="Fade the adapter out for timesteps outside the range below."),
        "gate_low": Port("gate_low", float, required=False, default=0.0, group="gate", visible_when=("gate", True)),
        "gate_high": Port("gate_high", float, required=False, default=999.0, group="gate", visible_when=("gate", True)),
        "gate_width": Port("gate_width", float, required=False, default=100.0, group="gate", visible_when=("gate", True)),
        "checkpointing": Port("checkpointing", bool, required=False, default=True, group="memory",
                              doc="Recompute activations in backward instead of storing them."),
        "attention_fraction": Port("attention_fraction", float, required=False, default=1.0, minimum=0.0, maximum=1.0,
                                   step=0.05, group="memory", visible_when=("checkpointing", True),
                                   doc="Share of the transformer blocks that are checkpointed (residual blocks always are)."),
        "base_precision": Port("base_precision", str, required=False, default="native", choices=BASE_PRECISIONS, group="memory",
                               doc="int8: keep the frozen weights of large linear layers in int8 (about half their memory). "
                                   "nf4: in 4-bit blocks (about a quarter): slower than int8 (the weight is rebuilt for every call), "
                                   "for when memory is what binds. The model is then the quantized network, not the file's: losses and "
                                   "samples are not comparable with a native run. DoRA layers and small or oddly shaped layers stay native."),
        "int8_backend": Port("int8_backend", str, required=False, default="auto", choices=BACKENDS, group="memory",
                             visible_when=("base_precision", "int8"),
                             doc="auto: the xpu-kernels package on an Intel GPU when it loads, otherwise a slow plain-torch version."),
        "int8_grad": Port("int8_grad", str, required=False, default="dense", choices=("dense", "int8"), group="memory",
                          visible_when=("base_precision", "int8"),
                          doc="How the input gradient passes an int8 layer. dense: rebuild that layer's bf16 weight for its backward "
                              "and drop it (exact gradient of the int8 network). int8: keep the weight int8 and quantize the gradient "
                              "instead (no dense weight, less weight traffic, a little more gradient error)."),
        "int8_min_params": Port("int8_min_params", int, required=False, default=1 << 20, minimum=0, group="memory",
                                visible_when=("base_precision", "int8"),
                                doc="Layers with fewer weights stay native: they save little and the per-call rotation costs more."),
        "nf4_backend": Port("nf4_backend", str, required=False, default="auto", choices=BACKENDS, group="memory",
                            visible_when=("base_precision", "nf4"),
                            doc="auto: the fused dequantizer of xpu-kernels on an Intel GPU when it loads, otherwise plain torch (several times slower, needs more memory per call)."),
        "nf4_double_quant": Port("nf4_double_quant", bool, required=False, default=False, group="memory",
                                 visible_when=("base_precision", "nf4"),
                                 doc="Store the per-block scales in 8 bits as well: about 100 MB less on an SDXL UNet, two more kernels per layer call."),
        "lora_plus": Port("lora_plus", float, required=False, default=1.0, minimum=1.0, group="targets", advanced=True,
                          doc="LoRA+: multiplier of the learning rate of the up-projection factor (B) over the down-projection (A); 1 = the same rate "
                              "for both. With B starting at zero it can move faster; 16 is the value usually suggested."),
        "nf4_min_params": Port("nf4_min_params", int, required=False, default=1 << 20, minimum=0, group="memory",
                               visible_when=("base_precision", "nf4"),
                               doc="Layers with fewer weights stay native: they save little."),
    }
    OUTPUTS = {"model": Port("model", AdapterPlan, doc="The denoiser with the adapter to train, as a description. Every Trainer it is wired to builds its own copy.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        selection = TrainableSelection(groups=parse_list(inp.groups) or None, lr_regions=parse_lr_regions(inp.lr_regions),
                                       regions=parse_regions(inp.regions), include=parse_list(inp.include), exclude=parse_list(inp.exclude))
        precision = inp.base_precision
        quantization = Quantization(precision) if precision == "native" else Quantization(
            precision, **({"backend": inp.int8_backend, "grad": inp.int8_grad, "min_params": inp.int8_min_params} if precision == "int8"
                          else {"backend": inp.nf4_backend, "min_params": inp.nf4_min_params, "double_quant": inp.nf4_double_quant}))
        window = GateWindow(inp.gate_low, inp.gate_high, inp.gate_width) if inp.gate else None
        return {"model": AdapterPlan(inp.denoiser, inp.kind, inp.rank, inp.alpha, inp.dropout, inp.scaling, inp.lora_compute, selection, inp.lora_plus,
                                     quantization, inp.checkpointing, inp.attention_fraction, window)}
