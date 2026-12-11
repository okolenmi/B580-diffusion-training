"""One node per update rule. Each gives an optimizer spec; the trainer builds the optimizer over its own model."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from engine.optim.algorithms import CAME, AdamW, Adafactor, Algorithm, Muon
from engine.optim.spec import OptimizerSpec
from engine.optim.state import STORES
from graph import Group, Inputs, Node, Port


class OptimizerNode(Node, base=True):
    CATEGORY = "Optimizer"
    GROUPS = (Group("rule", "Update rule"), Group("execution", "Execution", collapsed=True, advanced=True))
    MEMORY_FIELDS = ("fused", "group_size", "foreach", "state_precision")
    COMMON = {
        "grad_clip": Port("grad_clip", float, required=False, default=0.0, minimum=0.0, group="rule",
                          doc="Largest total gradient norm; 0 turns clipping off (not available when fused)."),
        "fused": Port("fused", bool, required=False, default=False, group="execution",
                      doc="Update each parameter as soon as its gradient is ready, so gradients never pile up."),
        "group_size": Port("group_size", int, required=False, default=0, minimum=0, group="execution",
                           doc="Parameters updated together: 0 all same-shaped ones (fastest), 1 one at a time (least memory)."),
        "foreach": Port("foreach", bool, required=False, default=True, group="execution", visible_when=("fused", False)),
        "state_precision": Port("state_precision", str, required=False, default="float32", choices=tuple(STORES), group="execution",
                                doc="int8_blockwise keeps the optimizer state at about a quarter of the memory, with a small precision loss."),
    }
    OUTPUTS = {"optimizer": Port("optimizer", OptimizerSpec)}

    @abstractmethod
    def algorithm(self, inp: Inputs) -> Algorithm: ...

    def make(self, inp: Inputs) -> dict[str, Any]:
        return {"optimizer": OptimizerSpec(self.algorithm(inp), fused=inp.fused, group_size=inp.group_size, foreach=inp.foreach,
                                           state_precision=inp.state_precision, grad_clip=inp.grad_clip)}


class AdamWNode(OptimizerNode):
    DISPLAY_NAME = "AdamW"
    INPUTS = {**OptimizerNode.COMMON,
              "beta1": Port("beta1", float, required=False, default=0.9, group="rule"),
              "beta2": Port("beta2", float, required=False, default=0.999, group="rule"),
              "eps": Port("eps", float, required=False, default=1e-8, group="rule"),
              "weight_decay": Port("weight_decay", float, required=False, default=0.01, group="rule")}

    def algorithm(self, inp):
        return AdamW((inp.beta1, inp.beta2), inp.eps, inp.weight_decay)


class AdafactorNode(OptimizerNode):
    DISPLAY_NAME = "Adafactor"
    INPUTS = {**OptimizerNode.COMMON,
              "beta1": Port("beta1", float, required=False, default=0.0, minimum=0.0, maximum=0.999, group="rule",
                            doc="First-moment decay; 0 keeps no first moment (least memory)."),
              "clip_threshold": Port("clip_threshold", float, required=False, default=1.0, group="rule"),
              "scale_parameter": Port("scale_parameter", bool, required=False, default=False, group="rule",
                                      doc="Scale each step by the parameter's own size."),
              "weight_decay": Port("weight_decay", float, required=False, default=0.0, group="rule")}

    def algorithm(self, inp):
        return Adafactor(beta1=inp.beta1 or None, clip_threshold=inp.clip_threshold, scale_parameter=inp.scale_parameter, weight_decay=inp.weight_decay)


class CAMENode(OptimizerNode):
    DISPLAY_NAME = "CAME"
    INPUTS = {**OptimizerNode.COMMON,
              "beta1": Port("beta1", float, required=False, default=0.9, group="rule"),
              "beta2": Port("beta2", float, required=False, default=0.999, group="rule"),
              "beta3": Port("beta3", float, required=False, default=0.9999, group="rule"),
              "clip_threshold": Port("clip_threshold", float, required=False, default=1.0, group="rule"),
              "weight_decay": Port("weight_decay", float, required=False, default=0.0, group="rule")}

    def algorithm(self, inp):
        return CAME(clip_threshold=inp.clip_threshold, betas=(inp.beta1, inp.beta2, inp.beta3), weight_decay=inp.weight_decay)


class MuonNode(OptimizerNode):
    DISPLAY_NAME = "Muon"
    INPUTS = {**OptimizerNode.COMMON,
              "momentum": Port("momentum", float, required=False, default=0.95, minimum=0.0, maximum=0.999, group="rule"),
              "nesterov": Port("nesterov", bool, required=False, default=True, group="rule"),
              "ns_steps": Port("ns_steps", int, required=False, default=5, minimum=1, maximum=10, group="rule",
                               doc="Newton-Schulz iterations that make each matrix update orthogonal; more is slower and barely changes the result."),
              "lr_scale": Port("lr_scale", str, required=False, default="match_adamw", choices=Muon.SCALES, group="rule",
                               doc="match_adamw sizes the step like AdamW's, so an AdamW learning rate and weight decay carry over; "
                                   "spectral is the original recipe (learning rate near 0.02); none leaves unit singular values."),
              "weight_decay": Port("weight_decay", float, required=False, default=0.01, group="rule"),
              "beta1": Port("beta1", float, required=False, default=0.9, group="rule", doc="AdamW's moments, for parameters that are not matrices."),
              "beta2": Port("beta2", float, required=False, default=0.999, group="rule"),
              "eps": Port("eps", float, required=False, default=1e-8, group="rule"),
              "ns_dtype": Port("ns_dtype", str, required=False, default="float32", choices=("float32", "bfloat16"), group="execution",
                               doc="Precision of the orthogonalisation; bfloat16 is the original recipe, float32 costs little for adapter-sized matrices.")}

    def algorithm(self, inp):
        return Muon(inp.momentum, inp.nesterov, inp.ns_steps, inp.weight_decay, inp.lr_scale, inp.ns_dtype, (inp.beta1, inp.beta2), inp.eps)
