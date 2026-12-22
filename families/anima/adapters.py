"""Where adapters go in Anima's transformer."""

from __future__ import annotations

import re

from ..api.adapters import AdapterLayout, ModuleGroup

GROUPS = (
    ModuleGroup("attn_self", "Self attention", True, "self_attn q/k/v/output of every block"),
    ModuleGroup("attn_cross", "Cross attention", True, "cross_attn q/k/v/output of every block (where the text enters)"),
    ModuleGroup("mlp", "Feed-forward", True, "mlp.layer1 and layer2 of every block"),
    ModuleGroup("modulation", "Timestep modulation", False, "the AdaLN layers that turn the timestep into shifts and scales"),
    ModuleGroup("embeddings", "Patch and timestep embedding, output layer", False, "x_embedder, t_embedder and final_layer.linear"),
    ModuleGroup("llm_adapter", "Text adapter", False, "the adapter that turns Qwen3 states and T5 ids into the context; "
                                                      "its model card says to leave it untrained"),
)

_RULES = (
    (re.compile(r"blocks\.\d+\.self_attn\.(?:q|k|v|output)_proj"), "attn_self"),
    (re.compile(r"blocks\.\d+\.cross_attn\.(?:q|k|v|output)_proj"), "attn_cross"),
    (re.compile(r"blocks\.\d+\.mlp\.layer[12]"), "mlp"),
    (re.compile(r"(?:blocks\.\d+\.adaln_modulation_\w+|final_layer\.adaln_modulation)\.[12]"), "modulation"),
    (re.compile(r"x_embedder\.proj\.1|t_embedder\.1\.linear_[12]|final_layer\.linear"), "embeddings"),
    (re.compile(r"llm_adapter\.blocks\.\d+\.(?:self_attn|cross_attn)\.(?:q|k|v|o)_proj|llm_adapter\.blocks\.\d+\.mlp\.[02]|llm_adapter\.out_proj"),
     "llm_adapter"),
)

LAYOUT = AdapterLayout(GROUPS, _RULES)
