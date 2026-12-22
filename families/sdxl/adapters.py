"""Where adapters go in SDXL's UNet."""

from __future__ import annotations

import re

from ..api.adapters import AdapterLayout, ModuleGroup

GROUPS = (
    ModuleGroup("attn_self", "Self attention", True, "attn1 to_q/to_k/to_v/to_out"),
    ModuleGroup("attn_cross", "Cross attention", True, "attn2 to_q/to_k/to_v/to_out (the text-conditioned half)"),
    ModuleGroup("ff", "Feed-forward", True, "ff.net.0.proj and ff.net.2 of every transformer block"),
    ModuleGroup("transformer_proj", "Transformer projections", True, "proj_in and proj_out of every spatial transformer"),
    ModuleGroup("label_emb", "Size/pooled embedding", False, "the layers that embed the y vector"),
    ModuleGroup("time_embed", "Timestep embedding", False, "the layers that embed the timestep"),
)

_RULES = (
    (re.compile(r"(?:.*\.)?attn1\.(?:to_q|to_k|to_v|to_out\.0)"), "attn_self"),
    (re.compile(r"(?:.*\.)?attn2\.(?:to_q|to_k|to_v|to_out\.0)"), "attn_cross"),
    (re.compile(r".*\.ff\.net\.(?:0\.proj|2)"), "ff"),
    (re.compile(r".*\.(?:proj_in|proj_out)"), "transformer_proj"),
    (re.compile(r"label_emb\..*"), "label_emb"),
    (re.compile(r"time_embed\..*"), "time_embed"),
)

LAYOUT = AdapterLayout(GROUPS, _RULES)
