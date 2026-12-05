"""What an adapter to train is, as a value: the part it sits on and every choice that shapes it. Nothing here is loaded or allocated."""

from __future__ import annotations

from dataclasses import dataclass, field

from families.api.adapters import GateWindow, TrainableSelection
from families.api.parts import AdapterWeights, DenoiserPart

SCALING = ("classic", "rank_stabilized")
BASE_PRECISIONS = ("native", "int8", "nf4")
BACKENDS = ("auto", "xpu_kernels", "torch")


@dataclass(frozen=True)
class Quantization:
    """How the frozen weights are kept: ``native`` leaves them as the file has them."""

    precision: str = "native"
    backend: str = "auto"
    grad: str = "dense"  # int8 only: how the input gradient passes a layer
    min_params: int = 1 << 20
    double_quant: bool = False  # nf4 only

    @property
    def active(self) -> bool:
        return self.precision != "native"


@dataclass(frozen=True)
class AdapterInit:
    """Where a training starts from instead of a fresh adapter: a file (a name under the loras folder or an absolute path) or weights in hand."""

    file: str = ""
    weights: AdapterWeights | None = None
    format: str = "auto"  # the key naming of the file; auto reads it from the file's metadata


@dataclass(frozen=True, eq=False)
class AdapterPlan:
    """A denoiser part and the adapter to be trained on it. A plan is a stage like any other: the same plan may feed several trainers,
    each builds its own model from it."""

    part: DenoiserPart
    kind: str = "lora"
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    scaling: str = "classic"
    compute: str = "activation"
    selection: TrainableSelection = field(default_factory=TrainableSelection)
    up_ratio: float = 1.0  # LoRA+: learning-rate multiplier of the up-projection factor
    quantization: Quantization = field(default_factory=Quantization)
    checkpointing: bool = True
    checkpoint_share: float = 1.0
    gate: GateWindow | None = None
    init: AdapterInit | None = None

    @property
    def family_id(self) -> str:
        return self.part.family_id
