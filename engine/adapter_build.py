"""Realises an adapter plan: loads the denoiser, bakes in its merges, injects the adapter and converts the frozen weights."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .adapter_merge import apply_merges
from .adapter_plan import AdapterInit, AdapterPlan
from .devices import Accelerator
from .handles import TrainableDenoiser
from .runtime.checkpointing import ActivationCheckpointer


class AdapterBuilder:
    """``models`` gives the model-library service when a file is needed; ``task`` opens a named long step; ``say(kind, message)`` reports."""

    def __init__(self, family: Any, device: str, dtype: torch.dtype, models: Callable[[], Any], task: Callable[[str], Any],
                 say: Callable[[str, str], None], fail: Callable[[str], Exception]):
        self.family, self.device, self.dtype = family, device, dtype
        self.models, self.task, self.say, self.fail = models, task, say, fail

    def build(self, plan: AdapterPlan) -> TrainableDenoiser:
        family, device, part = self.family, self.device, plan.part
        quantized = plan.quantization.active
        # a quantized base is converted layer by layer on the card, so the dense network is never there all at once
        staged = quantized and plan.kind == "lora" and not part.merges and torch.device(device).type != "cpu"
        with self.task("Loading the denoiser"):
            denoiser = family.load_denoiser(part, device="cpu" if staged else device, dtype=self.dtype)
        apply_merges(family, denoiser, part.merges, self.models, self.task)
        compute = plan.compute if plan.kind == "lora" else "float32"
        with self.task("Injecting the adapter"):
            adapted = family.inject_denoiser(denoiser, plan.selection, rank=plan.rank, alpha=plan.alpha, kind=plan.kind, policy=plan.scaling,
                                             dropout=plan.dropout, compute=compute, **({"factor_device": device} if staged else {}))
        adapted.up_ratio = plan.up_ratio
        for warning in adapted.plan.warnings:
            self.say("warning", warning)
        loaded = self._start_from(adapted, plan.init) if plan.init else None
        if quantized:
            self._quantize(denoiser, plan, staged)
        deterministic = not any(isinstance(m, nn.Dropout) and m.p > 0 for m in denoiser.module().modules())
        checkpointer = ActivationCheckpointer(preserve_rng=not deterministic) if plan.checkpointing else None
        if checkpointer is not None:
            denoiser.set_checkpointer(checkpointer, plan.checkpoint_share)
        info = {**adapted.plan.to_json(), "base_precision": plan.quantization.precision, "stages": part.history(), **({"init_adapter": loaded} if loaded else {})}
        return TrainableDenoiser(family, part, denoiser, adapted, device, plan.rank, plan.alpha, plan.kind, plan.selection, plan.gate,
                                 info=info, checkpointer=checkpointer, checkpoint_share=plan.checkpoint_share, deterministic=deterministic)

    def _start_from(self, adapted: Any, init: AdapterInit) -> dict | None:
        """Loads what the run continues from into the fresh adapter; the layers must match exactly."""
        family = self.family
        if init.weights is not None:
            state, header, name = init.weights.state, init.weights.header, "the adapter handed in"
        else:
            path = Path(init.file) if Path(init.file).is_absolute() else self.models().resolve("loras", init.file)
            if not path.is_file():
                raise self.fail(f"the adapter to continue from does not exist: {path}")
            state, header = family.read_adapter(str(path))
            name = path.name
        named = init.format if init.format != "auto" else (header or {}).get("scheme") or "kohya"
        scheme = family.schemes.get(named)
        if scheme is None:
            raise self.fail(f"{family.id} has no {named!r} format")
        try:
            report = family.load_checked(scheme, adapted, state)
        except (RuntimeError, ValueError) as error:
            raise self.fail(f"{name} does not fit this adapter ({error}); was it trained with the same rank, targets and kind?") from error
        if report.missing:
            raise self.fail(f"{name} has no weights for {len(report.missing)} of this adapter's layers (first: {report.missing[0]}); it was trained on other targets")
        return {"file": init.file or name, "step": (header or {}).get("step"), "matched": report.matched, "unexpected": len(report.unexpected)}

    def _quantize(self, denoiser: Any, plan: AdapterPlan, staged: bool) -> None:
        """Converts the frozen weights in place; ``staged`` bases arrive on the host and move to the card as they are converted."""
        q, device, family = plan.quantization, self.device, self.family
        move_to = device if staged else None
        with self.task(f"Converting the frozen weights to {q.precision}"):
            if q.precision == "int8":
                report = family.quantize_frozen(denoiser.module(), backend=q.backend, device=device, min_params=q.min_params, grad=q.grad, move_to=move_to)
            else:
                report = family.quantize_frozen_nf4(denoiser.module(), backend=q.backend, device=device, min_params=q.min_params,
                                                    double_quant=q.double_quant, move_to=move_to)
            if staged:
                denoiser.to(device)  # what stayed unconverted (norms, convolutions, small layers)
        Accelerator(device).empty_cache()  # the dense temporaries of the conversion would otherwise stay cached between live blocks
        self.say("quantization", report.summary())
        if report.backend == "torch" and torch.device(device).type == "xpu":
            self.say("warning", f"{q.precision} runs on the plain-torch version, several times slower than the kernels (pip install -U xpu-kernels)")
