"""Run a tagger's ONNX graph: a batch of preprocessed images in, one probability per tag out.

``TagScorer`` is onnxruntime, which in this project's environment runs on the CPU only. ``TorchTagScorer`` converts the same graph to torch modules
(``onnx2torch``) and runs it on the card, in float32, so the scores are not rounded before the thresholds. ``make_scorer`` picks between them and checks
the converted graph against onnxruntime before trusting it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

RUNTIMES = ("auto", "torch", "onnxruntime")
AGREE = 1e-2  # largest score difference between the two runtimes that still counts as the same model (an fp16 graph rounds differently on each)


class TagScorer:
    """The onnxruntime session."""

    def __init__(self, path: Path, providers: list[str] | None = None, output: int = 0):
        import onnxruntime

        self._session = onnxruntime.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        first = self._session.get_inputs()[0]
        self._input = first.name
        self._dynamic_batch = not isinstance(first.shape[0], int)
        outputs = [o.name for o in self._session.get_outputs()]
        self._index = output if output < len(outputs) else 0  # a model with fewer outputs than asked for has only the one
        self._output = "prob" if "prob" in outputs else outputs[self._index]
        self.label = "onnxruntime on the CPU"

    @property
    def tag_count(self) -> int:
        return int(self._session.get_outputs()[self._index].shape[-1])

    @property
    def fixed_batch(self) -> int | None:
        """The batch size the model was exported with, or None when any size is accepted."""
        return None if self._dynamic_batch else int(self._session.get_inputs()[0].shape[0])

    @property
    def input_shape(self) -> list:
        return list(self._session.get_inputs()[0].shape)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        step = self.fixed_batch or len(batch)
        return np.concatenate([self._session.run([self._output], {self._input: batch[i:i + step]})[0] for i in range(0, len(batch), step)])

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]


class TorchTagScorer:
    """The graph as torch modules on ``device``. A graph exported with a fixed batch is run in pieces of that size, as with onnxruntime."""

    def __init__(self, path: Path, device: str, output: int = 0):
        import onnx
        import torch
        from onnx2torch import convert

        from . import onnx_gaps

        onnx_gaps.register()
        proto = onnx.load(str(path))
        missing = onnx_gaps.unsupported(proto)
        if missing:
            raise NotImplementedError(f"onnx2torch has no converter for {', '.join(missing)}")
        first = proto.graph.input[0].type.tensor_type.shape.dim[0]
        self.fixed_batch: int | None = int(first.dim_value) if first.dim_value > 0 else None
        self._index = output if output < len(proto.graph.output) else 0
        self.tag_count = int(proto.graph.output[self._index].type.tensor_type.shape.dim[-1].dim_value)
        self.input_shape = [d.dim_value or None for d in proto.graph.input[0].type.tensor_type.shape.dim]
        self._device = torch.device(device)
        self._net = convert(proto).eval().to(self._device)  # the graph keeps its own precision: an fp16 export casts to half itself
        del proto
        self.label = f"onnx2torch on {self._device}"

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        import torch

        step = self.fixed_batch or len(batch)
        out = []
        with torch.inference_mode():
            for i in range(0, len(batch), step):
                piece = torch.from_numpy(np.ascontiguousarray(batch[i:i + step])).to(self._device)
                result = self._net(piece)
                out.append((result[self._index] if isinstance(result, (tuple, list)) else result).float().cpu().numpy())
        return np.concatenate(out)

    def close(self) -> None:
        self._net = None  # type: ignore[assignment]


def make_scorer(path: Path, device: str, runtime: str = "auto", output: int = 0) -> tuple[object, list[str]]:
    """The scorer and notes for the run's report. ``auto``: torch on a card when ``onnx2torch`` is installed and the converted graph agrees with
    onnxruntime on a probe batch, onnxruntime on the CPU otherwise (the notes say why); ``torch`` insists; ``onnxruntime`` is the CPU."""
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown tagger runtime {runtime!r}; choose {', '.join(RUNTIMES)}")
    reference = TagScorer(path, output=output)
    if runtime == "onnxruntime" or (runtime == "auto" and device.split(":")[0] == "cpu"):
        return reference, [f"tagger: {reference.label}"]
    try:
        scorer = TorchTagScorer(path, device, output)
        gap = _gap(reference, scorer)
        if gap > AGREE:
            raise RuntimeError(f"the converted graph differs from onnxruntime by {gap:.4f} on a probe batch")
    except Exception as error:  # noqa: BLE001 -- any failure of the conversion falls back, with the reason in the report
        if runtime == "torch":
            raise
        return reference, [f"tagger: {reference.label} (torch on {device} not used: {type(error).__name__}: {str(error)[:200]})"]
    reference.close()
    return scorer, [f"tagger: {scorer.label}, agrees with onnxruntime within {gap:.1e} on a probe batch"]


def _gap(reference: TagScorer, scorer: TorchTagScorer) -> float:
    shape = [d if isinstance(d, int) else 2 for d in reference.input_shape]
    probe = np.random.default_rng(0).uniform(-1, 1, shape).astype(np.float32)
    a, b = reference(probe), scorer(probe)
    if min(a.min(), b.min()) < 0.0 or max(a.max(), b.max()) > 1.0:  # logits: compared as the probabilities they become
        a, b = 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30))), 1.0 / (1.0 + np.exp(-np.clip(b, -30, 30)))
    return float(np.abs(a - b).max())
