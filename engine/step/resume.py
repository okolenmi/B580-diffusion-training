"""Training state that survives a power cut: what a run needs, written so that a cut at any moment leaves a usable file.

``ResumeStore`` owns the files. A state is two files, ``resume_<step>.safetensors`` (the tensors) and ``resume_<step>.json`` (the
step, the size and the SHA-256 of the tensor file, and what the run was); the json is written last, so a state without one never
finished. The newest ``KEEP`` complete states stay, the older ones go only after a newer state is complete. Loading checks the size
and the hash and falls back to the previous state when the newest is damaged.

``ResumeCheckpoint`` knows what goes into a state (the adapter, the optimizer's moments, the weight average) and puts it back."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from torch import Tensor

from storage.atomic import AtomicFile, unfinished
from storage.digest import Digest
from storage.tensors import TensorFile


@dataclass(frozen=True)
class ResumeState:
    step: int
    position: int  # batches the data stream had handed out
    identity: str
    tensors: dict[str, Tensor]
    meta: dict


class ResumeStore:
    KEEP = 2

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def _names(self, step: int) -> tuple[Path, Path]:
        stem = self.directory / f"resume_{step:08d}"
        return stem.with_suffix(".safetensors"), stem.with_suffix(".json")

    def save(self, step: int, position: int, identity: str, tensors: dict[str, Tensor], meta: dict) -> Path:
        data, record = self._names(step)
        written = TensorFile.write(data, tensors, durable=True, digest=True)
        body = {"step": step, "position": position, "identity": identity, "bytes": written.size, "sha256": written.sha256, "meta": meta}
        AtomicFile(record, durable=True).write_json(body)  # the state exists from here on
        self._prune()
        return data

    def latest(self, say: Callable[[str], None] = lambda message: None) -> ResumeState | None:
        """The newest state that is complete and whole; a damaged one is reported and skipped."""
        for record in sorted(self.directory.glob("resume_*.json"), reverse=True) if self.directory.exists() else []:
            try:
                body = json.loads(record.read_text(encoding="utf8"))
                data = record.with_suffix(".safetensors")
                if data.stat().st_size != body["bytes"] or Digest().add_file(data).hex() != body["sha256"]:
                    raise ValueError("size or hash differs from what was written")
                return ResumeState(int(body["step"]), int(body["position"]), body["identity"], TensorFile.read(data), body["meta"])
            except Exception as error:  # noqa: BLE001 -- any damage means: try the one before
                say(f"resume state {record.name} is not usable ({type(error).__name__}: {error}); trying the one before it")
        return None

    def clear(self) -> None:
        for path in self.directory.glob("resume_*") if self.directory.exists() else []:
            path.unlink(missing_ok=True)

    def _prune(self) -> None:
        complete = sorted(p.stem for p in self.directory.glob("resume_*.json"))
        keep = set(complete[-self.KEEP:])
        half_written = set(unfinished(self.directory))  # a save is over when this runs, so any temporary is a killed one's
        for path in self.directory.glob("resume_*"):
            if path.name.split(".")[0] not in keep or path in half_written:
                path.unlink(missing_ok=True)


class ResumeCheckpoint:
    """What a state holds and how it goes back: the adapter's factors, the optimizer's moments and counter, the weight average."""

    def __init__(self, adapted, optimizer, ema=None):
        self.adapted, self.optimizer, self.ema = adapted, optimizer, ema

    def capture(self) -> tuple[dict[str, Tensor], dict]:
        tensors: dict[str, Tensor] = {}
        for path, state in self.adapted.state().items():
            for name, param in state.items():
                tensors[f"adapter/{path}/{name}"] = param.detach().to("cpu", copy=True).contiguous()
        for name, tensor in self.optimizer.state_tensors().items():
            tensors[f"optimizer/{name}"] = tensor
        meta = {"optimizer_steps": self.optimizer.counters()}
        if self.ema is not None:
            averages, ema_meta = self.ema.state()
            tensors.update({f"ema/{name}": t for name, t in averages.items()})
            meta["ema"] = ema_meta
        return tensors, meta

    def restore(self, state: ResumeState) -> None:
        by_prefix = lambda prefix: {k[len(prefix):]: v for k, v in state.tensors.items() if k.startswith(prefix)}  # noqa: E731
        saved = by_prefix("adapter/")
        lacking = [path for path in self.adapted.layers if f"{path}/lora_A" not in saved or f"{path}/lora_B" not in saved]
        if lacking:
            raise ValueError(f"the saved state has no weights for {len(lacking)} adapter layers (first: {lacking[0]}); it belongs to another adapter")
        for path, layer in self.adapted.layers.items():
            layer.load_adapter_state({name: saved[f"{path}/{name}"] for name in layer.adapter_state() if f"{path}/{name}" in saved})
        self.optimizer.load_state_tensors(by_prefix("optimizer/"))
        steps = state.meta["optimizer_steps"]
        self.optimizer.set_counters([steps] * len(self.optimizer.stacks) if isinstance(steps, int) else steps)
        if self.ema is not None:
            if "ema" not in state.meta:
                raise ValueError("this run keeps weight averages but the saved state has none")
            self.ema.restore(by_prefix("ema/"), state.meta["ema"])


@dataclass(frozen=True, eq=False)
class ResumePoint:
    """Where a run continues from: the newest whole state in the store, or none for a fresh run."""

    store: ResumeStore
    state: ResumeState | None
    identity: str

    @property
    def step(self) -> int:
        return self.state.step if self.state else 0

    @property
    def position(self) -> int:
        return self.state.position if self.state else 0
