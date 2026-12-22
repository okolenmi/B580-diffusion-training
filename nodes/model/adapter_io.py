"""Save and load adapter files. Saving is an event subscriber: wire a trigger's ``due`` and the trainer's ``ended`` to it."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

from engine.conditioner import Conditioner
from engine.adapter_plan import AdapterInit, AdapterPlan
from engine.session import TrainingSession
from engine.step.save_probe import SaveProbe
from families.api.parts import AdapterMerge, AdapterWeights, DenoiserPart
from graph import DisplayModule, EventIn, Group, Inputs, Node, Port, Series
from graph.events import CheckpointDue

_SERVICE = "models"


class SaveAdapterNode(Node):
    DISPLAY_NAME = "Save Adapter"
    CATEGORY = "Output"
    INPUTS = {
        "session": Port("session", TrainingSession, doc="From the Trainer: the run to save. Every file is the adapter as it is at that step."),
        "directory": Port("directory", str, required=False, default="output/adapters"),
        "name": Port("name", str, required=False, default="adapter", doc="File name stem; the step is appended."),
        "format": Port("format", str, required=False, default="auto",
                       doc="File format (key naming scheme). auto: kohya where it can hold the adapter, native for DoRA. "
                           "Choices depend on the model's family: kohya, native."),
        "conditioner": Port("conditioner", Conditioner, required=False, doc="Needed by the probe: the conditioner the trainer uses."),
        "probe": Port("probe", bool, required=False, default=False, group="diagnostics",
                      doc="Before each file is written, run a forward pass with the adapter as it is now and keep its inputs and outputs in "
                          "<file>.probe.safetensors; `accept save-probe` then checks that the saved file reproduces it."),
        "probe_seed": Port("probe_seed", int, required=False, default=0, group="diagnostics", visible_when=("probe", True),
                           doc="Picks the probe prompt and noise (the empty prompt is probed too)."),
    }
    GROUPS = (Group("diagnostics", "Diagnostics", collapsed=True, advanced=True),)
    OUTPUTS = {"saved": Port("saved", int, doc="Files written so far (0 at build time).")}
    EVENTS_IN = {"checkpoint": EventIn(CheckpointDue, handler="on_checkpoint", scoped=True)}
    MODULES = (
        DisplayModule("status", "line", "Last file", value_key="status", group="files", doc="The adapter file written most recently."),
        DisplayModule("saved", "result", "Saved", group="files", series=(Series("file", "file"), Series("step", "at step"), Series("written", "files written")),
                      doc="The newest adapter file and how many this run has written."),
    )

    def make(self, inp: Inputs) -> dict[str, Any]:
        self.session: TrainingSession = inp.session
        self.model = self.session.trainee
        try:
            scheme = self.model.family.writing_scheme(self.model.kind, inp.format)
        except ValueError as error:
            raise self.error(str(error)) from error
        self.format, self.directory, self.stem, self.written = scheme.name, inp.directory, inp.name, []
        self.probe = None
        if inp.probe:
            if inp.conditioner is None:
                raise self.error("the probe needs the conditioner wired in")
            self.probe = SaveProbe(self.model, getattr(inp.conditioner, "inner", inp.conditioner), seed=inp.probe_seed)
        return {"saved": 0}

    def _write(self, label: str, step: int) -> str:
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, f"{self.stem}_{label}.safetensors")
        if self.probe is not None:  # first: nothing has been exported or written yet, the adapter is exactly what training used
            self.probe.record(path.replace(".safetensors", ".probe.safetensors"), step, os.path.basename(path))
        self._export(path, step)
        ema = self.session.ema
        if ema is not None:
            ema.update(step)  # idempotent: the average may not have seen this step yet
            for index in range(len(ema.sigma_rels)):
                with ema.applied(index):
                    self._export(path.replace(".safetensors", f"_{ema.label(index)}.safetensors"), step)
        return path

    def _export(self, path: str, step: int) -> None:
        self.model.family.save_adapter(path, self.model.adapter_weights(step, self.format))
        self.written.append(path)

    def on_checkpoint(self, event: CheckpointDue, ctx) -> None:
        name = os.path.basename(self._write(f"step{event.step:06d}", event.step))
        self.context.report(f"node:{self.uid}", {"step": event.step, "file": name, "written": len(self.written),
                                                 "status": f"Saved {name} (step {event.step}, {event.reason})"})


class LoadAdapterNode(Node):
    DISPLAY_NAME = "Load Adapter"
    CATEGORY = "Model"
    INPUTS = {
        "model": Port("model", AdapterPlan, doc="The plan whose training starts from the adapter instead of from a fresh one."),
        "file": Port("file", str, required=False, default="", picker="model_file", ui={"picker_scope": "loras"},
                     doc="An adapter under the loras folder, or an absolute path. Empty: use `weights`."),
        "weights": Port("weights", AdapterWeights, required=False, doc="An adapter in hand (the Trainer's `adapter` output), used when no file is named."),
        "format": Port("format", str, required=False, default="auto",
                       doc="auto: the format the file names in its metadata, kohya when it names none."),
    }
    OUTPUTS = {"model": Port("model", AdapterPlan, doc="The same plan, starting from these weights. Its layers must match the file's exactly: same rank, targets and kind.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        if bool(inp.file) == (inp.weights is not None):
            raise self.error("name an adapter file or wire adapter weights, one of the two")
        return {"model": replace(inp.model, init=AdapterInit(inp.file, inp.weights, inp.format))}


class MergeAdapterNode(Node):
    DISPLAY_NAME = "Merge Adapter"
    CATEGORY = "Model"
    INPUTS = {
        "denoiser": Port("denoiser", DenoiserPart),
        "file": Port("file", str, picker="model_file", ui={"picker_scope": "loras"}, doc="A LoRA under the loras folder, named as `format` says."),
        "strength": Port("strength", float, required=False, default=1.0, step=0.05,
                         doc="Multiplies the adapter's own scaling; 1 merges it as saved, negative removes its effect."),
        "format": Port("format", str, required=False, default="kohya", advanced=True, doc="The file's naming: kohya or native. DoRA weights cannot be merged."),
    }
    OUTPUTS = {"denoiser": Port("denoiser", DenoiserPart, doc="The same denoiser; the adapter is baked in when Inject Adapter loads it. "
                                                              "Chain several nodes to merge several adapters, in order.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        part: DenoiserPart = inp.denoiser
        return {"denoiser": replace(part, merges=(*part.merges, AdapterMerge(inp.file, inp.strength, inp.format)))}
