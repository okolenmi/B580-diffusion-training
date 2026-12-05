"""Resume: Resume Point reads the newest saved training state; Resume Saver restores it when the run starts and writes a new one every N steps."""

from __future__ import annotations

from typing import Any

from engine.session import TrainingSession
from engine.step.resume import ResumePoint, ResumeStore
from graph import EventIn, Inputs, Node, Port
from graph.events import CheckpointDue, RunOpening, StepFinished


class ResumePointNode(Node):
    DISPLAY_NAME = "Resume Point"
    CATEGORY = "Training"
    INPUTS = {
        "directory": Port("directory", str, required=False, default="output/resume", doc="Where the states are written (the last two are kept)."),
        "identity": Port("identity", str, required=False, default="",
                         doc="Names the run (the starter hashes its settings): a saved state of another run is refused instead of continued. Empty skips the check."),
    }
    OUTPUTS = {"point": Port("point", ResumePoint, doc="Wire to Resume Saver."),
               "start_step": Port("start_step", int, doc="Wire to the Trainer's `start_step`: the step the saved state was taken after (0 for a fresh run)."),
               "skip": Port("skip", int, doc="Wire to the Batcher's `skip`: the batches already handed out.")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        store = ResumeStore(inp.directory)
        state = store.latest(say=lambda message: self.context.report("warning", {"node": self.uid, "message": message}))
        point = ResumePoint(store, state, inp.identity)
        if state is None:
            return {"point": point, "start_step": 0, "skip": 0}
        if inp.identity and state.identity != inp.identity:
            raise self.error(f"{store.directory} holds the state of a different run (step {state.step}); delete that folder to start this run from the beginning")
        self.context.report("resume", {"node": self.uid, "message": f"resuming from step {state.step} ({state.position} batches already used)"})
        return {"point": point, "start_step": state.step, "skip": state.position}


class ResumeSaverNode(Node):
    DISPLAY_NAME = "Resume Saver"
    CATEGORY = "Training"
    INPUTS = {
        "session": Port("session", TrainingSession, doc="From the Trainer: the run whose state is saved."),
        "point": Port("point", ResumePoint, doc="From Resume Point: the state to continue from, and where states are written."),
        "every": Port("every", int, required=False, default=200, minimum=1, unit="steps", doc="Save the state after every this many steps."),
    }
    OUTPUTS = {"saved": Port("saved", int, doc="States written so far (0 at build time).")}
    EVENTS_IN = {"opening": EventIn(RunOpening, handler="on_open"), "step": EventIn(StepFinished, handler="on_step"),
                 "checkpoint": EventIn(CheckpointDue, handler="on_end")}

    def make(self, inp: Inputs) -> dict[str, Any]:
        self.every, self.point = inp.every, inp.point
        self.checkpoint = inp.session.resume_state()
        self._saved, self._position, self.written = inp.point.step, inp.point.position, 0
        return {"saved": 0}

    def on_open(self, _event: RunOpening, _ctx) -> None:
        """Before the trainer's own preparation: a cleaner puts its frozen weights back on top of what is restored here."""
        if self.point.state is not None:
            self.checkpoint.restore(self.point.state)

    def on_step(self, event: StepFinished, _ctx) -> None:
        self._position = event.position
        if event.step % self.every == 0:
            self._write(event.step)

    def on_end(self, event: CheckpointDue, _ctx) -> None:
        """A run stopped on request leaves a state at the step it stopped on. A finished run keeps its states (deleting them here could
        happen before the final adapter file is written); whoever starts runs deletes the folder once the result is safe."""
        if event.reason != "finished" and event.step > self._saved:
            self._write(event.step)

    def _write(self, step: int) -> None:
        if self.checkpoint.ema is not None:
            self.checkpoint.ema.update(step)  # the average may not have seen this step yet
        tensors, meta = self.checkpoint.capture()
        self.point.store.save(step, self._position, self.point.identity, tensors, meta)
        self._saved = step
        self.written += 1
