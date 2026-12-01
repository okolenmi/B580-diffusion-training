"""StandbyChannel -- the folder a standby worker and the server talk through.

A worker that keeps its models for the next run waits in this folder; the server looks into it to see whether the waiting worker
can take a run. Two small files, each replaced whole (written aside, then renamed) so neither side reads a half-written one:

``state.json``  written by the worker: what it is doing (``idle`` waiting, ``busy`` running a job, ``closing`` about to exit), the
                job it runs, the device and allocator cap it was set up with, when it gives up waiting.
``job.json``    written by the server: the next run. The worker takes it by deleting it, which is also the server's proof that it was taken.

Nothing here knows what a run is; the worker (``graph_worker``) and the pool (standby_pool) decide.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ..graph_worker.job import WorkerJob

IDLE, BUSY, CLOSING = "idle", "busy", "closing"


@dataclass(frozen=True)
class HolderState:
    pid: int
    state: str
    execution: int
    device: str = "xpu"
    #: The allocator cap the process was set up with (None = uncapped): a later run may not ask for more.
    cap_mb: float | None = None
    #: When an idle worker gives up waiting (epoch seconds).
    until: float = 0.0
    #: What the idle worker keeps, for the console and the status line.
    held_mb: float = 0.0


class StandbyChannel:
    STATE, JOB = "state.json", "job.json"

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    # -- worker side -----------------------------------------------------------------------------------------------------------------

    def publish(self, state: HolderState) -> None:
        self._replace(self.STATE, json.dumps(asdict(state)))

    def take_job(self) -> WorkerJob | None:
        path = self.folder / self.JOB
        try:
            job = WorkerJob.from_file(path)
            path.unlink()
        except (OSError, ValueError, TypeError):
            return None
        return job

    # -- server side -----------------------------------------------------------------------------------------------------------------

    def state(self) -> HolderState | None:
        try:
            return HolderState(**json.loads((self.folder / self.STATE).read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None

    def offer(self, job: WorkerJob) -> None:
        self._replace(self.JOB, job.to_json())

    def withdraw(self) -> bool:
        """Take the offer back; False when the worker had already taken it."""
        try:
            (self.folder / self.JOB).unlink()
            return True
        except OSError:
            return False

    def was_taken(self) -> bool:
        return not (self.folder / self.JOB).exists()

    def remove(self) -> None:
        for name in (self.STATE, self.JOB):
            try:
                (self.folder / name).unlink()
            except OSError:
                pass
        try:
            self.folder.rmdir()
        except OSError:
            pass

    def _replace(self, name: str, text: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        aside = self.folder / f".{name}.{os.getpid()}.{time.monotonic_ns()}"
        aside.write_text(text, encoding="utf-8")
        os.replace(aside, self.folder / name)
