"""StandbyPool -- the workers that finished a run and wait with their models loaded, as the server sees them.

The pool is a helper that must never get in anyone's way, so it is built on three rules:

* **Idle workers cost nothing in the ledger.** Admission never counts them; instead, before any graph run starts, every idle worker that
  cannot take the run is asked to leave and the pool waits until the card is given back. A run that does not match (another device, a
  bigger allocator budget than the worker was set up with, a graph that did not ask to keep models) therefore starts as if the worker
  had never existed.
* **A matching run is handed to the worker** through its channel folder instead of starting a process; the worker took it when the offer
  file is gone. A worker that is gone or does not answer in time is dropped and the run starts normally.
* **The worker owns its timer.** It exits by itself when the wait ends; nothing here has to remember to release anything. After a server
  restart the leftovers are asked to leave (``sweep``): warmth is lost, which is safe.

Which models a worker holds is decided inside it (the shelf drops what a later run does not use); the pool only knows the numbers the
worker published (``HolderState``).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from ...application.ports.graph_task_gateway import GraphTaskLaunch
from ..graph_protocol.standby import BUSY, IDLE, HolderState, StandbyChannel
from ..graph_protocol.job import WorkerJob

logger = logging.getLogger(__name__)


class StandbyPool:
    TAKE_WAIT_S = 3.0
    LEAVE_WAIT_S = 20.0

    def __init__(self, root: Path, *, alive: Callable[[int], bool], ask_to_leave: Callable[[int], None], kill: Callable[[int], None]) -> None:
        self._root = Path(root)
        self._alive, self._ask_to_leave, self._kill = alive, ask_to_leave, kill
        self._lock = threading.Lock()

    # -- starting a run --------------------------------------------------------------------------------------------------------------

    def new_channel(self, launch: GraphTaskLaunch) -> StandbyChannel:
        """A folder for a worker about to be started that may stay."""
        return StandbyChannel(self._root / f"worker-{int(launch.execution_id)}-{time.monotonic_ns()}")

    def claim(self, launch: GraphTaskLaunch) -> int | None:
        """Hand the run to a waiting worker that can take it (its pid), or None: the run starts a new process, and every other
        waiting worker has left the card by then."""
        with self._lock:
            taken: int | None = None
            for channel, state in self._holders():
                if taken is None and state.state == IDLE and self._fits(state, launch) and self._offer(channel, state, launch):
                    taken = state.pid
                elif state.state != BUSY:
                    self._dismiss(channel, state.pid)
            return taken

    def sweep(self) -> None:
        """Server start: waiting workers of a server that is gone are asked to leave."""
        with self._lock:
            for channel, state in self._holders():
                if state.state != BUSY:
                    self._dismiss(channel, state.pid)

    # -- asking ------------------------------------------------------------------------------------------------------------------------

    def serving(self, execution_id: int) -> list[int]:
        """Workers now running this execution, which may be a later job of a process started for another one."""
        return sorted(state.pid for _, state in self._holders() if state.state == BUSY and state.execution == int(execution_id))

    def reused_for_other(self, pid: int, execution_id: int) -> bool:
        """True when the process whose argv names ``execution_id`` is serving a different execution now."""
        for _, state in self._holders():
            if state.pid == pid:
                return state.execution != int(execution_id)
        return False

    # -- details ---------------------------------------------------------------------------------------------------------------------

    def _holders(self) -> list[tuple[StandbyChannel, HolderState]]:
        found: list[tuple[StandbyChannel, HolderState]] = []
        if not self._root.is_dir():
            return found
        for folder in sorted(self._root.iterdir()):
            channel = StandbyChannel(folder)
            state = channel.state() if folder.is_dir() else None
            if state is None:
                continue
            if not self._alive(state.pid):
                channel.remove()  # the worker died without cleaning up
                continue
            found.append((channel, state))
        return found

    @staticmethod
    def _fits(state: HolderState, launch: GraphTaskLaunch) -> bool:
        """Same device, and an allocator budget the worker's cap (set once per process) can hold."""
        if launch.keep_warm_s <= 0 or state.device != launch.device:
            return False
        if state.cap_mb is None:
            return True
        return launch.memory_budget_mb is not None and launch.memory_budget_mb <= state.cap_mb + 1.0

    def _offer(self, channel: StandbyChannel, state: HolderState, launch: GraphTaskLaunch) -> bool:
        channel.offer(WorkerJob.from_launch(launch))
        deadline = time.monotonic() + self.TAKE_WAIT_S
        while time.monotonic() < deadline:
            if channel.was_taken():
                channel.publish(replace(state, state=BUSY, execution=int(launch.execution_id)))  # busy from now, whatever the worker has written yet
                return True
            if not self._alive(state.pid):
                break
            time.sleep(0.05)
        channel.withdraw()
        return False

    def _dismiss(self, channel: StandbyChannel, pid: int) -> None:
        """Ask a waiting worker to leave and return when the card is free of it."""
        self._ask_to_leave(pid)
        deadline = time.monotonic() + self.LEAVE_WAIT_S
        while self._alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if self._alive(pid):
            logger.warning("standby worker %s did not leave in %.0f s; killing it", pid, self.LEAVE_WAIT_S)
            self._kill(pid)
            deadline = time.monotonic() + 5.0
            while self._alive(pid) and time.monotonic() < deadline:
                time.sleep(0.1)
        channel.remove()
