"""The worker's command line: the arguments the server spawns it with, and ``main``."""

from __future__ import annotations

import argparse
import signal
import threading
from pathlib import Path

from ...python_floor import require_python
from .worker import GraphWorker


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m backend.infrastructure.graph_worker",
        description="Run one graph execution and report through an event file.",
    )
    p.add_argument("--execution", type=int, required=True)
    p.add_argument("--graph", required=True, help="JSON GraphDefinition")
    p.add_argument("--events", required=True, help="append-only event file")
    p.add_argument("--commands", default=None, help="folder a page's actions arrive in (graph_protocol.commands); absent = no actions")
    # MEM-05 #1: the row's numbers, optional so a caller that has none
    # (and every test that never knew about them) still spawns -- the
    # child treats an absent pair as its explicit unknown.
    p.add_argument(
        "--memory-budget-mb",
        type=float,
        default=None,
        help="allocator MB this run may use (absent = unknown)",
    )
    p.add_argument(
        "--memory-grant-mb",
        type=float,
        default=None,
        help="device MB admission granted this run (absent = unknown)",
    )
    p.add_argument(
        "--memory-adaptive",
        action="store_true",
        help="the grant is a ceiling (budget was 'auto'): shrink it to the "
             "card's real free memory instead of refusing",
    )
    p.add_argument(
        "--vram-min-mb",
        type=float,
        default=0.0,
        help="the graph's declared floor; an adaptive run refuses below it",
    )
    p.add_argument(
        "--ram-max-mb",
        type=float,
        default=None,
        help="host-memory ceiling: the run is asked to stop when the process holds more (absent = no ceiling)",
    )
    p.add_argument("--holder", default=None, help="folder a worker that stays after a clean run waits in (graph_protocol.standby); absent = exit after the run")
    p.add_argument("--keep-warm-s", type=float, default=0.0, help="how long to wait for the next run once this one ended well (0 = exit)")
    return p


def main(argv: list[str] | None = None) -> int:
    # The floor first, before the signal handlers: a child that cannot run
    # should say why on stderr, where the supervisor's log will keep it.
    require_python()

    # Signals first, before anything that can take time -- which is the
    # whole point, because a stop that arrives before this line lands on
    # Python's default handler and kills the process instead of asking it.
    # `cancel` and `signal` are stdlib and already imported at module scope,
    # so this costs nothing and needs no project code.
    cancel = threading.Event()

    def _on_stop(_signum, _frame):
        # The gateway sends SIGINT for a cooperative stop and escalates to
        # SIGKILL after its grace period, so the only thing to do here is
        # let the runtime notice between steps.
        #
        # SIGTERM gets the same treatment: unhandled, the default disposition
        # kills the child on arrival and no outcome record is written
        # (docs/internals/backend-measurements.md). A run stopped by SIGTERM is stopped *on purpose* -- `kill`,
        # `docker stop` and systemd all send it -- and with no record the
        # supervisor falls back to "execution process exited without
        # reporting an outcome (crashed, or a device fault killed it)",
        # which is false, sends the reader to a crash that did not happen,
        # and loses the results the run had already produced.
        #
        # Making it cooperative does mean a SIGTERM does not kill
        # instantly: the stop is noticed at the next step boundary, so a
        # container runtime that wanted it gone sooner still sends
        # SIGKILL, and the project's own escalation is SIGINT -> SIGKILL
        # either way. What it buys is the outcome record and a released
        # device instead of an unexplained death. A worker waiting for its next run takes the same signal as "leave".
        cancel.set()

    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGTERM, _on_stop)

    args = build_parser().parse_args(argv)

    # Before anything imports torch: SYCL reads these at its own runtime
    # init, so setting them even slightly late is too late.
    from hardware.env import set_perf_env

    set_perf_env()

    from ..graph_protocol.standby import StandbyChannel
    from ..graph_protocol.job import WorkerJob

    holder = StandbyChannel(Path(args.holder)) if args.holder else None
    try:
        return GraphWorker(cancel, holder=holder, keep_warm_s=args.keep_warm_s).serve(WorkerJob.from_args(args))
    finally:
        if holder is not None:
            holder.remove()
