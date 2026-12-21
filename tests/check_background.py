"""The timer thread (background/): it ticks until stopped, survives a failing tick, stops on request and never blocks the process that owns it."""

from __future__ import annotations

import logging
import threading
import time

from background.worker import PeriodicWorker
from tests.support import check, raises, run


def wait_for(condition, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def ticks_and_stops():
    count: list[int] = []
    with PeriodicWorker(lambda: count.append(1), 0.01, "ticker") as worker:
        check(wait_for(lambda: len(count) >= 3), "it ticks on its own thread until stopped")
        check(worker.alive, "the thread is alive while it runs")
    settled = len(count)
    time.sleep(0.05)
    check(not worker.alive and len(count) == settled, "leaving the block stops the thread and the ticks")
    check(all(t.name != "ticker" for t in threading.enumerate()), "no thread is left behind")


def survives_a_bad_tick():
    calls: list[int] = []

    def tick() -> None:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("one bad reading")

    logging.disable(logging.CRITICAL)
    try:
        with PeriodicWorker(tick, 0.01, "flaky"):
            check(wait_for(lambda: len(calls) >= 3), "a tick that raised does not end the timer")
    finally:
        logging.disable(logging.NOTSET)


def stops_on_request():
    count: list[int] = []
    asked = threading.Event()
    worker = PeriodicWorker(lambda: count.append(1), 0.01, "asked", stop_when=asked.is_set)
    worker.start()
    wait_for(lambda: len(count) >= 1)
    asked.set()
    check(wait_for(lambda: not worker.alive), "the loop ends by itself once ``stop_when`` says so")
    worker.stop()


def stop_is_forgiving():
    worker = PeriodicWorker(lambda: None, 0.01, "never")
    worker.stop()
    check(not worker.alive, "stop before start does nothing and does not raise")
    worker.start()
    worker.stop()
    worker.stop()
    check(not worker.alive, "a second stop does not raise")


def waits_for_a_tick_only_so_long():
    release = threading.Event()
    stuck = PeriodicWorker(release.wait, 0.01, "stuck", join_timeout=0.1)
    stuck.start()
    time.sleep(0.05)
    began = time.monotonic()
    stuck.stop()
    check(time.monotonic() - began < 1.0 and stuck.alive, "stop gives up on a tick that never returns, and the thread is a daemon")
    release.set()
    check(wait_for(lambda: not stuck.alive), "it ends once that tick returns")


def refuses_a_bad_interval():
    raises(ValueError, lambda: PeriodicWorker(lambda: None, 0, "x"), "an interval of zero", "must be positive")
    raises(ValueError, lambda: PeriodicWorker(lambda: None, -1.0, "x"), "a negative interval", "must be positive")


if __name__ == "__main__":
    run(ticks_and_stops, survives_a_bad_tick, stops_on_request, stop_is_forgiving, waits_for_a_tick_only_so_long, refuses_a_bad_interval)
