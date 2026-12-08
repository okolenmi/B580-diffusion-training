"""A stop that the child answers late: the kill waits while the child is still reporting, and comes at the grace when it is silent or at the ceiling when it never stops.

    python -m backend.tests.test_child_stopper
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.child_stopper import ChildStopper
from backend.tests.support import check, finish


class Child:
    """Alive until ``leave_after`` seconds from the first look; records the kill."""

    def __init__(self, leave_after: float | None = None):
        self.born, self.leave_after, self.killed = time.monotonic(), leave_after, False

    def is_alive(self, _pid: int) -> bool:
        return not self.killed and (self.leave_after is None or time.monotonic() - self.born < self.leave_after)

    def kill(self, _pid: int) -> None:
        self.killed = True


def escalate(child: Child, *, grace: float, ceiling: float | None = None, chatter: float = 0.0) -> float:
    """Seconds until ``escalate`` returns; ``chatter`` seconds of the child reporting every 50 ms from the stop on."""
    stopper = ChildStopper(gateway=child, grace=grace, ceiling=ceiling)
    started = time.monotonic()
    if chatter:
        def talk() -> None:
            while time.monotonic() - started < chatter:
                stopper.heard("run")
                time.sleep(0.05)
        threading.Thread(target=talk, daemon=True).start()
    stopper.escalate("run", 1)
    return time.monotonic() - started


child = Child()
took = escalate(child, grace=0.3)
check(child.killed and 0.3 <= took < 0.8, f"a silent child is killed at the grace ({took:.2f}s)")

child = Child(leave_after=0.2)
took = escalate(child, grace=0.5)
check(not child.killed and took < 0.5, f"a child that leaves in time is not killed ({took:.2f}s)")

child = Child()
took = escalate(child, grace=0.3, ceiling=3.0, chatter=1.0)
check(child.killed and 1.2 <= took < 2.0, f"a child still reporting gets the grace after its last word ({took:.2f}s)")

child = Child()
took = escalate(child, grace=0.3, ceiling=0.8, chatter=5.0)
check(child.killed and 0.8 <= took < 1.3, f"but not beyond the ceiling ({took:.2f}s)")

finish()
