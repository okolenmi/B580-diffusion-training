"""Delivery classes: which domain events a client may lose.

``lifecycle``
    Something happened that changes what a client should believe (a run finished, failed, stopped). The bus keeps these for replay, and
    a slow client loses one only when nothing less important is queued.

``delta``
    A partial update that the client can read again from the stored rows: ``graph_execution_progressed``. Never replayed; the first to
    be dropped for a slow client.

Anything not listed is lifecycle, the safe direction to default.
"""

from __future__ import annotations

DELTA_EVENT_TYPES = frozenset({"graph_execution_progressed"})


def is_lifecycle(event_type: str) -> bool:
    return event_type not in DELTA_EVENT_TYPES
