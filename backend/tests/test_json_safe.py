"""Unit tests -- the JSON boundary (docs 07 F-03, F-09).

Pins the places where a payload becomes bytes: the walker in ``backend/json_safe.py``, the event serializer and the monitor bus (which
serializes node telemetry).

Run directly: python backend/tests/test_json_safe.py
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.domain.events import GraphExecutionProgressed
from backend.infrastructure.monitor_bus import SharedMonitorBus
from backend.json_safe import sanitize, strict_dumps
from backend.presentation.event_stream import serialize_event
from backend.tests.support import check, finish

NAN = float("nan")
INF = float("inf")


def strict_loads(text: str) -> object:
    """Parse like a browser: NaN/Infinity are a syntax error."""

    def reject(constant: str):
        raise ValueError(f"invalid JSON constant {constant}")

    return json.loads(text, parse_constant=reject)


def test_walker() -> None:
    print("\n== sanitize: non-finite floats -> null + named keys ==")
    clean = sanitize(
        {
            "loss": NAN,
            "avg_loss": INF,
            "best": -INF,
            "step": 7,
            "name": "ok",
            "missing": None,
            "flag": True,
            "nested": {"values": {"peak_vram": NAN}, "ok": 1.5},
            "series": [1.0, NAN],
        }
    )
    check(clean["loss"] is None and clean["avg_loss"] is None, "floats become null")
    check(clean["best"] is None, "-inf becomes null too")
    check(
        clean["nonfinite"] == {"loss": "nan", "avg_loss": "inf", "best": "-inf"},
        f"every replaced key is named with its kind (got {clean['nonfinite']})",
    )
    check(
        clean["step"] == 7 and clean["name"] == "ok" and clean["flag"] is True,
        "ordinary values pass through untouched",
    )
    check(clean["missing"] is None, "a real null stays null")
    check(clean["series"] == [1.0, None], "a bare array is cleaned, nulled")
    check(
        clean["nested"]["values"]["nonfinite"] == {"peak_vram": "nan"},
        f"nested objects name their own key (got {clean['nested']['values']})",
    )
    check(
        clean["nested"]["ok"] == 1.5 and "nonfinite" not in clean["nested"],
        "a sibling without a bad value gets no marker",
    )

    # A list of objects: each item is self-describing (this is what
    # makes {"runs": [...]} renderable without path arithmetic).
    listed = sanitize({"runs": [{"id": 1, "current_loss": INF}, {"id": 2}]})
    check(
        listed["runs"][0]["nonfinite"] == {"current_loss": "inf"},
        f"list items name their own field (got {listed['runs'][0]})",
    )
    check(
        "nonfinite" not in listed["runs"][1] and "nonfinite" not in listed,
        "no marker where nothing was non-finite",
    )
    check("nonfinite" not in sanitize({"loss": 0.5}), "clean payload unchanged")


def test_strict_dumps_guard() -> None:
    print("\n== strict_dumps: the invariant guard ==")
    text = strict_dumps(sanitize({"loss": NAN, "step": 3}))
    check(strict_loads(text) == {"loss": None, "step": 3, "nonfinite": {"loss": "nan"}},
          f"sanitized output is strict JSON ({text})")
    try:
        strict_dumps({"loss": NAN})
    except ValueError:
        check(True, "an unsanitized non-finite float raises instead of shipping NaN")
    else:
        check(False, "strict_dumps must refuse a bare NaN")


def test_serialize_event_nonfinite() -> None:
    # The reproduction of docs 07 F-03, rebuilt on the events that still
    # exist. It needs a non-finite *float field*, which after the run
    # events' removal is `duration_ms`; nothing about the bug is specific
    # to what the field means, only to it being a float that diverged.
    print("\n== SSE serializer: a diverged value never ships bare NaN ==")
    event = GraphExecutionProgressed(
        execution_id=1, node_id="nA", ok=True, duration_ms=NAN,
        occurred_at=dt.datetime.now(dt.UTC),
    )
    text = serialize_event(event)
    payload = strict_loads(text)  # raises == F-03 reproduces
    check(isinstance(payload, dict), "frame parses with a strict parser")
    check(payload["duration_ms"] is None,
          f"the diverged float is null (got {payload['duration_ms']!r})")
    check(
        payload["nonfinite"] == {"duration_ms": "nan"},
        f"its path is named with its kind (got {payload.get('nonfinite')})",
    )
    check(
        payload["node_id"] == "nA" and payload["ok"] is True
        and payload["type"] == "graph_execution_progressed",
        "the finite fields of the same frame survive",
    )

    inf_event = GraphExecutionProgressed(
        execution_id=1, node_id="nB", ok=True, duration_ms=INF,
        occurred_at=dt.datetime.now(dt.UTC),
    )
    inf_payload = strict_loads(serialize_event(inf_event))
    check(inf_payload["nonfinite"] == {"duration_ms": "inf"},
          "infinity is distinguished from NaN in the marker")
    check("NaN" not in text and "Infinity" not in text, "no bare tokens in the bytes")


def test_monitor_frames_are_strict() -> None:
    print("\n== monitor frames: node telemetry is sanitized at the adapter ==")
    bus = SharedMonitorBus()
    bus.report(
        "m1",
        {"type": "step", "step": 7, "loss": NAN, "vram_reserved_mb": 4096.0},
    )

    async def replay(bus: SharedMonitorBus, monitor_id: str) -> str:
        buffer = bus.subscribe([monitor_id])  # history replays into a fresh subscriber
        return (await buffer.take(2))[1][1]  # after the opener

    text = asyncio.run(replay(bus, "m1"))
    payload = strict_loads(text)
    check(payload["loss"] is None, f"NaN loss became null (got {text})")
    check(payload["nonfinite"] == {"loss": "nan"}, f"marker (got {payload.get('nonfinite')})")
    check(payload["vram_reserved_mb"] == 4096.0, "finite fields untouched")
    check(payload["step"] == 7, "step untouched")

    clean_bus = SharedMonitorBus()
    clean_bus.report("m2", {"type": "step", "step": 1, "loss": 0.5})
    clean_payload = strict_loads(asyncio.run(replay(clean_bus, "m2")))
    check(
        "nonfinite" not in clean_payload and clean_payload["loss"] == 0.5,
        f"a healthy report is byte-identical to before (got {clean_payload})",
    )


def main() -> None:
    test_walker()
    test_strict_dumps_guard()
    test_serialize_event_nonfinite()
    test_monitor_frames_are_strict()
    finish()


if __name__ == "__main__":
    main()