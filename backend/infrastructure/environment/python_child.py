"""Asking a Python interpreter one question in a throwaway process.

The source prints its answer as one JSON object with an ``ok`` key. Whatever else reaches stdout around it (the XPU runtime prints a
Rusticl/Mesa banner first) is ignored.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChildAnswer:
    #: The object the source printed, or None when there is none; ``problem`` and ``detail`` then say what went wrong.
    payload: dict | None
    problem: str = ""
    detail: str = ""

    @property
    def failure(self) -> str:
        return f"{self.problem}: {self.detail}" if self.detail else self.problem


def last_answer(output: str) -> dict | None:
    """The last line of ``output`` that is a JSON object with an ``ok`` key, or None."""
    for line in reversed(output.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict) and "ok" in payload:
            return payload
    return None


def ask_python(interpreter: str, source: str, timeout: float, *, isolated: bool = False) -> ChildAnswer:
    """``interpreter -c source``. ``isolated`` (``-I``) keeps the current folder and the user's own settings out of another environment's answer."""
    command = [interpreter, *(["-I"] if isolated else []), "-c", source]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return ChildAnswer(None, f"{interpreter} did not answer within {timeout:.0f}s")
    except OSError as exc:
        return ChildAnswer(None, f"{interpreter} could not be run", str(exc))
    payload = last_answer(done.stdout)
    if payload is not None:
        return ChildAnswer(payload)
    said = (done.stderr or "").strip()[-400:]
    if done.returncode != 0:
        return ChildAnswer(None, f"{interpreter} exited with status {done.returncode}", said)
    return ChildAnswer(None, f"{interpreter} gave no answer", said or done.stdout.strip()[-400:])
