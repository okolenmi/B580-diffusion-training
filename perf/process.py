"""Running the trainer, or one of the labs, as a child process: the command line, and a run whose output is kept in a log file."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


def training_command(*arguments: str, python: str = sys.executable) -> list[str]:
    """``python -m run sdxl-lora`` with ``arguments``; where one is given twice, the later one wins."""
    return [python, "-m", "run", "sdxl-lora", *arguments]


@dataclass(frozen=True)
class Finished:
    """How a child ended: ``error`` is empty when it left with the expected code in time."""

    seconds: float
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def run_logged(command: Sequence[str], log: str | Path, *, timeout_s: float, env: Mapping[str, str] | None = None, expected: int = 0) -> Finished:
    """Runs ``command`` with ``env`` added to this process's environment; stdout and stderr go to ``log``, headed by the command line."""
    started = time.monotonic()
    try:
        with open(log, "w", encoding="utf8") as handle:
            handle.write("$ " + " ".join(command) + "\n")
            handle.flush()
            done = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}, timeout=timeout_s, check=False)
        error = "" if done.returncode == expected else f"exit code {done.returncode}" + (f", expected {expected}" if expected else "")
    except subprocess.TimeoutExpired:
        error = f"timed out after {timeout_s:.0f} s"
    return Finished(time.monotonic() - started, error)
