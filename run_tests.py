"""Everything that can be checked without the card, in one command.

    python run_tests.py                      # all suites
    python run_tests.py trainer backend      # only these suites
    python run_tests.py trainer -- memory    # name parts after -- go to the trainer checks
    python run_tests.py trainer -- -j 1      # ... and so does -j N, the number of checks run at once

Suites: ``imports`` (layer rules and the ComfyUI guard), ``trainer`` (``tests/check_*.py``), ``backend``
(``backend/tests``; both run their files in a pool), ``frontend`` (``node --test``) and ``browser`` (a real server and Chromium on tiny CPU stand-ins, ``tests/browser``;
skipped without playwright). The Python suites need torch, so they run with the first
interpreter that has it: this one, then ``$VENV_PYTHON``, then ``VENV_PYTHON`` from ``.env``, then ``../venv``.
Hardware checks are not here; they are listed in TESTING.md.

Each suite's whole output is also written to ``.test-logs/<suite>.log``, and what failed is repeated at the very end, below the table, so a
long run's failure is not lost in what came after it. A trainer check or a browser check still running after its limit is killed and reported.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / ".test-logs"


def has_torch(python: str) -> bool:
    try:
        return subprocess.run([python, "-c", "import torch"], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def dotenv_python() -> str | None:
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf8").splitlines():
        key, _, value = line.strip().partition("=")
        if key == "VENV_PYTHON" and value.strip():
            return value.strip().strip("\"'")
    return None


def resolve_interpreter() -> str:
    sibling = ROOT.parent / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    candidates = [os.environ.get("VENV_PYTHON"), dotenv_python(), str(sibling)]
    if has_torch(sys.executable):
        return sys.executable
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and has_torch(candidate):
            return candidate
    tried = "\n".join(f"  - {c}" for c in (sys.executable, *candidates) if c)
    sys.exit(f"No Python with torch found.\n{tried}\nSet VENV_PYTHON (see .env.example) or run this with that interpreter.")


def has_playwright(python: str) -> bool:
    probe = "from playwright.sync_api import sync_playwright as p\nwith p() as x: x.chromium.executable_path"
    try:
        return subprocess.run([python, "-c", probe], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def suites(python: str, trainer_filters: list[str]) -> dict[str, list[str] | None]:
    frontend = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "frontend" / "tests").glob("*.test.mjs"))
    return {
        "imports": [python, "scripts/check_imports.py"],
        "trainer": [python, "-m", "tests.run_all", *trainer_filters],
        "backend": [python, "backend/tests/run_all.py"],
        "frontend": ["node", "--test", *frontend] if shutil.which("node") else None,
        "browser": [python, "-m", "tests.browser"] if has_playwright(python) else None,
    }


def run_suite(name: str, command: list[str]) -> tuple[int, list[str]]:
    """Runs one suite, showing its output as it comes and keeping it in ``.test-logs/<name>.log``."""
    LOGS.mkdir(exist_ok=True)
    lines: list[str] = []
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace", env=env) as process, \
            (LOGS / f"{name}.log").open("w", encoding="utf8") as log:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            lines.append(line.rstrip("\n"))
    return process.returncode, lines


def failures(lines: list[str]) -> list[str]:
    """The lines of a suite's output that name what failed (each runner ends with such lines; this does not interpret them further)."""
    found, after_summary = [], False
    for line in lines:
        if "FILE(S) FAILED" in line:
            after_summary = True
            found.append(line.strip())
        elif after_summary and re.match(r"\s+- \S", line):
            found.append(line.strip())
        elif re.match(r"\s*(FAIL|not ok)\b", line) or re.search(r"scripts passed.*failed:", line):
            found.append(line.strip())
    return found[:40]


def main(argv: list[str]) -> int:
    filters: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, filters = argv[:cut], argv[cut + 1:]
    python = resolve_interpreter()
    table = suites(python, filters)
    unknown = [a for a in argv if a not in table]
    if unknown:
        print(f"unknown suite {unknown}; choose from {', '.join(table)}")
        return 2
    print(f"interpreter: {python}")
    results: list[tuple[str, str, float]] = []
    failed: dict[str, list[str]] = {}
    for name in argv or list(table):
        command = table[name]
        if command is None:
            results.append((name, "skipped (needs " + ("playwright with Chromium" if name == "browser" else "node") + ")", 0.0))
            continue
        started = time.perf_counter()
        print(f"\n== {name} ==", flush=True)
        code, lines = run_suite(name, command)
        if code != 0:
            failed[name] = failures(lines)
        results.append((name, "ok" if code == 0 else f"FAILED (exit {code})", time.perf_counter() - started))
    print("\n" + "\n".join(f"{name:10} {verdict:30} {seconds:6.1f}s" for name, verdict, seconds in results))
    for name, lines in failed.items():
        print(f"\n{name} failed ({LOGS / (name + '.log')}):")
        print("\n".join(f"  {line}" for line in lines) or "  (no failing name in its output; read the log)")
    return 0 if all(v == "ok" or v.startswith("skipped") for _, v, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
