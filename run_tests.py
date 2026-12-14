"""Everything that can be checked without the card, in one command.

    python run_tests.py                      # the guard tier of every suite: fast tests that notice trouble anywhere (about a minute and a half)
    python run_tests.py --acceptance         # guard plus the slow whole-system tests (training steps, starter graphs, child processes, browser)
    python run_tests.py --all                # everything, including the scoped tests of single features
    python run_tests.py trainer backend      # only these suites
    python run_tests.py --all trainer -- hex # name parts after -- narrow the tests of the trainer suite (any tier you asked for)
    python run_tests.py trainer -- -j 1      # ... and so does -j N, the number of checks run at once
    python run_tests.py -v                   # show every line the suites print (by default only failures and a progress line)

Tiers are listed in ``tests/tiers.py``; a test file that is not listed there stops the run. Suites: ``imports`` (layer rules and the ComfyUI guard), ``trainer`` (``tests/check_*.py``), ``backend``
(``backend/tests``; both run their files in a pool), ``frontend`` (``node --test``) and ``browser`` (a real server and Chromium on tiny CPU stand-ins, ``tests/browser``;
skipped without playwright). The Python suites need torch, so they run with the first
interpreter that has it: this one, then ``$VENV_PYTHON``, then ``VENV_PYTHON`` from ``.env``, then ``../venv``.
Hardware checks are not here; they are listed in TESTING.md.

The console stays quiet: a failure is shown the moment it appears, and every 20 s one line says how long the suite has run and what it printed
last. Each suite's whole output is written to ``.test-logs/<suite>.log``, and what failed is repeated at the very end, below the table. A trainer
check or a browser check still running after its limit is killed and reported with its last lines.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from tests import tiers

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / ".test-logs"
HEARTBEAT = 20.0
FAILURE = re.compile(r"\s*(FAIL|not ok)\b|FILE\(S\) FAILED|scripts passed.*failed:|TIMED OUT")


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


def listing_problems() -> list[str]:
    """Test files the tier list does not match (a new file must be given a tier)."""
    found = {
        "trainer": {p.stem for p in (ROOT / "tests").glob("check_*.py")},
        "backend": {p.stem for p in (ROOT / "backend" / "tests").glob("test_*.py")},
        "frontend": {p.name.removesuffix(".test.mjs") for p in (ROOT / "frontend" / "tests").glob("*.test.mjs")},
    }
    tables = {"trainer": tiers.TRAINER, "backend": tiers.BACKEND, "frontend": tiers.FRONTEND}
    return [f"{suite}: {line}" for suite, table in tables.items() for line in tiers.problems(table, found[suite])]


def suites(python: str, level: str, filters: list[str]) -> dict[str, list[str] | None]:
    """The command of each suite for the chosen ``level`` of tiers; ``filters`` keep only the trainer, backend and frontend tests whose name contains one of them."""
    def chosen(table: dict[str, tuple[str, ...]]) -> list[str]:
        return [n for n in tiers.names(table, level) if not filters or any(f in n for f in filters)]

    trainer, backend, frontend = chosen(tiers.TRAINER), chosen(tiers.BACKEND), chosen(tiers.FRONTEND)
    return {
        "imports": [python, "scripts/check_imports.py"],
        "trainer": [python, "-m", "tests.run_all", "--only", *trainer] if trainer else [python, "-c", "print('no trainer test matches')"],
        "backend": [python, "backend/tests/run_all.py", "--only", *(f"{n}.py" for n in backend)] if backend else [python, "-c", "print('no backend test matches')"],
        "frontend": ["node", "--test", *(f"frontend/tests/{n}.test.mjs" for n in frontend)] if frontend and shutil.which("node") else None,
        "browser": [python, "-m", "tests.browser"] if has_playwright(python) else None,
    }


def run_suite(name: str, command: list[str], verbose: bool) -> tuple[int, list[str]]:
    """Runs one suite and keeps its whole output in ``.test-logs/<name>.log``; the console gets failures and a progress line, or everything with ``verbose``."""
    LOGS.mkdir(exist_ok=True)
    lines: list[str] = []
    feed: queue.Queue[str | None] = queue.Queue()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    started = shown = time.perf_counter()
    last = ""
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace", env=env) as process, \
            (LOGS / f"{name}.log").open("w", encoding="utf8") as log:
        def pump() -> None:
            for line in process.stdout:
                feed.put(line)
            feed.put(None)

        threading.Thread(target=pump, daemon=True).start()
        while True:
            try:
                line = feed.get(timeout=HEARTBEAT)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                log.write(line)
                text = line.rstrip("\n")
                lines.append(text)
                last = text.strip() or last
                if verbose or FAILURE.match(text):
                    print(line, end="", flush=True)
                    shown = time.perf_counter()
            if not verbose and time.perf_counter() - shown >= HEARTBEAT:
                print(f"   {name} {time.perf_counter() - started:.0f}s, last output: {last[:100]}", flush=True)
                shown = time.perf_counter()
    return process.returncode, lines


def failures(lines: list[str]) -> list[str]:
    """The lines of a suite's output that name what failed, with the indented lines a runner prints under a failed check (each runner ends with such lines)."""
    found, after_summary, under = [], False, 0
    for line in lines:
        if "FILE(S) FAILED" in line:
            after_summary = True
            found.append(line.strip())
        elif after_summary and re.match(r"\s+- \S", line):
            found.append(line.strip())
        elif re.match(r"\s*(FAIL|not ok)\b", line) or re.search(r"scripts passed.*failed:", line):
            found.append(line.strip())
            under = 12
        elif under and line.startswith("       "):
            found.append("    " + line.strip())
            under -= 1
        else:
            under = 0
    return found[:60]


def main(argv: list[str]) -> int:
    filters: list[str] = []
    level = "all" if "--all" in argv else "acceptance" if "--acceptance" in argv else "guard"
    argv = [a for a in argv if a not in ("--all", "--acceptance")]
    if problems := listing_problems():
        print("tests/tiers.py does not match the test files:\n  " + "\n  ".join(problems))
        return 2
    verbose = any(a in ("-v", "--verbose") for a in argv[: argv.index("--") if "--" in argv else len(argv)])
    if "--" in argv:
        cut = argv.index("--")
        argv, filters = argv[:cut], argv[cut + 1:]
    python = resolve_interpreter()
    table = suites(python, level, filters)
    argv = [a for a in argv if a not in ("-v", "--verbose")]
    unknown = [a for a in argv if a not in table]
    if unknown:
        print(f"unknown suite {unknown}; choose from {', '.join(table)}")
        return 2
    print(f"interpreter: {python}; tests: {level}")
    results: list[tuple[str, str, float]] = []
    failed: dict[str, list[str]] = {}
    for name in argv or [s for s in table if s != "browser" or level != "guard"]:
        command = table[name]
        if command is None:
            results.append((name, "skipped (needs " + ("playwright with Chromium" if name == "browser" else "node") + ")", 0.0))
            continue
        started = time.perf_counter()
        print(f"\n== {name} ==", flush=True)
        code, lines = run_suite(name, command, verbose)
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
