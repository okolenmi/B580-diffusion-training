"""Runs every ``check_*`` script in this folder, each in its own process, and prints one line per script.

    python -m tests.run_all                  # everything, several at a time
    python -m tests.run_all pipeline         # only scripts whose name contains "pipeline"
    python -m tests.run_all -j 1             # one at a time
    python -m tests.run_all --only check_data check_hex   # exactly these (run_tests.py picks them by tier, see tests/tiers.py)
    python -m tests.run_all --timeout 300    # a script still running after 300 s is killed and reported (default 900)

Exit status is non-zero when any script fails. ``check_perf`` and the reference equivalences are skipped when their inputs are absent
(they say so themselves). The scripts are independent (each builds its own scratch folders), so they run in a pool; the slowest of the
last run start first, which is what keeps the whole run near its longest script. The timings are kept in ``tests/.timings.json``
(not tracked). Each child gets its share of the cores for torch's own threads, so a pool does not oversubscribe the machine.
A script's output is shown when it ends (a failed one with what failed); while scripts run, a line every minute says which are still going.
Scripts in ``ALONE`` need the whole card (timings, a memory pattern) and run one at a time after the pool.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = "tests"
MAX_JOBS = 4
TIMEOUT = 900.0
HEARTBEAT = 60.0
ALONE = ("check_card",)


@dataclass(frozen=True)
class Outcome:
    name: str
    ok: bool
    seconds: float
    verdict: str
    tail: tuple[str, ...]


class Timings:
    """Each script's duration in the last run; it only decides which scripts start first."""

    def __init__(self, path: Path = HERE / ".timings.json") -> None:
        self.path = path
        try:
            self.seconds: dict[str, float] = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            self.seconds = {}

    def slowest_first(self, names: list[str]) -> list[str]:
        return sorted(names, key=lambda n: -self.seconds.get(n, 0.0))

    def record(self, outcomes: list[Outcome]) -> None:
        self.seconds.update({o.name: round(o.seconds, 1) for o in outcomes if o.ok})
        try:
            self.path.write_text(json.dumps(self.seconds, indent=1, sort_keys=True), encoding="utf8")
        except OSError:
            pass  # a read-only checkout only loses the ordering


def failure_lines(stdout: str, stderr: str) -> tuple[str, ...]:
    """What a failed script says about itself: the checks that failed (its summary lists them) and the end of the exception that stopped it.
    Warnings and profiler messages share its stderr and say nothing about the failure."""
    said = [line.strip() for line in stdout.splitlines() if line.strip()]
    marks = [i for i, line in enumerate(said) if line == "FAILED:"]
    failed = said[marks[-1] + 1:][:12] if marks else []
    crash = ("Traceback (most recent call last):" + stderr.rsplit("Traceback (most recent call last):", 1)[1]).strip().splitlines()[-6:] if "Traceback (most" in stderr else []
    return tuple(failed + crash)


def ending(code: int) -> str:
    if code < 0:
        try:
            return signal.Signals(-code).name
        except ValueError:
            return f"signal {-code}"
    return f"exit {code}"


def run_check(name: str, threads: int | None, limit: float, running: dict[str, float]) -> Outcome:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # a killed script must still have said where it was
    if threads is not None:
        env.setdefault("OMP_NUM_THREADS", str(threads))
        env.setdefault("MKL_NUM_THREADS", str(threads))
    started = running[name] = time.perf_counter()
    process = subprocess.Popen([sys.executable, "-m", f"{PACKAGE}.{name}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=HERE.parent, env=env)
    try:
        stdout, stderr = process.communicate(timeout=limit)
        timed_out = False
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        timed_out = True
    finally:
        running.pop(name, None)
    stdout, stderr = stdout or "", stderr or ""
    lines = [line for line in (stdout + stderr).splitlines() if line.strip()]
    spoken = [line for line in stdout.splitlines() if line.strip()]  # stderr is only noise next to the summary
    counted = [line for line in spoken if "passed" in line or "PASSED" in line]
    verdict = (counted or spoken or lines or ["(no output)"])[-1].strip()
    if timed_out:
        verdict = f"TIMED OUT after {limit:.0f}s; its last output is below"
    ok = process.returncode == 0 and not timed_out
    tail = tuple(lines[-12:]) if timed_out else failure_lines(stdout, stderr)
    if not ok and not timed_out and not tail:  # no check failed and nothing was raised: the process itself ended badly, whatever the checks said
        verdict = f"{verdict}, but the process ended with {ending(process.returncode)}"
        tail = tuple(line.strip() for line in stderr.splitlines() if line.strip())[-4:] or tuple(lines[-4:])
    return Outcome(name, ok, time.perf_counter() - started, verdict, tail)


def parse(argv: list[str]) -> tuple[int, float, list[str], list[str]]:
    jobs, limit, wanted, only, args = min(MAX_JOBS, os.cpu_count() or 1), TIMEOUT, [], [], iter(argv)
    taking_only = False
    for arg in args:
        if arg in ("-j", "--jobs"):
            jobs, taking_only = max(1, int(next(args, "1"))), False
        elif arg == "--timeout":
            limit, taking_only = float(next(args, TIMEOUT)), False
        elif arg == "--only":
            taking_only = True
        elif taking_only:
            only.append(arg)
        else:
            wanted.append(arg)
    return jobs, limit, wanted, only


def run_batch(names: list[str], jobs: int, threads: int | None, limit: float, outcomes: list[Outcome]) -> None:
    """Runs ``names`` ``jobs`` at a time and prints each script's line as it ends."""
    running: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run_check, n, threads, limit, running) for n in names}
        while pending:
            done, pending = wait(pending, timeout=HEARTBEAT, return_when=FIRST_COMPLETED)
            if not done:
                now = time.perf_counter()
                print("     ... still running: " + ", ".join(f"{n} {now - t:.0f}s" for n, t in sorted(running.items(), key=lambda kv: kv[1])), flush=True)
            for future in done:
                outcome = future.result()
                outcomes.append(outcome)
                print(f"{'ok  ' if outcome.ok else 'FAIL'} {outcome.name:<28} {outcome.seconds:5.1f}s  {outcome.verdict[:90]}", flush=True)
                if not outcome.ok:
                    print("\n".join(f"       {line}" for line in outcome.tail), flush=True)


def main(argv: list[str]) -> int:
    jobs, limit, wanted, only = parse(argv[1:])
    names = sorted(p.stem for p in HERE.glob("check_*.py") if (not wanted or any(w in p.stem for w in wanted)) and (not only or p.stem in only))
    if not names:
        print("no check script matches", wanted)
        return 2
    timings = Timings()
    pooled = [n for n in timings.slowest_first(names) if n not in ALONE]
    jobs = min(jobs, len(pooled)) or 1
    threads = max(1, (os.cpu_count() or 1) // jobs) if jobs > 1 else None
    outcomes: list[Outcome] = []
    started = time.perf_counter()
    if pooled:
        run_batch(pooled, jobs, threads, limit, outcomes)
    for name in (n for n in names if n in ALONE):
        run_batch([name], 1, None, limit, outcomes)
    timings.record(outcomes)
    failed = [o.name for o in outcomes if not o.ok]
    print(f"\n{len(names) - len(failed)}/{len(names)} scripts passed in {time.perf_counter() - started:.0f}s ({jobs} at a time)"
          + (f"; failed: {', '.join(sorted(failed))}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
