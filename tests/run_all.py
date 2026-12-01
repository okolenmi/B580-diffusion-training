"""Runs every ``check_*`` script in this folder, each in its own process, and prints one line per script.

    python -m tests.run_all                  # everything, several at a time
    python -m tests.run_all pipeline         # only scripts whose name contains "pipeline"
    python -m tests.run_all -j 1             # one at a time

Exit status is non-zero when any script fails. ``check_perf`` and the reference equivalences are skipped when their inputs are absent
(they say so themselves). The scripts are independent (each builds its own scratch folders), so they run in a pool; the slowest of the
last run start first, which is what keeps the whole run near its longest script. The timings are kept in ``tests/.timings.json``
(not tracked). Each child gets its share of the cores for torch's own threads, so a pool does not oversubscribe the machine.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = "tests"
MAX_JOBS = 4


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


def run_check(name: str, threads: int | None) -> Outcome:
    env = dict(os.environ)
    if threads is not None:
        env.setdefault("OMP_NUM_THREADS", str(threads))
        env.setdefault("MKL_NUM_THREADS", str(threads))
    started = time.perf_counter()
    done = subprocess.run([sys.executable, "-m", f"{PACKAGE}.{name}"], capture_output=True, text=True, cwd=HERE.parent, env=env)
    lines = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
    spoken = [line for line in done.stdout.splitlines() if line.strip()]  # stderr is only noise next to the summary
    counted = [line for line in spoken if "passed" in line or "PASSED" in line]
    verdict = (counted or spoken or lines or ["(no output)"])[-1].strip()
    return Outcome(name, done.returncode == 0, time.perf_counter() - started, verdict, tuple(lines[-12:]))


def parse(argv: list[str]) -> tuple[int, list[str]]:
    jobs, wanted, args = min(MAX_JOBS, os.cpu_count() or 1), [], iter(argv)
    for arg in args:
        if arg in ("-j", "--jobs"):
            jobs = max(1, int(next(args, "1")))
        else:
            wanted.append(arg)
    return jobs, wanted


def main(argv: list[str]) -> int:
    jobs, wanted = parse(argv[1:])
    names = sorted(p.stem for p in HERE.glob("check_*.py") if not wanted or any(w in p.stem for w in wanted))
    if not names:
        print("no check script matches", wanted)
        return 2
    jobs = min(jobs, len(names))
    threads = max(1, (os.cpu_count() or 1) // jobs) if jobs > 1 else None
    timings = Timings()
    outcomes: list[Outcome] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for outcome in pool.map(lambda n: run_check(n, threads), timings.slowest_first(names)):
            outcomes.append(outcome)
            print(f"{'ok  ' if outcome.ok else 'FAIL'} {outcome.name:<28} {outcome.seconds:5.1f}s  {outcome.verdict[:90]}", flush=True)
            if not outcome.ok:
                print("\n".join(f"       {line}" for line in outcome.tail), flush=True)
    timings.record(outcomes)
    failed = [o.name for o in outcomes if not o.ok]
    print(f"\n{len(names) - len(failed)}/{len(names)} scripts passed in {time.perf_counter() - started:.0f}s ({jobs} at a time)"
          + (f"; failed: {', '.join(sorted(failed))}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
