"""The bootstrap: stdlib-only, no-op when it should be, and honest when not.

`backend/first_run.py` has one property that everything else follows from:
**it must run on the machine where the server cannot start.** So the first
thing checked here is that it imports nothing outside the standard library
and nothing from this project that imports a third-party package. That is
the failure mode that would make it useless exactly when it is needed, and
it is invisible to every other kind of test.

The rest is the behaviour a user sees, on the paths that are reachable
without uninstalling anything from the developer's venv: the no-op, the
"what is missing" report, the URL, the re-exec command, and the refusal to
guess when an install fails.

The full install path is exercised by `scripts/test_bootstrap_install.sh`,
which runs it in a throwaway venv with no site-packages -- because doing it
here would mean deleting fastapi from the venv this test suite is running
in.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import first_run as bootstrap
from backend.tests.support import check, finish

HERE = Path(__file__).resolve().parent


# ==========================================================================
# Section A: the constraint everything else follows from
# ==========================================================================
print("-- stdlib only, or it cannot run where it is needed --")

tree = ast.parse((HERE.parent / "first_run.py").read_text(encoding="utf-8"))
imported: set[str] = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        imported.update(alias.name.split(".")[0] for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        imported.add(node.module.split(".")[0])

third_party = sorted(
    name for name in imported
    if name not in sys.stdlib_module_names
    # A relative import (`from .x import y`) has level > 0 and is not
    # collected above; `backend` itself is this package.
    and name not in {"backend", "__future__"}
)
check(not third_party,
      f"every import is stdlib -- a fastapi import here would break the "
      f"one machine this exists for (found {third_party})")

check(all(
    name in sys.stdlib_module_names or name == "__future__"
    for name in {n.split(".")[0] for n in imported if not n.startswith("_")}
), "and nothing sneaks in through a dotted name")

declared = tuple(sorted(
    line.split("#")[0].strip()
    for line in (HERE.parent.parent / "requirements.txt").read_text(
        encoding="utf-8").splitlines()
    if line.split("#")[0].strip() and not line.startswith("-")
))
check(bootstrap.SERVER_PACKAGES == declared,
      f"the list is read from requirements.txt, not copied "
      f"({bootstrap.SERVER_PACKAGES} vs {declared})")
check("packaging" in bootstrap.SERVER_PACKAGES,
      f"packaging is named: the ComfyUI conflict check compares versions, "
      f"and PEP 440 is not worth hand-rolling ({bootstrap.SERVER_PACKAGES})")

check(not any("torch" in p for p in bootstrap.SERVER_PACKAGES),
      "and torch is not in it: the training stack is a multi-gigabyte, "
      "device-specific decision that belongs to the wizard "
      "(design doc 12 §5)")

# python-multipart is imported as `multipart`, and a check that got this
# wrong would report a package as missing on a machine that has it.
check(bootstrap.IMPORT_NAMES.get("python-multipart") == "multipart",
      f"python-multipart maps to the module it actually imports as "
      f"({bootstrap.IMPORT_NAMES})")

missing = bootstrap.server_package_problems()
check(not missing,
      f"on this machine nothing is missing, which is why the no-op path "
      f"below is the one under test (got {missing})")
check(bootstrap.import_failure(sys.executable) is None, "and this interpreter can run the server")
check(bootstrap.import_failure("/nonexistent/python") is not None, "while one that does not start is refused with the reason")

# ==========================================================================
# Section B: the no-op
# ==========================================================================
print("\n-- nothing to do, when nothing is missing --")

result = subprocess.run(
    [sys.executable, "-m", "backend.first_run", "--port", "8799"],
    capture_output=True, text=True, timeout=120,
    cwd=str(HERE.parent.parent),
)
check(result.returncode == 0,
      f"exits 0 when the packages are present (got {result.returncode})")
check(result.stdout.strip() == "" and result.stderr.strip() == "",
      f"and says nothing at all -- a bootstrap that reports on every start "
      f"is noise about a problem that does not exist (got "
      f"{result.stdout.strip()[:80]!r})")

# ==========================================================================
# Section C: reporting what is missing
# ==========================================================================
print("\n-- what is missing, and why --")

# A package that is genuinely absent, against the real reporting path.
reasons = bootstrap.server_package_problems(("definitely_not_installed_xyzzy",))
check(list(reasons) == ["definitely_not_installed_xyzzy"] and "not installed" in reasons["definitely_not_installed_xyzzy"],
      f"an absent package is reported as absent ({reasons})")
check(bootstrap.server_package_problems(("fastapi",)) == {}, "a package that imports fine is not reported")

# ==========================================================================
# Section D: the URL
# ==========================================================================
print("\n-- the link it prints --")

check(bootstrap.server_url(8766, "0.0.0.0") == "http://localhost:8766/setup",
      f"a wildcard bind still gets a link a browser can open "
      f"({bootstrap.server_url(8766, '0.0.0.0')})")
check(bootstrap.server_url(9000, "127.0.0.1") == "http://127.0.0.1:9000/setup",
      f"a specific host is used as given "
      f"({bootstrap.server_url(9000, '127.0.0.1')})")
check(bootstrap.server_url(8766, "::1") == "http://[::1]:8766/setup",
      f"an IPv6 literal is bracketed, or the link is malformed "
      f"({bootstrap.server_url(8766, '::1')})")

# ==========================================================================
# Section E: the hand-off
# ==========================================================================
print("\n-- what it re-execs --")

argv = bootstrap.next_argv(["--port", "9000"])
check(argv[0].endswith("run_server_linux.sh") and Path(argv[0]).exists(),
      f"it re-execs run_server_linux.sh, so .env and argument precedence are "
      f"applied once and in one place ({argv[0]})")
check(argv[1:] == ["--port", "9000"],
      f"and passes the user's own arguments through untouched ({argv[1:]})")

# The bug this file previously missed. `next_argv` above was always right;
# what was wrong was what got handed to it. `--port` is *known* to this
# module, so `parse_known_args` consumed it and the re-exec was left with
# an empty remainder -- the server bound the default 8766 while the printed
# link said 8799. Testing next_argv alone would have stayed green through
# that, so the assertion has to be on what main() forwards.
seen: list[list[str]] = []


def _record(_python, _host, _port, forwarded):
    seen.append(list(forwarded))
    raise bootstrap.BootstrapError("stop here, this test only records")


def main_with_a_package_missing(argv: list[str] | None, sys_argv: list[str] | None = None) -> int:
    """``main(argv)`` as on a machine without fastapi, recording what it would forward instead of installing."""
    seen.clear()
    saved = bootstrap.bootstrap, bootstrap.server_package_problems, sys.argv
    bootstrap.bootstrap = _record  # type: ignore[assignment]
    bootstrap.server_package_problems = lambda: {"fastapi": "not installed"}  # type: ignore[assignment]
    sys.argv = sys_argv or sys.argv
    try:
        return bootstrap.main(argv)
    finally:
        bootstrap.bootstrap, bootstrap.server_package_problems, sys.argv = saved


main_with_a_package_missing(["--port", "9000", "--host", "127.0.0.1", "--extra", "x"])
check(bool(seen) and seen[0] == ["--port", "9000", "--host", "127.0.0.1", "--extra", "x"],
      f"--port and --host are forwarded even though this module parses them, "
      f"so the server binds the port the link names (got {seen[0] if seen else 'nothing forwarded'})")

# ``__main__`` calls main() with no argument, which a list passed in cannot cover.
main_with_a_package_missing(None, ["backend.first_run", "--port", "8799"])
check(bool(seen) and seen[0] == ["--port", "8799"],
      f"main() with no argv forwards sys.argv's (got {seen[0] if seen else 'nothing forwarded'})")

code = main_with_a_package_missing(["--check", "--port", "9000"])
check(code == 1 and not seen,
      f"--check reports and stops without installing or restarting (exit {code}, forwarded {seen})")

saved_port = os.environ.get("BACKEND_PORT")
try:
    os.environ["BACKEND_PORT"] = "9100"
    check(bootstrap.environment_port() == 9100, "the link names BACKEND_PORT, the port the server will bind")
    os.environ["BACKEND_PORT"] = "nine"
    check(bootstrap.environment_port() == 8766, "and the default when that variable is not a port")
finally:
    os.environ.pop("BACKEND_PORT") if saved_port is None else os.environ.__setitem__("BACKEND_PORT", saved_port)

# The temporary venv is disposable by construction, not by a cleanup path.
location = bootstrap.venv_dir()
check(str(location).startswith(tempfile.gettempdir()),
      f"the venv goes under the system temp directory, so it cannot end up "
      f"in a git status ({location})")
check(location.name.startswith("distillation-bootstrap-"),
      f"and is named so a crashed one is identifiable ({location.name})")
check(str(os.getpid()) in location.name,
      f"carrying the pid, so two bootstraps cannot collide ({location.name}, pid {os.getpid()})")

# ==========================================================================
# Section F: failing without guessing
# ==========================================================================
print("\n-- a failed install stops, and changes nothing --")

# A pip that cannot run is the realistic failure, and the one where a
# bootstrap is most tempted to try something else.
#
# The stub raises what subprocess.run raises for a missing executable.
saved_run = subprocess.run


def _missing_binary(*_a, **_k):
    raise FileNotFoundError(2, "No such file or directory")


subprocess.run = _missing_binary  # type: ignore[assignment]
try:
    bootstrap.install_packages(Path("/nonexistent/python"), ["fastapi"])
    refused = False
    detail = ""
except bootstrap.BootstrapError as exc:
    refused = True
    detail = str(exc)
finally:
    subprocess.run = saved_run  # type: ignore[assignment]

check(refused,
      f"an interpreter with no pip is refused with a sentence, not a "
      f"traceback ({detail[:70]})")
check("ensurepip" in detail or "by hand" in detail,
      f"and the sentence says what to do about it ({detail[:90]})")

# The refusal must not have invented an alternative target.
check("venv" not in detail.lower() or "temporary" not in detail.lower(),
      "and it did not quietly install somewhere else instead")

# On Windows the restart goes through run_server_windows.bat: a .sh cannot be started there.
_real_os = bootstrap.os
bootstrap.os = types.SimpleNamespace(name="nt", environ=os.environ)  # type: ignore[assignment]
try:
    windows_argv = bootstrap.next_argv(["--port", "9000"])
finally:
    bootstrap.os = _real_os  # type: ignore[assignment]
check(Path(windows_argv[0]).name == "run_server_windows.bat" and windows_argv[1:] == ["--port", "9000"],
      f"on Windows the restart is run_server_windows.bat with the same arguments ({windows_argv})")
check((HERE.parents[1] / "run_server_windows.bat").is_file(), "run_server_windows.bat exists beside run_server_linux.sh")

finish()