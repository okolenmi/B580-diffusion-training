"""First run: install the server's own packages when they are missing, then start it.

**Standard library only.** This runs on the machine where the server cannot start, so it may not import anything that imports a
third-party package; ``backend/tests/test_bootstrap.py`` checks that by parsing this file's imports.

In order: use the environment the setup page stored, if the server is not already in it; return silently when every package imports
(``--check`` reports and stops here); otherwise create a temporary virtualenv under the system temp directory, install
``requirements.txt`` into it, print the setup link and start the launcher again from that environment.

The temporary environment cannot break anything the person already has, and is not where the project ends up: the setup page moves
the server into an environment the person chooses, where the training stack is installed. When an install fails this says why and
stops. It does not try another index or continue with part of the packages.
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from .application.ports.requirements_manifest import IMPORT_NAMES
from .defaults import DEFAULT_PORT, PROJECT_ROOT, database_path, parse_port
from .python_floor import MIN_PYTHON

def _server_packages() -> tuple[str, ...]:
    text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    names = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            names.append(line)
    return tuple(sorted(names))


#: What the *server* imports, read from ``requirements.txt``. Not the training stack: torch and the accelerator are a large,
#: device-specific choice that belongs to the setup page.
SERVER_PACKAGES: tuple[str, ...] = _server_packages()

#: Exit code distinguishing "could not bootstrap" from the server's own, so
#: run_server_linux.sh can say something better than a traceback.
EXIT_BOOTSTRAP_FAILED = 78  # EX_CONFIG, the closest portable choice


class BootstrapError(Exception):
    """Something the user needs to be told, in one sentence."""


# --------------------------------------------------------------------------
# what is missing
# --------------------------------------------------------------------------


def server_package_problems(packages: tuple[str, ...] = SERVER_PACKAGES) -> dict[str, str]:
    """Which of ``packages`` cannot be imported here, and why. Empty means there is nothing to do.

    By importing, because that is what the server does: metadata would be satisfied by a distribution whose import then fails. Absent
    and installed-but-broken read differently, since they are fixed differently.
    """
    problems = {}
    for distribution in packages:
        module = IMPORT_NAMES.get(distribution, distribution)
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as exc:
            problems[distribution] = (f"not installed ({exc})" if exc.name == module.split(".")[0]
                                      else f"installed, but it needs a module that is not ({exc})")
        except Exception as exc:  # noqa: BLE001 -- a broken install is a missing one
            problems[distribution] = f"installed, but importing it raises {type(exc).__name__}: {exc}"
    return problems


def import_failure(interpreter: str) -> str | None:
    """Why ``interpreter`` cannot run the server (too old, or a package it needs does not import); ``None`` when it can."""
    imports = ", ".join(IMPORT_NAMES.get(name, name) for name in SERVER_PACKAGES)
    script = f"import sys; assert sys.version_info >= {MIN_PYTHON!r}, 'this Python is too old'; import {imports}"
    try:
        done = subprocess.run([interpreter, "-I", "-c", script], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    if done.returncode == 0:
        return None
    lines = done.stderr.strip().splitlines()
    return lines[-1] if lines else f"exit code {done.returncode}"


# --------------------------------------------------------------------------
# the temporary venv
# --------------------------------------------------------------------------


def venv_dir() -> Path:
    """Where the temporary venv goes: disposable, so outside the project, and named with the pid so two cannot collide."""
    return Path(tempfile.gettempdir()) / f"distillation-bootstrap-{os.getpid()}"


def create_venv(target: Path, python: str) -> Path:
    """Create the venv (with pip, which ships with CPython) and return its interpreter."""
    try:
        subprocess.run(
            [python, "-m", "venv", str(target)],
            check=True, capture_output=True, text=True, timeout=300,
        )
    except subprocess.TimeoutExpired as exc:
        raise BootstrapError(
            f"creating the temporary environment timed out after 300s "
            f"({python} -m venv). Is the disk full, or is "
            f"{tempfile.gettempdir()} not writable?"
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip().splitlines()
        if "ensurepip is not available" in (exc.stderr or ""):
            raise BootstrapError(
                f"{python} cannot create environments because its venv support is not installed. "
                f"On Debian and Ubuntu: sudo apt install python3-venv"
            ) from exc
        raise BootstrapError(
            f"could not create a temporary environment with "
            f"{python} -m venv"
            + (f":\n    {detail[-1]}" if detail else f" (exit {exc.returncode})")
        ) from exc

    interpreter = target / ("Scripts" if os.name == "nt" else "bin") / "python"
    if not interpreter.exists():
        raise BootstrapError(
            f"the temporary environment was created but has no interpreter at "
            f"{interpreter}"
        )
    return interpreter


def install_packages(interpreter: Path, packages: list[str]) -> None:
    """Install into the temporary venv. pip's output is not captured, so a person watching sees where a slow install stands."""
    command = [
        str(interpreter), "-m", "pip", "install",
        "--disable-pip-version-check",
        *packages,
    ]
    print(f"  $ {' '.join(command)}", flush=True)
    try:
        result = subprocess.run(command, timeout=1800)
    except subprocess.TimeoutExpired as exc:
        raise BootstrapError(
            "the install did not finish within 30 minutes. If this machine "
            "is behind a proxy, pip needs its index configured; the output "
            "above is where it stopped."
        ) from exc
    except FileNotFoundError as exc:
        raise BootstrapError(
            f"could not run {interpreter} -m pip: {exc}. The interpreter "
            f"exists but pip does not -- create the environment with "
            f"ensurepip, or install {', '.join(packages)} by hand."
        ) from exc
    if result.returncode != 0:
        raise BootstrapError(
            f"pip exited {result.returncode}. Its output above is the reason; "
            f"the packages are {', '.join(packages)}."
        )


# --------------------------------------------------------------------------
# telling the user, and handing off
# --------------------------------------------------------------------------


def environment_port() -> int:
    """The port the server takes without ``--port``: ``BACKEND_PORT`` when it is usable."""
    try:
        return parse_port(os.environ.get("BACKEND_PORT", ""))
    except ValueError:
        return DEFAULT_PORT


def server_url(port: int, host: str) -> str:
    """The setup link. A wildcard bind address is not something a browser can open, so it reads ``localhost``."""
    shown = "localhost" if host in ("0.0.0.0", "::", "") else host
    if ":" in shown and not shown.startswith("["):
        shown = f"[{shown}]"
    return f"http://{shown}:{port}/setup"


#: Set to anything to keep a browser from being opened (scripts, tests). An environment variable survives the restart.
NO_BROWSER_ENV = "DISTILLATION_NO_BROWSER"


def browser_suppressed() -> bool:
    return bool(os.environ.get(NO_BROWSER_ENV))


def open_browser(url: str) -> bool:
    """Try to open a browser and say whether that seemed to work. Never fatal: the link is printed anyway."""
    if browser_suppressed():
        return False
    try:
        return bool(webbrowser.open(url))
    except Exception:  # noqa: BLE001 -- never fatal, the link is printed
        return False


#: How long the detached opener waits for the server before giving up (the printed link still works).
OPEN_WAIT_SECONDS = 180.0


def wait_until_serving(url: str, timeout: float = OPEN_WAIT_SECONDS, interval: float = 0.5,
                       sleep=time.sleep, clock=time.monotonic) -> bool:
    """Poll ``url`` until the server answers (any HTTP status counts: it is accepting requests), or ``timeout`` passes.

    The server needs seconds between the restart and its first accepted connection (imports, the catalog), and a
    browser sent to the port earlier shows "unable to connect" until the person reloads."""
    deadline = clock() + timeout
    while True:
        try:
            urllib.request.urlopen(url, timeout=3).close()
            return True
        except urllib.error.HTTPError:
            return True
        except (urllib.error.URLError, OSError):
            pass
        if clock() >= deadline:
            return False
        sleep(interval)


def open_when_serving(url: str) -> bool:
    """Open the browser once the server answers. Runs in a detached process, because the restart replaces the one that asked."""
    return wait_until_serving(url) and open_browser(url)


def start_browser_opener(url: str) -> None:
    """Detach a helper that opens ``url`` when the server is up; the restart that follows does not take it down."""
    subprocess.Popen(
        [sys.executable, "-m", "backend.first_run", "--open-when-serving", url],
        cwd=PROJECT_ROOT, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def next_argv(argv: list[str]) -> list[str]:
    """The launcher command to restart with.

    The launcher script, not ``backend.cli``, so ``.env`` and the interpreter order are applied in one place. ``argv`` is the whole
    original argument list: forwarding only what this module does not parse would drop ``--host`` and ``--port``.
    """
    script = "run_server_windows.bat" if os.name == "nt" else "run_server_linux.sh"
    return [str(PROJECT_ROOT / script), *argv]


def bootstrap(python: str, host: str, port: int, argv: list[str]) -> None:
    """Install what is missing into a temporary venv, then re-exec."""
    target = venv_dir()
    url = server_url(port, host)

    print()
    print("  This project's server needs packages that are not here.")
    print("  Installing them into a temporary environment now.")
    print(f"    {target}")
    print()

    started = time.monotonic()
    interpreter = create_venv(target, python)
    install_packages(interpreter, list(SERVER_PACKAGES))
    elapsed = time.monotonic() - started

    # pip can exit 0 having installed something unusable, and the next thing that happens is a server start.
    failure = import_failure(str(interpreter))
    if failure:
        raise BootstrapError(f"the packages installed but the server still cannot import them:\n    {failure}")

    print()
    print(f"  Done in {elapsed:.0f}s. Starting the server.")
    print()
    print(f"    Open this to finish setting up:  {url}")
    if browser_suppressed():
        print(f"    (no browser opened: {NO_BROWSER_ENV} is set)")
    else:
        # The server is not listening yet: it is restarted below and needs a few seconds. The browser opens when it answers.
        try:
            start_browser_opener(url)
            print("    (the browser opens by itself once the server is ready)")
        except OSError:
            print("    (could not open a browser automatically -- use the link above)")
    print()

    # VENV_PYTHON carries this environment to the server and to the processes it spawns.
    try:
        relaunch(str(interpreter), argv)
    except OSError as exc:
        raise BootstrapError(
            f"could not restart run_server_linux.sh ({exc}). The packages are "
            f"installed and working -- start the server yourself with:\n"
            f"    VENV_PYTHON={interpreter} ./run_server_linux.sh"
        ) from exc


def relaunch(interpreter: str, argv: list[str], *, wait: bool = True) -> None:
    """Start the launcher again with ``VENV_PYTHON`` set, replacing this process.

    ``wait`` is for a caller that is the launcher's own child: on Windows ``os.exec*`` cannot run a .bat, so the new server is a
    child this process waits for. A running server passes ``wait=False``: it starts the replacement and exits.
    """
    command = next_argv(argv)
    # `os.execve` replaces this process without flushing, so everything printed so far is lost when stdout is a pipe or a log.
    sys.stdout.flush()
    sys.stderr.flush()
    env = dict(os.environ, VENV_PYTHON=interpreter)
    if os.name == "nt":
        if wait:
            raise SystemExit(subprocess.call(command, env=env))
        subprocess.Popen(command, env=env)
        os._exit(0)
    os.execve(command[0], command, env)


def same_environment(first: str, second: str) -> bool:
    """Whether two interpreter paths belong to one virtualenv. Not ``resolve()``: a venv's python is a link to the base one."""
    def root(path: str) -> Path:
        return Path(os.path.abspath(path)).parent.parent

    return root(first) == root(second)


def stored_interpreter() -> str | None:
    """The interpreter the setup page stored, read without the server's own code: this module runs before its packages exist."""
    import sqlite3

    database = database_path(os.environ)
    if not database.is_file():
        return None
    try:
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=5) as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'venv_python'").fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row and row[0] and Path(row[0]).is_file() else None


def preferred_interpreter() -> str | None:
    """The environment this server should run in when it is not already: the stored choice, unless ``VENV_PYTHON`` says otherwise.

    None when nothing better is chosen, the choice is already the running one, or it cannot run the server.
    """
    if os.environ.get("VENV_PYTHON"):
        return None
    stored = stored_interpreter()
    if stored is None or same_environment(stored, sys.executable) or import_failure(stored) is not None:
        return None
    return stored


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.first_run",
        description="Install the server's own dependencies, then start it.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=environment_port())
    parser.add_argument("--open-when-serving", metavar="URL", help=argparse.SUPPRESS)
    parser.add_argument(
        "--check", action="store_true",
        help="report which packages are missing and exit; install nothing",
    )
    # ``argv`` is kept because it is forwarded unchanged on restart (see ``next_argv``).
    argv = list(sys.argv[1:] if argv is None else argv)
    args, _unrecognised = parser.parse_known_args(argv)

    if args.open_when_serving:
        return 0 if open_when_serving(args.open_when_serving) else 1

    chosen = preferred_interpreter()
    if chosen is not None and not args.check:
        relaunch(chosen, argv)

    problems = server_package_problems()
    if not problems:
        # Silent: the launcher calls this on every start.
        return 0

    print()
    print("  Missing server dependencies:")
    for distribution, reason in problems.items():
        print(f"    {distribution}: {reason}")
    print()

    if args.check:
        # A yes/no answer, not a configuration error; the launcher stops on it.
        return 1

    try:
        bootstrap(sys.executable, args.host, args.port, argv)
    except BootstrapError as exc:
        print()
        print(f"  Could not install them: {exc}")
        print()
        print("  Nothing was changed. Once they are available, start the")
        print("  server again with ./run_server_linux.sh")
        return EXIT_BOOTSTRAP_FAILED
    except KeyboardInterrupt:
        print("\n  Cancelled. Nothing was changed.")
        return 130
    return 0  # unreachable: bootstrap() execs or raises


if __name__ == "__main__":
    sys.exit(main())