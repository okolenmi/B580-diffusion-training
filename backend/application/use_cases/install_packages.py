"""StartInstall / GetInstall -- the first thing that writes anything.

A full install is a multi-gigabyte download, so the request returns a job at once and the page polls. Jobs live in this
process; one that cannot be found afterwards is reported as unknown rather than as a success -- pip's own writes are durable, so
only the *report* is lost, and re-inspecting the environment answers "is it installed" regardless of any job.

What gets installed is decided here, from the environment itself, never from the request: the request names only the target. The
missing manifest packages are computed by ``InspectEnvironment``; the accelerator build of torch comes from its own index in its own
stage; for an environment that already exists every installed package is pinned so pip can add but not move.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from packaging.utils import canonicalize_name

from ..errors import InstallJobNotFoundError
from ..jobs import Job, Jobs
from ..ports.package_installer import InstallError, InstallRequest, PackageInstaller, create_virtualenv, remove_virtualenv
from ..ports.requirements_manifest import ACCELERATOR_PACKAGES, TORCH_INDEX_URL, torch_requirement
from .inspect_environment import EnvironmentReport, InspectEnvironment

#: One install at a time, whatever it installs into.
_KEY = "install"


class InstallJob(Job):
    """One install and the tail of pip's output."""

    def __init__(self, target_label: str, packages: tuple[str, ...]) -> None:
        super().__init__()
        self.target_label = target_label
        self.packages = packages
        self.log: deque[str] = deque(maxlen=600)
        #: The interpreter the packages went into, for the apply step to store.
        self.target_python: str | None = None

    def line(self, text: str) -> None:
        with self.lock:
            self.log.append(text)

    def details(self) -> dict:
        return {"target_label": self.target_label, "packages": list(self.packages), "log": list(self.log),
                "target_python": self.target_python}


@dataclass(slots=True)
class StartInstall:
    """Begin an install and return its job immediately."""

    installer: PackageInstaller
    inspect: InspectEnvironment
    #: The interpreter that *creates* a new venv: the one running the server, the only one known to work.
    base_python: str = ""
    jobs: Jobs[InstallJob] = field(default_factory=Jobs)

    def execute(self, target: str, venv_dir: str | None = None, torch: str = "tested") -> InstallJob:
        """Queue an install into ``target`` ("new" or "existing" with ``venv_dir``). Returns without waiting for it.

        ``torch`` is only used when the environment has no torch: "tested", "latest" or an exact version.
        """
        try:
            torch_entry = torch_requirement(torch)
        except ValueError as exc:
            raise InstallError(f"{exc}. Nothing was changed.") from exc
        report = self.inspect.for_target(target, venv_dir)
        if report.error:
            raise InstallError(f"{report.error}. Nothing was changed.")
        if report.problems:
            raise InstallError(" ".join(report.problems) + " Nothing was changed.")
        if not report.to_install:
            raise InstallError("every package this project needs is already installed there; there is nothing to install.")

        label = "a new environment in the project folder" if target == "new" else report.venv_dir
        packages = tuple(torch_entry if canonicalize_name(n) in ACCELERATOR_PACKAGES else n for n in report.to_install)
        return self.jobs.start(_KEY, InstallJob(label, packages), partial(self._install, report=report),
                               busy="an install is already running; wait for it to finish")

    def current(self) -> InstallJob | None:
        """The install in flight, else the most recent one: what a reloaded page should resume watching."""
        return self.jobs.latest(_KEY)

    def _install(self, job: InstallJob, *, report: EnvironmentReport) -> None:
        python = report.interpreter
        if report.discards:
            if Path(report.venv_dir) != self.inspect.new_venv_dir:
                raise InstallError("only the project's own virtualenv is ever deleted")
            job.line(f"Deleting {report.venv_dir}")
            remove_virtualenv(Path(report.venv_dir))
        if python is None:
            target = Path(report.venv_dir)
            job.line(f"Creating a virtualenv at {target}")
            python = create_virtualenv(self.base_python or "python3", target)
            job.line(f"Created {python}")
        accelerator = tuple(n for n in job.packages if canonicalize_name(n.split('==')[0]) in ACCELERATOR_PACKAGES)
        rest = tuple(n for n in job.packages if n not in accelerator)
        # The accelerator build first and alone: it is the one package that comes from a different index, and the rest must
        # then see it as already installed instead of replacing it with the CPU/CUDA wheel from PyPI.
        for packages, index in ((accelerator, TORCH_INDEX_URL), (rest, None)):
            if not packages:
                continue
            job.line("")
            job.line(f"== {', '.join(packages)}" + (f"  (from {index})" if index else ""))
            self.installer.install(
                InstallRequest(target_python=python, packages=packages, constraints=report.constraints,
                               index_url=index, target_label=job.target_label),
                on_line=job.line,
            )
        job.target_python = python


@dataclass(slots=True)
class GetInstall:
    jobs: Jobs[InstallJob]

    def execute(self, job_id: str) -> dict:
        job = self.jobs.find(job_id)
        if job is None:
            raise InstallJobNotFoundError(
                f"install job {job_id} is not known to this server. It either never existed or was lost when the server "
                "restarted; inspect the environment again to see what is installed.")
        return job.snapshot()
