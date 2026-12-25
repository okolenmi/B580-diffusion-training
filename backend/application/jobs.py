"""Work the server goes on with after it has answered the request: one at a time per key, watched by polling, gone after a restart."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable

from .errors import ApplicationError, JobAlreadyRunningError

logger = logging.getLogger(__name__)

RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"


class Job(ABC):
    """One piece of background work and what it has to show.

    Request threads read it while its worker writes it, so whatever a reader could see half-written is changed under ``lock``.
    """

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.state = RUNNING
        self.error: str | None = None
        self.started = time.time()
        self.lock = threading.Lock()

    @abstractmethod
    def details(self) -> dict:
        """What this kind of work shows beside its state, as copies. Called with ``lock`` held."""
        raise NotImplementedError

    def snapshot(self) -> dict:
        with self.lock:
            return {"id": self.id, "state": self.state, "error": self.error, "started": self.started,
                    "terminal": self.state != RUNNING, **self.details()}

    def finish(self, error: str | None = None) -> None:
        with self.lock:
            self.state = SUCCEEDED if error is None else FAILED
            self.error = error


class Jobs[J: Job]:
    """The jobs of one kind, newest first under each key."""

    def __init__(self, kept: int = 10) -> None:
        self._kept = kept
        self._lock = threading.Lock()
        self._by_key: dict[str, list[J]] = {}

    def start(self, key: str, job: J, work: Callable[[J], None], *, busy: str) -> J:
        """Run ``work(job)`` in a thread of its own; ``job_already_running`` (saying ``busy``) while the key's last job runs.

        The job ends ``succeeded`` when ``work`` returns and ``failed`` with what it raised otherwise.
        """
        with self._lock:
            jobs = self._by_key.setdefault(key, [])
            if jobs and jobs[0].state == RUNNING:
                raise JobAlreadyRunningError(busy)
            jobs.insert(0, job)
            del jobs[self._kept:]
        threading.Thread(target=self._run, args=(job, work), name=f"job-{job.id}", daemon=True).start()
        return job

    def of(self, key: str) -> list[J]:
        with self._lock:
            return list(self._by_key.get(key, ()))

    def latest(self, key: str) -> J | None:
        return next(iter(self.of(key)), None)

    def running(self, key: str) -> bool:
        latest = self.latest(key)
        return latest is not None and latest.state == RUNNING

    def find(self, job_id: str) -> J | None:
        with self._lock:
            return next((job for jobs in self._by_key.values() for job in jobs if job.id == job_id), None)

    @staticmethod
    def _run(job: J, work: Callable[[J], None]) -> None:
        try:
            work(job)
        except ApplicationError as exc:  # a refusal with its own message
            job.finish(str(exc))
        except Exception as exc:  # noqa: BLE001 -- a job must always finish, or the page polls a spinner for ever
            logger.exception("job %s failed unexpectedly", job.id)
            job.finish(f"{type(exc).__name__}: {exc}")
        else:
            job.finish()
