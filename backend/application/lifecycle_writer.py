"""The one way a run's row changes: write it, and announce it only if the write won.

Stop requests, the watcher and the startup sweep race to end the same run. Every status change is a compare-and-swap on the
status the writer read; a writer that lost changes nothing and publishes nothing, so the event stream never shows a state the
database does not hold.
"""

from __future__ import annotations

from .event_publisher import EventPublisher
from .ports.clock import Clock
from .ports.graph_execution_repository import GraphExecutionRepository
from ..domain.entities.graph_execution import GraphExecution
from ..domain.value_objects import GraphStatus


class ExecutionLifecycleWriter:
    def __init__(self, *, repository: GraphExecutionRepository, events: EventPublisher, clock: Clock) -> None:
        self._repository = repository
        self._events = events
        self._clock = clock

    def insert(self, execution: GraphExecution) -> GraphExecution:
        """Persist a new run and announce it. Nothing to race: the repository binds the id the events carry."""
        stored = self._repository.add(execution)
        self._events.publish(stored)
        return stored

    def commit(self, execution: GraphExecution, *, expected: GraphStatus) -> bool:
        """Write the row if it still reads ``expected``, then publish what it decided."""
        if not self._repository.update_if_status(execution, expected=expected):
            return False
        self._events.publish(execution)
        return True

    def fail_if_unfinished(self, execution: GraphExecution, *, error: str) -> bool:
        """Fail a run that cannot still be going, with the caller's account of why; False if it had already ended."""
        if execution.status.is_terminal:
            return False
        expected = execution.status
        execution.mark_failed(at=self._clock.now(), error=error)
        return self.commit(execution, expected=expected)

    def finalise_from_record(self, execution: GraphExecution, *, error: str | None, results: tuple) -> bool:
        """End a run nobody watched by what it recorded itself: its verdict, and the node results only the row can now keep."""
        if execution.status.is_terminal:
            return False
        expected = execution.status
        now = self._clock.now()
        for result in results:
            execution.record_result(result, at=now)
        if error is None:
            execution.mark_finished(at=now)
        else:
            execution.mark_failed(at=now, error=error)
        return self.commit(execution, expected=expected)
