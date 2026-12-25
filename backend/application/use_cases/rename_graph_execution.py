"""RenameGraphExecution -- give a run (any status) a name, or clear it. Not part of the lifecycle, so it never races a status change."""

from __future__ import annotations

from ..dto import GraphExecutionSummaryDTO, to_execution_summary_dto
from ..names import EXECUTION_NAME
from ..ports.graph_execution_repository import GraphExecutionRepository


class RenameGraphExecution:
    def __init__(self, executions: GraphExecutionRepository) -> None:
        self._executions = executions

    def execute(self, execution_id: int, name: str | None) -> GraphExecutionSummaryDTO:
        self._executions.rename(execution_id, EXECUTION_NAME.label(name))
        return to_execution_summary_dto(self._executions.require(execution_id))
