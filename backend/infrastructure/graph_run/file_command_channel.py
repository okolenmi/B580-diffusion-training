"""FileCommandChannel -- the server side of the command inbox: one folder per run next to its event file."""

from __future__ import annotations

from ...application.execution_scratch import ExecutionScratch
from ...application.ports.command_channel import CommandChannel
from ..graph_worker.command_inbox import CommandOutbox


class FileCommandChannel(CommandChannel):
    def __init__(self, scratch: ExecutionScratch) -> None:
        self._scratch = scratch

    def submit(self, execution_id: int, node: str, action: str) -> str:
        return CommandOutbox(self._scratch.commands(execution_id)).submit(node, action)
