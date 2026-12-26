"""WorkerJob -- what one run asks of a worker process, whether it arrives on the command line or in a standby worker's inbox."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ...application.ports.graph_task_gateway import GraphTaskLaunch


@dataclass(frozen=True)
class WorkerJob:
    execution: int
    graph: str
    events: str
    log: str | None = None
    commands: str | None = None
    memory_budget_mb: float | None = None
    memory_grant_mb: float | None = None
    memory_adaptive: bool = False
    vram_min_mb: float = 0.0
    ram_max_mb: float | None = None

    @classmethod
    def from_launch(cls, launch: GraphTaskLaunch) -> WorkerJob:
        return cls(
            execution=int(launch.execution_id), graph=str(launch.graph_path), events=str(launch.event_path), log=str(launch.log_path),
            commands=None if launch.command_dir is None else str(launch.command_dir), memory_budget_mb=launch.memory_budget_mb,
            memory_grant_mb=launch.memory_grant_mb, memory_adaptive=launch.memory_adaptive, vram_min_mb=launch.vram_min_mb,
            ram_max_mb=launch.ram_max_mb,
        )

    @classmethod
    def from_args(cls, args) -> WorkerJob:
        return cls(
            execution=args.execution, graph=args.graph, events=args.events, commands=args.commands, memory_budget_mb=args.memory_budget_mb,
            memory_grant_mb=args.memory_grant_mb, memory_adaptive=args.memory_adaptive, vram_min_mb=args.vram_min_mb, ram_max_mb=args.ram_max_mb,
        )

    @classmethod
    def from_file(cls, path: Path) -> WorkerJob:
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def to_json(self) -> str:
        return json.dumps(asdict(self))
