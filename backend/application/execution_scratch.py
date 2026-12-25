"""The server's scratch folder: the files a run leaves there, what each is called and which run a file belongs to.

``execution_<id>`` plus ``.graph.json`` (what the child is told to run), ``.events.jsonl`` (what it says while running),
``.log`` (what its process printed) and ``.commands/`` (what a page asks of it). The child is handed these paths; it never
builds them.
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_GRAPH, _EVENTS, _LOG, _COMMANDS = ".graph.json", ".events.jsonl", ".log", ".commands"
#: Anchored, so a file whose name only looks nearly like one of these is nobody's here.
_NAME = re.compile(rf"^execution_(\d+)({'|'.join(map(re.escape, (_GRAPH, _EVENTS, _LOG, _COMMANDS)))})$")


@dataclass(frozen=True, slots=True)
class Removed:
    files: int = 0
    bytes: int = 0


class ExecutionScratch:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def graph(self, execution_id: int) -> Path:
        return self._path(execution_id, _GRAPH)

    def events(self, execution_id: int) -> Path:
        return self._path(execution_id, _EVENTS)

    def log(self, execution_id: int) -> Path:
        return self._path(execution_id, _LOG)

    def commands(self, execution_id: int) -> Path:
        return self._path(execution_id, _COMMANDS)

    def _path(self, execution_id: int, suffix: str) -> Path:
        return self.folder / f"execution_{int(execution_id)}{suffix}"

    def runs(self) -> dict[int, list[Path]]:
        """What is there of ours, by run. The folder may hold other things; none of them is listed."""
        grouped: dict[int, list[Path]] = {}
        if not self.folder.is_dir():
            return grouped
        for path in sorted(self.folder.iterdir()):
            match = _NAME.match(path.name)
            if match is not None and (path.is_dir() if match[2] == _COMMANDS else path.is_file()):
                grouped.setdefault(int(match[1]), []).append(path)
        return grouped

    def remove(self, paths: list[Path]) -> Removed:
        """Delete these. One that has already gone is not counted; one that cannot be removed does not strand the rest."""
        files = freed = 0
        for path in paths:
            try:
                size = path.stat().st_size
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                logger.warning("could not remove execution scratch %s", path, exc_info=True)
                continue
            files += 1
            freed += size
        return Removed(files, freed)

    def log_tail(self, execution_id: int, max_bytes: int) -> str | None:
        """The last ``max_bytes`` of the run's log as text, from the first whole line; None when there is no log to read."""
        path = self.log(execution_id)
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                if size > max_bytes:
                    handle.seek(size - max_bytes)
                raw = handle.read()
        except OSError:
            return None
        # A dying process can leave half a character; reading its log must not be the thing that fails.
        text = raw.decode("utf-8", errors="replace")
        return text if size <= max_bytes else "[earlier output left out]\n" + text.split("\n", 1)[-1]
