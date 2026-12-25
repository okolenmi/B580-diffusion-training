"""Names people give to what the server keeps. Surrounding space never counts; how a bad name is answered depends on whether one is required."""

from __future__ import annotations

from dataclasses import dataclass

from .errors import InvalidQueryError
from .limits import MAX_APP_NAME, MAX_EXECUTION_NAME, MAX_GRAPH_NAME


@dataclass(frozen=True, slots=True)
class NameRule:
    """What one kind of name may be: ``what`` it is called in messages and the most characters it holds."""

    what: str
    limit: int

    def require(self, raw: str) -> str:
        """The name something is saved and found under: ``invalid_query`` when it is blank or too long, never silently cut."""
        name = raw.strip()
        if not name:
            raise InvalidQueryError(f"{self.what} must not be empty")
        if len(name) > self.limit:
            raise InvalidQueryError(f"{self.what} must be at most {self.limit} characters, got {len(name)}")
        return name

    def label(self, raw: str | None) -> str | None:
        """A name nothing depends on: cut to the limit, and blank means none."""
        return (raw or "").strip()[: self.limit] or None


GRAPH_NAME = NameRule("graph name", MAX_GRAPH_NAME)
APP_NAME = NameRule("app name", MAX_APP_NAME)
EXECUTION_NAME = NameRule("run name", MAX_EXECUTION_NAME)
