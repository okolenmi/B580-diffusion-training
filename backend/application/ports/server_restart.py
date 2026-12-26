"""Moving the running server into the environment the user chose.

The server first runs in a small temporary environment that has only the packages of ``requirements.txt``. The node library imports torch, so a
server left there sees almost no nodes. Once setup has chosen an environment, the server restarts into it; the same rule applies at
every later start through the launcher.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class ServerRestarter(ABC):
    @abstractmethod
    def running_in(self, interpreter: str) -> bool:
        """Whether this server already runs under ``interpreter``."""

    @abstractmethod
    def cannot_serve(self, interpreter: str) -> str | None:
        """Why ``interpreter`` cannot run the server (a restart into it would end the session); ``None`` when it can."""

    @abstractmethod
    def restart_into(self, interpreter: str) -> None:
        """Replace this process with the server running under ``interpreter``, shortly after the current response is sent."""
