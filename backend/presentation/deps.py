"""FastAPI dependencies: how handlers reach the wired use cases.

The one sanctioned way for a handler to obtain collaborators; handlers never construct repositories, buses or connections.
"""

from __future__ import annotations

from fastapi import Depends, Request

from ..application.errors import AppsUnavailableError, JournalUnavailableError
from ..application.services import ApplicationServices, AppServices, JournalServices


def get_services(request: Request) -> ApplicationServices:
    """The services aggregate ``create_app`` stored."""
    return request.app.state.services


def get_apps(services: ApplicationServices = Depends(get_services)) -> AppServices:
    if services.apps is None:
        raise AppsUnavailableError("this server was started without app support")
    return services.apps


def get_journal(services: ApplicationServices = Depends(get_services)) -> JournalServices:
    if services.journal is None:
        raise JournalUnavailableError("this server was started without a journal")
    return services.journal
