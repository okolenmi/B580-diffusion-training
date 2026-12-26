"""Journal endpoints -- what the console of every page shows.

* ``GET /api/v1/journal?after=N&limit=M`` -- the entries numbered above ``N`` (the newest ``M`` of them) and ``last``, the newest number there is.
  A page keeps the highest number it has and asks again from there; ``after=0`` is the history.
* ``POST /api/v1/journal`` -- a line a page wants kept, ``{level, text}``; it is filed as coming from ``page``.

The server's warnings and errors, how each run began and ended, and the warnings nodes raised during runs are written by the server itself
(``application/journal_listener.py``, ``infrastructure/journal_log_handler.py``). 503 ``journal_unavailable`` when the container has none.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ...application.services import JournalServices
from ..deps import get_journal
from ..schemas import JournalEntryOut, JournalLineIn, JournalOut

router = APIRouter(prefix="/api/v1/journal", tags=["journal"])


@router.get("", response_model=JournalOut)
def read_journal(after: int = Query(0, ge=0), limit: int = Query(300, ge=1, le=1000), journal: JournalServices = Depends(get_journal)):
    entries, last = journal.read.execute(after, limit)
    return JournalOut(entries=[JournalEntryOut.model_validate(entry) for entry in entries], last=last)


@router.post("", response_model=JournalOut, status_code=201)
def write_journal(body: JournalLineIn, journal: JournalServices = Depends(get_journal)):
    entry = journal.write.execute(body.level, body.text)
    return JournalOut(entries=[JournalEntryOut.model_validate(entry)], last=entry.seq)
