"""limits -- the numbers the API and its clients both have to agree on.

Every one of these was written twice: once in the use case that enforces
it and once in the route that documents the default, which is how
``MAX_ITEM_PAGE`` ended up in two files with the same value and
``DEFAULT_LIMIT`` in a third (docs 08 S-08). Use cases own the rule and
import from here; routes import the same constants instead of repeating
them, so a doc and a 422 can no longer disagree.
"""

# --- paging ---------------------------------------------------------------

MAX_PAGE_SIZE = 500
"""Ceiling for any list endpoint's ``limit``."""

DEFAULT_EXECUTION_PAGE_SIZE = 50

# --- uploads ---------------------------------------------------------------

MAX_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024
"""Ceiling for one uploaded asset.

Generous on purpose: this is a trained .safetensors, which is routinely
multiple gigabytes, and refusing it would mean the user finds out after
the upload rather than before. The streaming upload (WP-03) is what
makes a ceiling like this affordable -- 8 GB is a disk write, not 8 GB
resident.
"""

# --- event stream ----------------------------------------------------------

EVENT_REPLAY_RING = 512
"""Lifecycle events kept for replay to a reconnecting client.

The answer to "a browser tab slept through `run_completed` and now
believes the run is still running". 512 covers a very long unattended
run at the supervisor's polling rate; past that a client is told
`resync_required` and refetches, which for a single-user loopback tool is
cheaper and always correct (docs 09 event contract).

Not a byte budget and not a promise of durability: it is a ring in memory,
lost on restart, and only lifecycle events are kept -- deltas are
the first thing a slow client loses anyway.
"""

SSE_QUEUE_MAX = 256
"""Events buffered per subscriber before it loses some (see ``subscriber_buffer``): only a client that has stopped reading gets there."""

SSE_HEARTBEAT_SECONDS = 15.0
"""Interval between keep-alive comments on an idle stream.

Sits under the typical 60s idle timeout of whatever sits in front, so a
stream that is genuinely quiet is not mistaken for a dead one.
"""

# --- monitor streams -----------------------------------------------------

MONITOR_HISTORY = 100_000
"""Reports kept per monitor stream and replayed to a (re)connecting dashboard. It equals the dashboard's own record cap: a page reload
must restore what the chart would have kept, and a shorter replay silently truncates the chart and its elapsed readout."""

MONITOR_BACKLOG = 512
"""Frames a dashboard may fall behind, beyond the replay, before its oldest step reports are dropped."""

# --- graphs ---------------------------------------------------------------

MAX_GRAPH_NAME = 120
"""Ceiling on a saved graph's name."""

MAX_GRAPH_DESCRIPTION = 1000
"""Ceiling on a saved graph's description."""

MAX_EXECUTION_NAME = 80
"""A run's name is a label in the history; longer ones are cut."""

# --- apps -----------------------------------------------------------------

MAX_APP_NAME = 120
"""Ceiling on a saved app's name."""

MAX_APP_DESCRIPTION = 1000
"""Ceiling on a saved app's description."""

MAX_APP_VALUES = 262_144
"""Ceiling on the values kept from an app's page."""


# --- internal defaults, not part of the API contract ----------------------
#
# Kept here for one reason: the file is where someone looks when asking
# "what numbers does this system have?". These are not numbers the API
# and its clients have to agree on, and moving them here does not make
# them such -- it only makes them findable, which is a different and
# weaker claim.

READINESS_CACHE_SECONDS = 30.0
"""How long a device probe's answer is reused before it is asked again.

This exists because `GET /installer/devices` answers a question that costs
a torch import -- measured at 2.2 s on this machine -- and because a plain
GET is deliberately *not* behind the Origin check (ADR 0001: only
state-changing methods are). So any web page the user has open can trigger
it with an `<img src=...>`, and before this, eight of those produced eight
simultaneous torch-importing processes, each initialising the accelerator
runtime. On a 12 GB card that competes for VRAM with whatever else is using
the device -- a training run, or a game.

Thirty seconds because that is shorter than any plausible gap between a user
looking at the wizard twice, and longer than any page that renders more than
once. `?refresh=true` bypasses it, still single-flight and still floored at
one real probe per `DEVICE_REFRESH_MIN_SECONDS` -- a "Re-check" button that
could start eight probes would not be a button.

Not a correctness cache. The device does not change under a running server,
but if it did, the worst case is a thirty-second-old answer about a graphics
card, which is a fact nobody acts on to the second.
"""

DEVICE_REFRESH_MIN_SECONDS = 5.0
"""Floor between two *granted* refreshes of the device probe.

The cache answers "what did we last see"; this answers "how often may the
user insist". Five seconds is longer than any honest need to re-probe and
short enough that a button which appears stuck recovers on its own.

Separate from `READINESS_CACHE_SECONDS` on purpose: they bound different
things, and the floor is measured from the last *granted refresh* rather
than from the last probe of any kind. Measuring it from the probe made
"Re-check" dead on arrival -- populating the cache on page load sets that
timestamp, so the first click after load was always rate limited, and that
is the click a user is most likely to make.
"""


GRAPH_FAILED_LOG_KEEP = 20
"""How many *failed* runs keep their log after the startup sweep.

Everything else about a finished run is deleted: the event file is 62% of
what a run leaves on disk and the graph is 38%, and both are read by nobody
once the row is terminal. The log is different. It is the full stderr of
the child, and for a run that died without reporting an outcome it is the
only place the traceback was -- the row gets a bounded tail of it, which is
enough to see the error and not enough to keep the whole thing.

Twenty because a user debugging something that fails repeatedly wants the
recent history, and a hundred of them is a hundred directories to page
through. It is a count and not a size because these logs are measured at
tens of bytes for a clean run and a few kilobytes for a traceback, so
twenty of them is nothing and the bound is on the number of *directories*,
which is what actually accumulates.

A `finished` run's log is still deleted immediately -- it succeeded, so
there is nothing in it that the row does not already say.
"""
