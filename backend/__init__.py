"""Training backend: the server behind the browser pages.

Layers: ``domain``, ``application`` (use cases and ports), ``infrastructure``, ``presentation``, put together by ``bootstrap`` and
``wiring``; importing any of them does nothing on its own. The design is described in
``archive/old-documentation/design/backend/01-architecture.md``.
"""

__version__ = "0.1.0-dev"
