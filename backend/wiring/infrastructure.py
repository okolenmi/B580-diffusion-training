"""The stateful base every other wiring step builds on: database, clock, events, settings, workspace, probes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..application.ports.clock import Clock
from ..application.event_publisher import EventPublisher
from ..config import Settings
from ..infrastructure.clock import SystemClock
from ..infrastructure.events.callback_event_bus import CallbackEventBus
from ..infrastructure.stores.file_asset_store import FileSystemAssetStore
from ..infrastructure.graph.contract_catalog import model_environment
from ..application.journal_listener import JournalListener
from ..infrastructure.stores.file_journal import FileJournal
from ..infrastructure.monitor_bus import SharedMonitorBus
from ..infrastructure.persistence.graph_execution_repository import (
    SqliteGraphExecutionRepository,
)
from ..infrastructure.persistence.sqlite import SqliteDatabase
from ..application.limits import (
    DEVICE_REFRESH_MIN_SECONDS,
    READINESS_CACHE_SECONDS,
)
from ..infrastructure.environment.cached_probe import CachedDeviceProbe
from ..infrastructure.environment.torch_probe import TorchDeviceProbe
from ..infrastructure.stores.settings_store import SqliteSettingsStore
from ..infrastructure.stores.workspace import WorkspacePaths


def node_environment(layout):
    """What a node's resolve may ask for while a person edits: the model folders, as the run will see them."""
    from ..infrastructure.graph.tree import Environment  # noqa: PLC0415 -- the tree loads on first use

    try:
        return model_environment(layout.checkpoints_dir, layout.loras_dir, layout.datasets_dir)
    except RuntimeError:  # ComfyUI not found yet (first run): resolve still answers, with no files
        return Environment()


@dataclass(frozen=True, slots=True)
class Infrastructure:
    settings: Settings
    database: SqliteDatabase
    clock: Clock
    event_bus: CallbackEventBus
    publisher: EventPublisher
    settings_store: SqliteSettingsStore
    layout: WorkspacePaths
    assets: FileSystemAssetStore
    executions: SqliteGraphExecutionRepository
    device_probe: CachedDeviceProbe
    monitor_bus: SharedMonitorBus
    journal: FileJournal

    @property
    def data_dir(self) -> Path:
        """The folder of the database; everything else the server keeps of its own lives beside it."""
        return self.database.path.parent

    @classmethod
    def build(cls, settings: Settings) -> "Infrastructure":
        database = SqliteDatabase(settings.db_path)
        database.initialize()

        event_bus = CallbackEventBus()
        # Beside the database; the listener files every run's beginning and end from the first event on.
        clock = SystemClock()
        journal = FileJournal(database.path.parent / "journal.jsonl", start=int(clock.now().timestamp()))
        event_bus.subscribe(JournalListener(journal))

        # Settings first: the paths resolve their stored tier through the store, and the store reports its view through the same
        # class, so the page and the launch path read one policy.
        settings_store = SqliteSettingsStore(database, settings.project_root)
        layout = WorkspacePaths(settings.project_root, settings_kv=settings_store.get)

        executions = SqliteGraphExecutionRepository(database)

        # Wrapped, not bare: every device question in the server goes through here, and an unwrapped probe means one
        # torch import per request -- including from any web page the user has open, since a plain GET is
        # deliberately outside the Origin guard (ADR 0001).
        #
        # `is_busy` asks the execution repository rather than a supervisor flag, because the repository is what
        # already knows, and a second source of "is something running" is one that can disagree with the first.
        device_probe = CachedDeviceProbe(
            inner=TorchDeviceProbe(backend="xpu"),
            ttl=READINESS_CACHE_SECONDS,
            refresh_floor=DEVICE_REFRESH_MIN_SECONDS,
            is_busy=lambda: executions.find_active() is not None,
        )
        return cls(
            settings=settings,
            database=database,
            clock=clock,
            event_bus=event_bus,
            publisher=EventPublisher(events=event_bus),
            settings_store=settings_store,
            layout=layout,
            assets=FileSystemAssetStore(layout),
            executions=executions,
            device_probe=device_probe,
            # One bus per process: the runtime hands it to MonitorNode through ExecutionContext, the SSE endpoint
            # reads the same instance (M6).
            monitor_bus=SharedMonitorBus(),
            journal=journal,
        )
