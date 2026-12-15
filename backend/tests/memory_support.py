"""Fixtures shared by the memory-wiring suites: a start use case wired to a real ledger, launchers that never spawn, and a graph with a fingerprint."""

from __future__ import annotations

import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from backend.application.errors import MemoryUnavailableError
from backend.application.event_publisher import EventPublisher
from backend.application.graph_peak_source import (
    GraphPeakSource,
    unknown_peaks,
)
from backend.application.lifecycle_writer import ExecutionLifecycleWriter
from backend.application.memory_admission import (
    LedgerProvider,
)
from backend.application.memory_ledger import (
    DEFAULT_FOREIGN_RESERVE_MB,
    DEFAULT_PROCESS_OVERHEAD_MB,
)
from backend.application.ports.execution_launcher import ExecutionLauncher
from backend.application.use_cases import (
    StartGraphExecution,
)
from backend.domain.graph import GraphDefinition
from backend.domain.memory_settings import MemorySettings
from backend.infrastructure.graph import tree
from backend.infrastructure.graph.memory_fields import memory_fields_resolver
from backend.infrastructure.graph.runtime import ContractGraphRuntime
from backend.infrastructure.stores.memory_peak_store import SqlitePeakStore
from backend.infrastructure.persistence.graph_execution_repository import (
    SqliteGraphExecutionRepository,
)
from backend.infrastructure.persistence.sqlite import SqliteDatabase
from backend.tests.support import (
    fixture_tree_registry,
    gdef,
    gedge,
    gnode,

    FakeClock,
    FakeDeviceProbe,
    RecordingEventBus,
    check,
)
from graph import Node, Port

NOW = datetime(2026, 3, 1, 9, 0, 0, tzinfo=UTC)


def valid_graph() -> GraphDefinition:
    """The palette graph every other suite runs (Scale -> Sum)."""
    return gdef(
        [gnode("v", "ScaleNode", value=3.0, factor=5.0), gnode("s", "SumNode", b=1.0)],
        [gedge("v", "scaled", "s", "a")],
    )


def slow_graph(seconds: float) -> GraphDefinition:
    """A run that stays alive long enough for a second start to race it."""
    return gdef([gnode("w", "SlowNode", seconds=seconds)])


class NoChildren(ExecutionLauncher):
    """Adoptable nothing: for tests about rows that must not spawn."""

    def launch(self, execution_id, graph) -> None:
        raise AssertionError("this test never launches a run")

    def cancel(self, execution_id) -> None:
        raise AssertionError("this test never cancels a run")

    def adopt(self, execution_id):
        return None

    def has_running_child(self, execution_id) -> bool:
        return False

    def recorded_outcome(self, execution_id):
        return None


class BoomLauncher(NoChildren):
    """The spawn itself dies: the claim must not survive it."""

    def launch(self, execution_id, graph) -> None:
        raise RuntimeError("spawn died")


class AdmittedOnly(NoChildren):
    """Accepts the start and never runs it: admission-only tests.

    What such a test asserts is what admission *read* (the remembered
    peak, the fingerprint key) and what it *granted* -- the row keeps
    both without a child ever existing.
    """

    def launch(self, execution_id, graph) -> None:
        return None


def ledger_provider(probe, graph_executions) -> LedgerProvider:
    return LedgerProvider(
        probe=probe,
        graph_executions=graph_executions,
        foreign_reserve_mb=DEFAULT_FOREIGN_RESERVE_MB,
        process_overhead_mb=DEFAULT_PROCESS_OVERHEAD_MB,
    )


def writer_for(repo, clock) -> ExecutionLifecycleWriter:
    return ExecutionLifecycleWriter(
        clock=clock,
        repository=repo,
        events=EventPublisher(events=RecordingEventBus()),
    )


def graph_start(repo, ledger_source, *, launcher=None, clock=None,
                 runtime=None, peak_source=None):
    clock = clock if clock is not None else FakeClock()
    return StartGraphExecution(
        executions=repo,
        writer=writer_for(repo, clock),
        runtime=(runtime if runtime is not None
                 else ContractGraphRuntime(fixture_tree_registry(), releaser=lambda: None)),
        launcher=launcher if launcher is not None else NoChildren(),
        clock=clock,
        memory_ledger=ledger_source,
        # ``unknown_peaks`` keeps the default exactly what this suite
        # claimed before the read half existed: no fingerprint inputs,
        # every demand unknown, never a zero peak.
        peak_source=peak_source if peak_source is not None else unknown_peaks,
    )


def graph_repo(root: Path) -> SqliteGraphExecutionRepository:
    db = SqliteDatabase(root / "graphs.db")
    db.initialize()
    return SqliteGraphExecutionRepository(db)


def expect_refusal(fn, label: str) -> MemoryUnavailableError | None:
    """Run ``fn``, expecting a memory refusal; record and return it."""
    try:
        fn()
    except MemoryUnavailableError as exc:
        check(True, label)
        return exc
    check(False, f"{label} (got no refusal)")
    return None


#: What one graph's fingerprint looks like end to end: model, batch,
#: latent h/w (the largest good bucket of the ``shapes`` fixture, 64x64),
#: rank, checkpointing, optimizer.
OBSERVED_KEY = "shapes|PeakProbeNode(model=sdxl,batch_size=2,rank=64,checkpointing=True,optimizer=adamw)"


class PeakProbeNode(Node):
    """A node that declares every fingerprint field and names a dataset.

    The fixture palette declares no ``MEMORY_FIELDS`` and no
    ``dataset`` input, so a graph that can actually be *fingerprinted*
    needs its own node class: the observed path is only real if
    the start use case computed the key itself, from the registry's
    declarations and the dataset's latent buckets.
    """

    MEMORY_FIELDS = ("model", "batch_size", "rank", "checkpointing", "optimizer")

    INPUTS = {
        "model": Port("model", str, required=False, default="sdxl"),
        "batch_size": Port("batch_size", int, required=False, default=1),
        "rank": Port("rank", int, required=False, default=8),
        "checkpointing": Port("checkpointing", bool, required=False, default=False),
        "optimizer": Port("optimizer", str, required=False, default="adamw"),
        "dataset": Port("dataset", str, required=False, default=None),
    }
    OUTPUTS = {"ok": Port("ok", bool)}

    def make(self, inputs):
        return {"ok": True}


def observed_graph(memory: MemorySettings | None = None) -> GraphDefinition:
    return gdef(
        [gnode("p", "PeakProbeNode", model="sdxl", batch_size=2, rank=64, checkpointing=True,
               optimizer="adamw", dataset="shapes")],
        settings=(memory if memory is not None else MemorySettings()).as_settings(),
    )


def observed_setup(prefix: str, *, seed_peak: float | None):
    """Everything `_observed_case` does except the start itself.

    Returns ``(start, repo, provider)`` so a test can decide what to
    execute -- the floor tests need to run the same
    observed-demand setup with different memory settings, including one
    that must be refused before a row exists.
    """
    root = Path(tempfile.mkdtemp(prefix=prefix))
    registry = tree.NodeRegistry(classes={"PeakProbeNode": PeakProbeNode}, _loaded=True)
    store = SqlitePeakStore(root / "memory_peaks.db")
    if seed_peak is not None:
        store.record(OBSERVED_KEY, seed_peak)
    repo = graph_repo(root)
    provider = ledger_provider(FakeDeviceProbe(), repo)
    peak_source = GraphPeakSource(
        peaks=store,
        resolve_memory_fields=memory_fields_resolver(registry),
    ).observed
    start = graph_start(
        repo,
        provider,
        launcher=AdmittedOnly(),
        clock=FakeClock(),
        runtime=ContractGraphRuntime(registry, releaser=lambda: None),
        peak_source=peak_source,
    )
    return start, repo, provider
