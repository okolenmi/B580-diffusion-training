"""SqlitePeakStore: remembered peaks only rise, never answer for another configuration, survive concurrent processes and a damaged file."""

from __future__ import annotations

import multiprocessing
import os
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.infrastructure.stores.memory_peak_store import SqlitePeakStore

#: Only turns a hung worker into a failure that says so; the trials themselves take well under a second.
_BARRIER_TIMEOUT_S = 120.0


def test_a_peak_only_rises():
    with tempfile.TemporaryDirectory() as tmp:
        store = SqlitePeakStore(Path(tmp) / "peaks.db")
        assert store.record("fp1", 7000.0) == 7000.0
        assert store.record("fp1", 5000.0) == 7000.0
        assert store.peak_mb("fp1") == 7000.0
        assert store.record("fp1", 8000.0) == 8000.0


def test_configurations_stay_separate():
    """Unknown is None, never zero; recording or forgetting one configuration leaves the others."""
    with tempfile.TemporaryDirectory() as tmp:
        store = SqlitePeakStore(Path(tmp) / "peaks.db")
        assert store.peak_mb("batch2") is None
        store.record("batch2", 7666.0)
        assert store.peak_mb("batch4") is None
        store.record("batch4", 8954.0)
        store.forget("batch2")
        assert store.peak_mb("batch2") is None
        assert store.peak_mb("batch4") == 8954.0


def test_reopen_sees_the_measurement():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "peaks.db"
        SqlitePeakStore(db).record("fp1", 7666.0)
        assert SqlitePeakStore(db).peak_mb("fp1") == 7666.0


# -- concurrent writers ------------------------------------------------------


def _record_worker(db_path: str, fingerprint: str, value: float, barrier):
    """The store is made before the barrier, so this is a test of the write race alone."""
    store = SqlitePeakStore(db_path)
    barrier.wait(timeout=_BARRIER_TIMEOUT_S)
    store.record(fingerprint, value)


def test_concurrent_writers_max_semantics():
    """Six processes recording distinct peaks at the same instant: stored == the maximum in every trial."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "peaks.db")
        fingerprint = "test_fp"
        values = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0]
        max_value = max(values)

        trials = 30  # 30 trials x 6 processes = 180 concurrent writes
        for _ in range(trials):
            barrier = multiprocessing.Barrier(len(values))
            processes = [
                multiprocessing.Process(
                    target=_record_worker,
                    args=(db_path, fingerprint, v, barrier),
                )
                for v in values
            ]
            for p in processes:
                p.start()
            for p in processes:
                p.join(timeout=_BARRIER_TIMEOUT_S)
            stragglers = [p for p in processes if p.is_alive()]
            for p in stragglers:
                p.terminate()
                p.join(timeout=10.0)
            assert not stragglers, (
                f"{len(stragglers)} worker(s) did not finish within "
                f"{_BARRIER_TIMEOUT_S}s and had to be terminated -- the "
                f"store deadlocked rather than losing an update"
            )

            store = SqlitePeakStore(db_path)
            stored = store.peak_mb(fingerprint)
            assert stored == max_value, (
                f"stored {stored} != max {max_value} (lost update!)"
            )
            store.forget(fingerprint)  # reset for next trial


def test_concurrent_writers_threads():
    """Same test with threads (in-process concurrency)."""
    with tempfile.TemporaryDirectory() as tmp:
        store = SqlitePeakStore(Path(tmp) / "peaks.db")
        fingerprint = "test_fp"
        values = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0]
        max_value = max(values)

        barrier = threading.Barrier(len(values))
        threads = [
            threading.Thread(
                target=_record_worker,
                args=(str(Path(tmp) / "peaks.db"), fingerprint, v, barrier),
            )
            for v in values
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        stored = store.peak_mb(fingerprint)
        assert stored == max_value


# -- keys and damage ---------------------------------------------------------


def test_corrupt_db_reads_as_unknown_and_rewrites_cleanly():
    """A damaged file is a cache miss, then a clean file with nothing left beside it."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "peaks.db"
        store = SqlitePeakStore(db)
        store.record("fp1", 7666.0)
        db.write_text("{ not json, not sqlite either }")
        assert store.peak_mb("fp1") is None
        assert store.record("fp1", 3000.0) == 3000.0
        assert SqlitePeakStore(db).peak_mb("fp1") == 3000.0
        assert {p.name for p in Path(tmp).iterdir()} == {"peaks.db"}


# -- creating the store is itself a race --------------------------------------


def _construct_then_record(db_path: str, value: float, barrier, results):
    """Construct AFTER the barrier, so every process creates the file at once."""
    try:
        barrier.wait(timeout=_BARRIER_TIMEOUT_S)
        SqlitePeakStore(db_path).record("fp", value)
        results.put("ok")
    except Exception as exc:  # noqa: BLE001 -- the error text is the finding
        results.put(f"{type(exc).__name__}: {exc}")


def test_empty_file_is_a_new_database_not_damage():
    """A zero-length file is what a store looks like while it is being
    created (``sqlite3.connect`` makes the file, the first commit writes the
    header). It must survive the recovery check -- same file, same inode --
    and be usable: unknown for a read, a value after a record."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "peaks.db"
        db.touch()
        inode = os.stat(db).st_ino
        store = SqlitePeakStore(db)
        assert os.stat(db).st_ino == inode, "an empty file was deleted as 'corrupt'"
        assert store.peak_mb("fp") is None
        assert store.record("fp", 7000.0) == 7000.0
        assert os.stat(db).st_ino == inode


def test_file_truncated_to_nothing_reads_as_unknown_then_recovers():
    """A cache truncated to zero bytes is a miss, not a crash."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "peaks.db"
        store = SqlitePeakStore(db)
        store.record("fp", 7000.0)
        db.write_bytes(b"")
        assert store.peak_mb("fp") is None
        assert store.record("fp", 3000.0) == 3000.0


def test_discard_skips_a_file_a_peer_already_replaced():
    """Two processes that both saw the same bad file must not both delete
    it: the second would remove the clean store the first just wrote."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "peaks.db"
        db.write_text("garbage, not sqlite")
        store = SqlitePeakStore.__new__(SqlitePeakStore)
        store._db_path = db
        real_stat = os.stat

        def peer_replaces_then_stat(path, *a, **kw):
            # Between this process's header read and its unlink, a peer
            # discards the bad file and writes a good one.
            if str(path) == str(db) and not getattr(peer_replaces_then_stat, "done", False):
                peer_replaces_then_stat.done = True
                db.unlink()
                SqlitePeakStore(db).record("fp", 1234.0)
            return real_stat(path, *a, **kw)

        os.stat = peer_replaces_then_stat
        try:
            assert store._discard_if_not_a_database() is False
        finally:
            os.stat = real_stat
        assert SqlitePeakStore(db).peak_mb("fp") == 1234.0, "the peer's clean store was deleted"


def test_connections_are_closed():
    """Every operation closes its connection (a bare ``with conn:`` only
    commits, leaving the handle open until garbage collection)."""
    with tempfile.TemporaryDirectory() as tmp:
        opened = []
        real = sqlite3.connect

        class Tracking(sqlite3.Connection):
            pass

        def tracking_connect(*a, **kw):
            kw["factory"] = Tracking
            conn = real(*a, **kw)
            opened.append(conn)
            return conn

        sqlite3.connect = tracking_connect
        try:
            store = SqlitePeakStore(Path(tmp) / "peaks.db")
            store.record("fp", 1.0)
            store.peak_mb("fp")
            store.forget("fp")
        finally:
            sqlite3.connect = real
        assert opened, "the test did not observe any connection"
        for conn in opened:
            try:
                conn.execute("SELECT 1")
            except sqlite3.ProgrammingError:
                continue
            raise AssertionError("a connection was left open")


def test_concurrent_first_construction():
    """Six processes create the store at the same instant, then record.

    Before the fix this produced ``disk I/O error``, ``no such table`` and
    lost peaks in most trials (the recovery check deleted the file another
    process was creating). Every process must finish cleanly and the
    maximum must be stored, in EVERY trial."""
    values = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0]
    ctx = multiprocessing.get_context()
    for trial in range(20):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "peaks.db")  # does not exist yet
            barrier = ctx.Barrier(len(values))
            results = ctx.Queue()
            procs = [
                ctx.Process(target=_construct_then_record, args=(db_path, v, barrier, results))
                for v in values
            ]
            for p in procs:
                p.start()
            outcomes = [results.get(timeout=_BARRIER_TIMEOUT_S) for _ in procs]
            for p in procs:
                p.join(timeout=30.0)
            assert outcomes == ["ok"] * len(values), f"trial {trial}: {sorted(set(outcomes))}"
            assert SqlitePeakStore(db_path).peak_mb("fp") == max(values), (
                f"trial {trial}: stored peak lost"
            )


def main() -> None:
    """Every test, listed by name: ``scripts/check_test_wiring.py`` fails this file when one is defined and left out."""
    tests = [
        test_a_peak_only_rises,
        test_configurations_stay_separate,
        test_reopen_sees_the_measurement,
        test_concurrent_writers_max_semantics,
        test_concurrent_writers_threads,
        test_corrupt_db_reads_as_unknown_and_rewrites_cleanly,
        test_empty_file_is_a_new_database_not_damage,
        test_file_truncated_to_nothing_reads_as_unknown_then_recovers,
        test_discard_skips_a_file_a_peer_already_replaced,
        test_connections_are_closed,
        test_concurrent_first_construction,
    ]
    for test in tests:
        test()
    print(f"ALL {len(tests)} CHECKS PASSED")


if __name__ == "__main__":
    main()
