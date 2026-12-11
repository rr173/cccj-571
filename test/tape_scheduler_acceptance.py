"""End-to-end acceptance tests for the tape transcription scheduler.

Run with::

    PYTHONPATH=/workspace python3 -m unittest test.tape_scheduler_acceptance -v

The crash tests launch ``tape_crash_worker.py`` in real child processes so that
partial WAL writes and interrupted merges are followed by a fresh open.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import List

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
WORKER = Path(__file__).resolve().parent / "tape_crash_worker.py"

from src.lsm_store import MergeGate  # noqa: E402
from src.tape_scheduler import (  # noqa: E402
    CODE_BANDWIDTH_EXCEEDED,
    CODE_DRIVE_BUSY,
    CODE_DUPLICATE_ID,
    DuplicateReservationError,
    BandwidthExceededError,
    TapeScheduler,
)
from src.lsm_tree import LSMTree  # noqa: E402


def run_worker(mode: str, directory: Path, timeout: float = 60.0) -> subprocess.CompletedProcess:
    command = [
        sys.executable,
        "-I",
        str(WORKER),
        "--dir",
        str(directory),
        "--mode",
        mode,
    ]
    return subprocess.run(
        command,
        cwd=str(WORKSPACE),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class TapeSchedulerCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="tape-accept-")
        self.root = Path(self._temp.name)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_concurrent_same_slot_one_accepted_one_bandwidth_rejected(self) -> None:
        db = TapeScheduler(self.root / "library")
        db.configure_controller("C1", 400, ["D1", "D2"])

        before = db.begin_read_transaction()
        barrier = threading.Barrier(2)
        outcomes: List[object] = []
        outcome_lock = threading.Lock()

        def apply(booking_id: str, drive_id: str) -> None:
            barrier.wait(timeout=5)
            result = db.reserve(booking_id, drive_id, 4, 250)
            with outcome_lock:
                outcomes.append((booking_id, result))

        threads = [
            threading.Thread(target=apply, args=("R-A", "D1"), name="reserve-A"),
            threading.Thread(target=apply, args=("R-B", "D2"), name="reserve-B"),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive(), "concurrent reservation thread hung")

        self.assertEqual(len(outcomes), 2)
        accepted = [item for item in outcomes if item[1].accepted]
        rejected = [item for item in outcomes if not item[1].accepted]
        self.assertEqual(len(accepted), 1, outcomes)
        self.assertEqual(len(rejected), 1, outcomes)
        self.assertEqual(rejected[0][1].code, CODE_BANDWIDTH_EXCEEDED, rejected)
        self.assertEqual(rejected[0][1].details["capacity_mbps"], 400)
        self.assertEqual(rejected[0][1].details["requested_bandwidth_mbps"], 250)

        winner_id = accepted[0][0]
        winner = accepted[0][1].reservation
        assert winner is not None
        self.assertIn(winner.drive_id, {"D1", "D2"})

        after = db.begin_read_transaction()
        self.assertEqual(before.reservation_status(winner_id), None)
        self.assertEqual(before.controller_bandwidth("C1", 4), 0)
        self.assertEqual(after.reservation_status(winner_id), "active")
        self.assertEqual(after.controller_bandwidth("C1", 4), 250)

        cancel = db.cancel(winner_id)
        self.assertTrue(cancel.accepted, cancel.message)

        # Rebook the same physical schedule with a new ID after release.
        rebooked = db.reserve("R-REBOOK", winner.drive_id, 4, 250)
        self.assertTrue(rebooked.accepted, rebooked.message)
        assert rebooked.reservation is not None

        # The two old snapshots remain fixed at their opening committed states.
        self.assertEqual(before.reservation_status(winner_id), None)
        self.assertEqual(before.controller_bandwidth("C1", 4), 0)
        self.assertEqual(before.reservation_status("R-REBOOK"), None)

        self.assertEqual(after.reservation_status(winner_id), "active")
        self.assertEqual(after.controller_bandwidth("C1", 4), 250)
        self.assertEqual(after.reservation_status("R-REBOOK"), None)

        current = db.begin_read_transaction()
        self.assertEqual(current.reservation_status(winner_id), "cancelled")
        self.assertEqual(current.reservation_status("R-REBOOK"), "active")
        self.assertEqual(current.controller_bandwidth("C1", 4), 250)

        # A second read on the same old transaction gives the same pair.
        self.assertEqual(after.reservation_status(winner_id), "active")
        self.assertEqual(after.controller_bandwidth("C1", 4), 250)
        db.close()

    def test_multi_slot_atomicity_conflict_codes_and_identity_lifetime(self) -> None:
        db = TapeScheduler(self.root / "multi")
        db.configure_controller("C2", 400, ["D3", "D4", "D5"])

        multi = db.reserve("MULTI", "D3", [7, 8, 9], 100)
        self.assertTrue(multi.accepted, multi.message)
        snapshot = db.begin_read_transaction()
        for slot in (7, 8, 9):
            self.assertEqual(snapshot.controller_bandwidth("C2", slot), 100)
            self.assertEqual(snapshot.drive_reservation_at_slot("D3", slot), "MULTI")

        # Drive conflict in the middle/end of a range rejects the whole range.
        drive_conflict = db.reserve("OVERLAP-DRIVE", "D3", [8, 9, 10], 100)
        self.assertFalse(drive_conflict.accepted)
        self.assertEqual(drive_conflict.code, CODE_DRIVE_BUSY)
        self.assertEqual(drive_conflict.conflicting_reservation_id, "MULTI")
        self.assertIsNone(db.get_reservation("OVERLAP-DRIVE"))
        self.assertEqual(db.controller_bandwidth("C2", 10), 0)
        self.assertIsNone(db.drive_reservation_at_slot("D3", 10))

        big = db.reserve("BIG", "D4", [10, 11, 12], 300)
        self.assertTrue(big.accepted, big.message)

        bandwidth_conflict = db.reserve("OVERLAP-BW", "D5", [11, 12, 13], 200)
        self.assertFalse(bandwidth_conflict.accepted)
        self.assertEqual(bandwidth_conflict.code, CODE_BANDWIDTH_EXCEEDED)
        self.assertEqual(bandwidth_conflict.details["slot"], 11)
        self.assertIsNone(db.get_reservation("OVERLAP-BW"))
        self.assertEqual(db.controller_bandwidth("C2", 13), 0)
        self.assertEqual(db.controller_bandwidth("C2", 11), 300)

        # Exactly fitting the controller ceiling is accepted as one segment.
        fit = db.reserve("FIT", "D5", [11, 12], 100)
        self.assertTrue(fit.accepted, fit.message)
        self.assertEqual(db.controller_bandwidth("C2", 11), 400)
        self.assertEqual(db.controller_bandwidth("C2", 12), 400)

        # IDs of successful bookings are forever unique, including cancelled IDs.
        duplicate_active = db.reserve("MULTI", "D5", 1, 1)
        self.assertFalse(duplicate_active.accepted)
        self.assertEqual(duplicate_active.code, CODE_DUPLICATE_ID)
        self.assertEqual(db.get_reservation("MULTI").drive_id, "D3")

        self.assertTrue(db.cancel("FIT").accepted)
        duplicate_cancelled = db.reserve("FIT", "D5", 11, 100)
        self.assertFalse(duplicate_cancelled.accepted)
        self.assertEqual(duplicate_cancelled.code, CODE_DUPLICATE_ID)
        self.assertEqual(db.reservation_status("FIT"), "cancelled")

        with self.assertRaises(DuplicateReservationError):
            db.reserve_strict("MULTI", "D5", 1, 1)
        with self.assertRaises(BandwidthExceededError):
            db.reserve_strict("STRICT-BW", "D5", [10, 11, 12], 200)

        invalid = db.reserve("BAD-BANDWIDTH", "D3", [1, 2], 0)
        self.assertFalse(invalid.accepted)
        self.assertEqual(invalid.code, "INVALID_ARGUMENT")
        self.assertIsNone(db.get_reservation("BAD-BANDWIDTH"))

        # Cancelling a multi-slot booking releases every slot and bandwidth unit.
        cancelled = db.cancel("MULTI")
        self.assertTrue(cancelled.accepted, cancelled.message)
        for slot in (7, 8, 9):
            self.assertEqual(db.controller_bandwidth("C2", slot), 0)
            self.assertIsNone(db.drive_reservation_at_slot("D3", slot))

        # A new ID can now use the same released schedule.
        rebook = db.reserve("MULTI-REBOOK", "D3", [7, 8, 9], 100)
        self.assertTrue(rebook.accepted, rebook.message)
        db.close()

    def test_read_transaction_is_snapshot_and_context_manager(self) -> None:
        db = TapeScheduler(self.root / "tx")
        db.configure_controller("C", 100, ["D"])
        db.reserve("R1", "D", 1, 40)

        with db.begin_read_transaction() as tx:
            self.assertEqual(tx.reservation_status("R1"), "active")
            self.assertEqual(tx.controller_bandwidth("C", 1), 40)
            db.cancel("R1")
            db.reserve("R2", "D", 1, 60)
            self.assertEqual(tx.reservation_status("R1"), "active")
            self.assertEqual(tx.reservation_status("R2"), None)
            self.assertEqual(tx.controller_bandwidth("C", 1), 40)

        current = db.begin_read_transaction()
        self.assertEqual(current.reservation_status("R1"), "cancelled")
        self.assertEqual(current.reservation_status("R2"), "active")
        self.assertEqual(current.controller_bandwidth("C", 1), 60)
        db.close()


class MergePauseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="tape-merge-")
        self.root = Path(self._temp.name)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_snapshots_and_reservation_succeed_while_merge_io_paused(self) -> None:
        db = TapeScheduler(self.root / "merge-lib", lsm_threshold=10_000)
        db.configure_controller("C1", 400, ["D1", "D2"])

        self.assertTrue(db.reserve("OLD", "D1", [10, 11], 100).accepted)
        tx_old = db.begin_read_transaction()

        self.assertTrue(db.cancel("OLD").accepted)
        self.assertTrue(db.reserve("NEW", "D2", [30, 31], 150).accepted)
        tx_new = db.begin_read_transaction()

        # Create several real SSTables with ordinary key/value records.
        for index in range(4):
            db.db_set(f"ordinary-key-{index}", "payload-" + ("z" * 500))
            db.flush()
        self.assertGreaterEqual(len(db.store.segment_names()), 4)

        gate = MergeGate()
        gate.pause()
        merge_thread, active_gate = db.start_compaction(gate=gate)
        self.assertTrue(active_gate.wait_until_blocked(timeout=5), "merge did not reach paused I/O")
        self.assertTrue(merge_thread.is_alive())

        reader_errors: List[BaseException] = []
        stop_readers = threading.Event()

        def read_old() -> None:
            try:
                while not stop_readers.is_set():
                    self.assertEqual(tx_old.reservation_status("OLD"), "active")
                    self.assertEqual(tx_old.controller_bandwidth("C1", 10), 100)
                    self.assertEqual(tx_old.controller_bandwidth("C1", 11), 100)
                    time.sleep(0.002)
            except BaseException as exc:  # captured by main thread
                reader_errors.append(exc)

        def read_new() -> None:
            try:
                while not stop_readers.is_set():
                    self.assertEqual(tx_new.reservation_status("OLD"), "cancelled")
                    self.assertEqual(tx_new.reservation_status("NEW"), "active")
                    self.assertEqual(tx_new.controller_bandwidth("C1", 30), 150)
                    self.assertEqual(tx_new.controller_bandwidth("C1", 31), 150)
                    time.sleep(0.002)
            except BaseException as exc:
                reader_errors.append(exc)

        readers = [threading.Thread(target=read_old), threading.Thread(target=read_new)]
        for reader in readers:
            reader.start()

        # A non-conflicting booking must commit through WAL/memtable while the
        # merge-only I/O gate is blocked.
        paused_booking = db.reserve("PAUSED-BOOKING", "D1", 40, 200)
        self.assertTrue(paused_booking.accepted, paused_booking.message)
        paused_tx = db.begin_read_transaction()
        self.assertEqual(paused_tx.reservation_status("PAUSED-BOOKING"), "active")
        self.assertEqual(paused_tx.controller_bandwidth("C1", 40), 200)

        stop_readers.set()
        for reader in readers:
            reader.join(timeout=5)
        self.assertEqual(reader_errors, [], reader_errors)

        active_gate.resume()
        merge_thread.join(timeout=15)
        self.assertFalse(merge_thread.is_alive(), "merge did not finish after resume")

        # Old snapshots are unchanged after merge completion.
        self.assertEqual(tx_old.reservation_status("OLD"), "active")
        self.assertEqual(tx_old.controller_bandwidth("C1", 10), 100)
        self.assertEqual(tx_new.reservation_status("NEW"), "active")
        self.assertEqual(tx_new.controller_bandwidth("C1", 30), 150)
        self.assertEqual(db.reservation_status("PAUSED-BOOKING"), "active")

        # Merged SSTables still contain ordinary data.
        for index in range(4):
            self.assertEqual(db.db_get(f"ordinary-key-{index}"), "payload-" + ("z" * 500))

        db.close()

        # Reopen proves the booking made during the paused merge is durable.
        reopened = TapeScheduler(self.root / "merge-lib")
        self.assertEqual(reopened.reservation_status("PAUSED-BOOKING"), "active")
        self.assertEqual(reopened.controller_bandwidth("C1", 40), 200)
        self.assertEqual(reopened.reservation_status("NEW"), "active")
        for index in range(4):
            self.assertEqual(
                reopened.db_get(f"ordinary-key-{index}"),
                "payload-" + ("z" * 500),
            )
        reopened.close()


class CrashRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="tape-crash-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"
        self.library.mkdir(parents=True)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_partial_wal_complete_wal_and_interrupted_merge_recovery(self) -> None:
        setup = run_worker("setup", self.library)
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)

        # 1) A reservation whose WAL frame is only partially durable is killed.
        partial = run_worker("wal-partial", self.library)
        self.assertNotEqual(partial.returncode, 0, partial.stdout + partial.stderr)

        db = TapeScheduler(self.library)
        self.assertIsNone(db.get_reservation("PARTIAL-WAL"))
        self.assertEqual(db.controller_bandwidth("C1", 6), 0)
        self.assertEqual(db.reservation_status("KEEP-ACTIVE"), "active")
        self.assertEqual(db.reservation_status("KEEP-CANCELLED"), "cancelled")
        self.assertEqual(db.controller_bandwidth("C1", 5), 100)
        self.assertEqual(db.controller_info("C1")["capacity_mbps"], 400)
        self.assertEqual(set(db.controller_info("C1")["drive_ids"]), {"D1", "D2"})
        self.assertEqual(db.db_get("legacy:single-key"), "ordinary-value-42")
        db.close()

        # 2) A complete WAL record for an unanswered booking is applied whole.
        complete = run_worker("wal-complete-unacked", self.library)
        self.assertNotEqual(complete.returncode, 0, complete.stdout + complete.stderr)

        db = TapeScheduler(self.library)
        complete_record = db.get_reservation("COMPLETE-UNACKED")
        self.assertIsNotNone(complete_record, "complete durable WAL booking must recover")
        self.assertTrue(complete_record.is_active)
        self.assertEqual(complete_record.slots, (6,))
        self.assertEqual(complete_record.bandwidth, 300)
        self.assertEqual(db.controller_bandwidth("C1", 6), 300)
        self.assertEqual(db.reservation_status("KEEP-ACTIVE"), "active")
        self.assertEqual(db.reservation_status("KEEP-CANCELLED"), "cancelled")
        db.close()

        # 3) A merge interrupted before commit leaves the old segments live.
        interrupted = run_worker("merge-interrupted", self.library)
        self.assertNotEqual(interrupted.returncode, 0, interrupted.stdout + interrupted.stderr)
        self.assertTrue(list(self.library.glob("segment-*.sst.tmp")))

        db = TapeScheduler(self.library)
        self.assertEqual(db.reservation_status("KEEP-ACTIVE"), "active")
        self.assertEqual(db.reservation_status("KEEP-CANCELLED"), "cancelled")
        self.assertEqual(db.reservation_status("COMPLETE-UNACKED"), "active")
        self.assertIsNone(db.get_reservation("PARTIAL-WAL"))

        # Recovery can finish the merge and then accept new bookings.
        merged = db.compact()
        self.assertIsNotNone(merged)
        for index in range(3):
            for item in range(8):
                key = f"merge-worker:seg-{index}:key-{item}"
                self.assertIsNotNone(db.db_get(key), f"missing merged key {key}")

        after_merge = db.reserve("AFTER-MERGE", "D1", 7, 100)
        self.assertTrue(after_merge.accepted, after_merge.message)
        db.close()

        reopened = TapeScheduler(self.library)
        self.assertEqual(reopened.reservation_status("AFTER-MERGE"), "active")
        self.assertEqual(reopened.controller_bandwidth("C1", 7), 100)
        self.assertEqual(reopened.reservation_status("COMPLETE-UNACKED"), "active")
        self.assertIsNotNone(reopened.compact())
        reopened.close()

    def test_merge_crash_after_temp_complete_before_commit(self) -> None:
        library = self.root / "commit-merge-library"
        library.mkdir()
        setup = run_worker("setup", library)
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)

        crashed = run_worker("merge-before-commit", library)
        self.assertNotEqual(crashed.returncode, 0, crashed.stdout + crashed.stderr)
        self.assertTrue(list(library.glob("segment-*.sst.tmp")))

        db = TapeScheduler(library)
        self.assertEqual(db.reservation_status("KEEP-ACTIVE"), "active")
        self.assertEqual(db.reservation_status("KEEP-CANCELLED"), "cancelled")
        self.assertIsNotNone(db.compact())
        for index in range(2):
            for item in range(12):
                key = f"merge-commit:seg-{index}:key-{item}"
                self.assertIsNotNone(db.db_get(key), key)
        db.close()


class LegacyKeyValueTests(unittest.TestCase):
    def test_existing_lsm_single_key_api_and_clean_restart(self) -> None:
        with tempfile.TemporaryDirectory(prefix="legacy-lsm-") as temp:
            directory = Path(temp) / "segments"
            directory.mkdir()
            db = LSMTree("legacy-1", str(directory) + os.sep, "memtable-wal")
            db.set_threshold(16)
            db.db_set("alpha", "beta")
            db.db_set("gamma", "delta-long-value")
            db.save_metadata()
            self.assertEqual(db.db_get("alpha"), "beta")
            self.assertEqual(db.db_get("gamma"), "delta-long-value")

            reopened = LSMTree("legacy-1", str(directory) + os.sep, "memtable-wal")
            self.assertEqual(reopened.db_get("alpha"), "beta")
            self.assertEqual(reopened.db_get("gamma"), "delta-long-value")
            db.memtable_wal().close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
