"""Acceptance tests for named device-state rehearsal branches.

Run with::

    PYTHONPATH=/workspace python3 -m unittest test.device_branch_acceptance -v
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
from typing import Dict, List

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from src.lsm_store import MergeGate  # noqa: E402
from src.tape_scheduler import (  # noqa: E402
    DEVICE_PREFIX,
    BranchNotFoundError,
    DuplicateBranchError,
    InvalidBranchError,
    TapeScheduler,
)

WORKER = Path(__file__).resolve().parent / "device_branch_crash_worker.py"


def run_worker(mode: str, directory: Path, timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(WORKER), "--dir", str(directory), "--mode", mode],
        cwd=str(WORKSPACE),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def durable_bytes(directory: Path) -> int:
    """Sum logical sizes of persistent files under one directory."""
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            if name.endswith(".tmp"):
                continue
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


class BranchIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="device-branch-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_branch_sees_full_committed_device_state_including_pre_feature(self) -> None:
        # Values written through the ordinary key/value interface before any
        # branch support exists on disk must still appear in a new branch.
        db = TapeScheduler(self.library)
        db.db_set("device/reader-07", "needs-calibration")
        db.db_set("device/reader-08", "available")
        db.db_set("not-device/key", "outside")
        db.db_set("tape:other", "outside")
        db.flush()

        branch = db.create_device_branch("rehearsal")
        self.assertEqual(branch.get("device/reader-07"), "needs-calibration")
        self.assertEqual(branch.get("device/reader-08"), "available")
        self.assertEqual(set(branch.scan()), {"device/reader-07", "device/reader-08"})
        self.assertEqual(branch.get("device/absent"), None)

        # A rehearsal write does not change the main library.
        branch.put("device/reader-07", "available")
        self.assertEqual(branch.get("device/reader-07"), "available")
        self.assertEqual(db.db_get("device/reader-07"), "needs-calibration")

        # A main write does not change the branch.
        db.db_set("device/reader-07", "offline")
        self.assertEqual(db.db_get("device/reader-07"), "offline")
        self.assertEqual(branch.get("device/reader-07"), "available")

        # New keys in either view stay separate.
        db.db_set("device/main-only", "m")
        branch.put("device/branch-only", "b")
        self.assertEqual(branch.get("device/main-only"), None)
        self.assertEqual(db.db_get("device/branch-only"), None)
        db.close()

    def test_duplicate_creation_fails_without_touching_existing_branch(self) -> None:
        db = TapeScheduler(self.library)
        db.db_set("device/a", "one")
        branch = db.create_device_branch("B")
        branch.put("device/a", "branch-value")
        branch.put("device/new", "branch-new")

        with self.assertRaises(DuplicateBranchError):
            db.create_device_branch("B")
        with self.assertRaises(DuplicateBranchError):
            db.branch("B")

        self.assertEqual(branch.get("device/a"), "branch-value")
        self.assertEqual(branch.get("device/new"), "branch-new")
        self.assertEqual(db.db_get("device/a"), "one")
        self.assertEqual(db.db_get("device/new"), None)
        self.assertEqual(db.list_device_branches(), ["B"])
        db.close()

    def test_non_device_keys_rejected_in_branch(self) -> None:
        db = TapeScheduler(self.library)
        branch = db.create_device_branch("scope")
        for key in ("tape:config:v1", "ordinary", "device", "Device/x"):
            with self.assertRaises(InvalidBranchError):
                branch.get(key)
            with self.assertRaises(InvalidBranchError):
                branch.put(key, "v")
        db.close()

    def test_reopen_same_directory_keeps_named_branches(self) -> None:
        db = TapeScheduler(self.library)
        db.db_set("device/keep", "main-1")
        one = db.create_device_branch("one")
        db.db_set("device/keep", "main-2")
        two = db.create_device_branch("two")
        db.db_set("device/keep", "main-3")
        one.put("device/keep", "one")
        two.put("device/keep", "two")
        one.put("device/one-only", "1")
        two.put("device/two-only", "2")

        # Scheduling data still works alongside branches.
        db.configure_controller("C1", 400, ["D1"])
        self.assertTrue(db.reserve("R1", "D1", 1, 100).accepted)
        db.close()

        reopened = TapeScheduler(self.library)
        self.assertEqual(reopened.list_device_branches(), ["one", "two"])
        b1 = reopened.get_device_branch("one")
        b2 = reopened.get_device_branch("two")
        self.assertEqual(reopened.db_get("device/keep"), "main-3")
        self.assertEqual(b1.get("device/keep"), "one")
        self.assertEqual(b2.get("device/keep"), "two")
        self.assertEqual(b1.get("device/one-only"), "1")
        self.assertEqual(b2.get("device/two-only"), "2")
        self.assertEqual(reopened.reservation_status("R1"), "active")
        with self.assertRaises(BranchNotFoundError):
            reopened.get_device_branch("missing")
        reopened.close()

    def test_branch_created_from_main_only(self) -> None:
        db = TapeScheduler(self.library)
        db.db_set("device/x", "main")
        parent = db.create_device_branch("parent")
        # A branch does not expose branch creation at all; branches always
        # derive from the main library.
        self.assertFalse(hasattr(parent, "create_device_branch"))
        db.close()


class DeviceReadTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="device-tx-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_main_and_branch_transactions_hold_their_commit_point(self) -> None:
        db = TapeScheduler(self.library)
        db.db_set("device/reader-07", "needs-calibration")
        db.db_set("device/reader-08", "available")
        tx_main_old = db.begin_device_read_transaction()

        first = db.create_device_branch("first")
        tx_first = first.begin_read_transaction()

        db.db_set("device/reader-07", "available")
        tx_main_new = db.begin_device_read_transaction()
        second = db.create_device_branch("second")
        tx_second = second.begin_read_transaction()

        # Multiple reads in each transaction remain at the opening state.
        for _ in range(3):
            self.assertEqual(tx_main_old.get("device/reader-07"), "needs-calibration")
            self.assertEqual(tx_main_old.get("device/reader-08"), "available")
            self.assertEqual(tx_main_new.get("device/reader-07"), "available")
            self.assertEqual(tx_first.get("device/reader-07"), "needs-calibration")
            self.assertEqual(tx_second.get("device/reader-07"), "available")
        self.assertEqual(
            tx_first.get_many(["device/reader-07", "device/reader-08"]),
            {"device/reader-07": "needs-calibration", "device/reader-08": "available"},
        )

        # Three independent writes after the snapshots.
        db.db_set("device/reader-07", "main-3")
        first.put("device/reader-07", "first-3")
        second.put("device/reader-07", "second-3")

        self.assertEqual(tx_main_new.get("device/reader-07"), "available")
        self.assertEqual(tx_first.get("device/reader-07"), "needs-calibration")
        self.assertEqual(tx_second.get("device/reader-07"), "available")

        self.assertEqual(db.db_get("device/reader-07"), "main-3")
        self.assertEqual(first.get("device/reader-07"), "first-3")
        self.assertEqual(second.get("device/reader-07"), "second-3")

        tx_main_old.close()
        with self.assertRaises(Exception):
            tx_main_old.get("device/reader-07")
        db.close()

    def test_concurrent_main_and_branch_overwrites_stay_isolated(self) -> None:
        db = TapeScheduler(self.library)
        db.db_set("device/reader-07", "base")
        db.flush()
        branches = [db.create_device_branch(f"b{index}") for index in range(3)]
        errors: List[BaseException] = []
        stop = threading.Event()

        def main_writer() -> None:
            try:
                for index in range(50):
                    db.db_set("device/reader-07", f"main-{index}")
            except BaseException as exc:
                errors.append(exc)

        def branch_writer(branch, number: int) -> None:
            try:
                for index in range(50):
                    branch.put("device/reader-07", f"b{number}-{index}")
            except BaseException as exc:
                errors.append(exc)

        def branch_reader(branch, number: int) -> None:
            try:
                while not stop.is_set():
                    tx = branch.begin_read_transaction()
                    value = tx.get("device/reader-07")
                    self.assertTrue(
                        value == "base" or value.startswith(f"b{number}-"),
                        value,
                    )
                    # Repeated reads inside one transaction never change.
                    self.assertEqual(tx.get("device/reader-07"), value)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=main_writer)]
        threads += [
            threading.Thread(target=branch_writer, args=(branch, index))
            for index, branch in enumerate(branches)
        ]
        threads += [
            threading.Thread(target=branch_reader, args=(branch, index))
            for index, branch in enumerate(branches)
        ]
        for thread in threads:
            thread.start()
        threads[0].join(timeout=30)
        for thread in threads[1:4]:
            thread.join(timeout=30)
        stop.set()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive(), "worker hung")
        self.assertEqual(errors, [], errors)
        self.assertEqual(db.db_get("device/reader-07"), "main-49")
        db.close()

    def test_branch_writes_succeed_during_paused_merge_of_main(self) -> None:
        db = TapeScheduler(self.library, lsm_threshold=4000)
        for index in range(10):
            db.db_set(f"device/pad-{index}", "z" * 900)
        db.flush()
        db.db_set("device/reader-07", "before")
        db.flush()
        branch = db.create_device_branch("during-merge")

        gate = MergeGate()
        gate.pause()
        thread, active_gate = db.start_compaction(gate=gate)
        self.assertTrue(active_gate.wait_until_blocked(timeout=5))

        branch.put("device/reader-07", "branch-during-merge")
        self.assertEqual(branch.get("device/reader-07"), "branch-during-merge")
        db.db_set("device/reader-07", "main-during-merge")
        self.assertEqual(db.db_get("device/reader-07"), "main-during-merge")
        tx = branch.begin_read_transaction()
        self.assertEqual(tx.get("device/reader-07"), "branch-during-merge")

        active_gate.resume()
        thread.join(timeout=20)
        self.assertFalse(thread.is_alive())
        self.assertEqual(branch.get("device/reader-07"), "branch-during-merge")
        self.assertEqual(db.db_get("device/reader-07"), "main-during-merge")
        db.close()

        reopened = TapeScheduler(self.library)
        self.assertEqual(
            reopened.get_device_branch("during-merge").get("device/reader-07"),
            "branch-during-merge",
        )
        self.assertEqual(reopened.db_get("device/reader-07"), "main-during-merge")
        reopened.close()

    def test_transaction_survives_merge_with_device_io_paused(self) -> None:
        db = TapeScheduler(self.library, lsm_threshold=5000)
        for index in range(8):
            db.db_set(f"device/pad-{index}", "p" * 800)
        db.flush()
        db.db_set("device/reader-07", "needs-calibration")
        tx_before = db.begin_device_read_transaction()

        first = db.create_device_branch("first")
        tx_first = first.begin_read_transaction()

        db.db_set("device/reader-07", "available")
        db.flush()
        tx_after = db.begin_device_read_transaction()
        second = db.create_device_branch("second")
        tx_second = second.begin_read_transaction()

        db.db_set("device/reader-07", "main-final")
        first.put("device/reader-07", "first-final")
        second.put("device/reader-07", "second-final")

        gate = MergeGate()
        gate.pause()
        merge_thread, active_gate = db.start_compaction(gate=gate)
        self.assertTrue(active_gate.wait_until_blocked(timeout=5))
        self.assertTrue(merge_thread.is_alive())

        errors: List[BaseException] = []
        stop = threading.Event()

        def read_all() -> None:
            try:
                while not stop.is_set():
                    self.assertEqual(tx_before.get("device/reader-07"), "needs-calibration")
                    self.assertEqual(tx_after.get("device/reader-07"), "available")
                    self.assertEqual(tx_first.get("device/reader-07"), "needs-calibration")
                    self.assertEqual(tx_second.get("device/reader-07"), "available")
                    time.sleep(0.001)
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        readers = [threading.Thread(target=read_all) for _ in range(3)]
        for reader in readers:
            reader.start()

        # A branch write must return while merge I/O is paused.
        first.put("device/paused-write", "ok")
        self.assertEqual(first.get("device/paused-write"), "ok")
        result = db.reserve("PAUSED", "D1", 1, 100) if db.config["controllers"] else None
        self.assertIsNone(result)  # no controller configured here

        stop.set()
        for reader in readers:
            reader.join(timeout=5)
        self.assertEqual(errors, [], errors)

        active_gate.resume()
        merge_thread.join(timeout=20)
        self.assertFalse(merge_thread.is_alive(), "merge did not finish")

        self.assertEqual(tx_before.get("device/reader-07"), "needs-calibration")
        self.assertEqual(tx_after.get("device/reader-07"), "available")
        self.assertEqual(db.db_get("device/reader-07"), "main-final")
        self.assertEqual(first.get("device/reader-07"), "first-final")
        self.assertEqual(second.get("device/reader-07"), "second-final")
        for index in range(8):
            self.assertEqual(db.db_get(f"device/pad-{index}"), "p" * 800)
        db.close()


class CrashRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="device-crash-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"
        self.library.mkdir()

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_partial_and_complete_unacked_branch_writes(self) -> None:
        setup = run_worker("setup", self.library)
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)

        partial = run_worker("branch-write-partial", self.library)
        self.assertNotEqual(partial.returncode, 0, partial.stdout + partial.stderr)

        db = TapeScheduler(self.library)
        branch = db.get_device_branch("rehearsal")
        # Prior acknowledged writes survive; the torn write left no value.
        self.assertEqual(branch.get("device/reader-07"), "available")
        self.assertEqual(branch.get("device/reader-08"), "available")
        self.assertIsNone(branch.get("device/torn"))
        self.assertEqual(db.db_get("device/reader-07"), "needs-calibration")
        db.close()

        complete = run_worker("branch-write-complete-unacked", self.library)
        self.assertNotEqual(complete.returncode, 0, complete.stdout + complete.stderr)

        db = TapeScheduler(self.library)
        branch = db.get_device_branch("rehearsal")
        self.assertEqual(branch.get("device/reader-09"), "complete-unacked")
        self.assertEqual(branch.get("device/reader-07"), "available")
        db.db_set("device/reader-07", "main-after-crash")
        self.assertEqual(branch.get("device/reader-07"), "available")
        self.assertEqual(db.db_get("device/reader-07"), "main-after-crash")
        db.close()

    def test_interrupted_merge_keeps_branch_baselines(self) -> None:
        setup = run_worker("setup", self.library)
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)

        crashed = run_worker("merge-interrupted", self.library)
        self.assertNotEqual(crashed.returncode, 0, crashed.stdout + crashed.stderr)
        self.assertTrue(list(self.library.glob("segment-*.sst.tmp")))

        db = TapeScheduler(self.library)
        branch = db.get_device_branch("rehearsal")
        self.assertEqual(branch.get("device/reader-07"), "available")
        self.assertEqual(branch.get("device/reader-08"), "available")
        self.assertEqual(db.db_get("device/reader-07"), "needs-calibration")
        merged = db.compact()
        self.assertIsNotNone(merged)
        self.assertEqual(branch.get("device/reader-07"), "available")
        self.assertEqual(branch.get("device/reader-08"), "available")
        branch.put("device/after-crash", "v")
        db.close()

        reopened = TapeScheduler(self.library)
        branch = reopened.get_device_branch("rehearsal")
        self.assertEqual(branch.get("device/after-crash"), "v")
        self.assertEqual(branch.get("device/reader-07"), "available")
        reopened.close()


class SpaceFootprintTests(unittest.TestCase):
    """Branching 64 x 512 KiB values must not duplicate the library."""

    COUNT = 64
    SIZE = 512 * 1024

    def _value(self, index: int, tag: str) -> str:
        # Deterministic but effectively incompressible text.
        seed = (index * 2654435761 + len(tag) * 40503) & 0xFFFFFFFF
        chunks = []
        remaining = self.SIZE
        alphabet = (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        while remaining:
            seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
            block = []
            for _ in range(min(remaining, 128)):
                seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
                block.append(alphabet[(seed >> 16) % len(alphabet)])
            value = "".join(block)
            chunks.append(value)
            remaining -= len(value)
        return f"{tag}-{index}-" + "".join(chunks)[: self.SIZE]

    def test_branch_copy_on_write_stays_within_eight_mebibytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="device-space-") as temp:
            root = Path(temp)
            baseline_dir = root / "baseline"
            work_dir = root / "work"

            # Baseline capture: same 64 values, merged and cleanly closed.
            base = TapeScheduler(baseline_dir)
            for index in range(self.COUNT):
                base.db_set(f"device/tape-{index:02d}", self._value(index, "orig"))
            base.flush()
            base.compact()
            base.close()
            baseline_bytes = durable_bytes(baseline_dir)

            db = TapeScheduler(work_dir)
            originals: Dict[str, str] = {}
            for index in range(self.COUNT):
                value = self._value(index, "orig")
                originals[f"device/tape-{index:02d}"] = value
                db.db_set(f"device/tape-{index:02d}", value)
            db.flush()
            db.compact()

            first = db.create_device_branch("first")
            # The main library overwrites one key, then a second branch is cut.
            main_key = "device/tape-00"
            main_new = self._value(0, "main")
            db.db_set(main_key, main_new)
            db.flush()
            second = db.create_device_branch("second")

            first_key = "device/tape-01"
            second_key = "device/tape-02"
            first_new = self._value(1, "first")
            second_new = self._value(2, "second")
            first.put(first_key, first_new)
            second.put(second_key, second_new)

            db.compact()
            db.close()

            total = durable_bytes(work_dir)
            increase = total - baseline_bytes
            self.assertLessEqual(
                increase,
                8 * 1024 * 1024,
                f"branching duplicated too much data: {increase} bytes "
                f"(baseline {baseline_bytes}, total {total})",
            )

            reopened = TapeScheduler(work_dir)
            main_expected = dict(originals)
            main_expected[main_key] = main_new
            for key, value in main_expected.items():
                self.assertEqual(reopened.db_get(key), value, key)
            for key in (first_key, second_key):
                self.assertEqual(reopened.db_get(key), originals[key], key)

            first_expected = dict(originals)
            first_expected[first_key] = first_new
            # The second branch was created after the main overwrite, so its
            # baseline already contains that value.
            second_expected = dict(originals)
            second_expected[main_key] = main_new
            second_expected[second_key] = second_new
            b1 = reopened.get_device_branch("first")
            b2 = reopened.get_device_branch("second")
            for key in main_expected:
                self.assertEqual(b1.get(key), first_expected[key], f"first {key}")
                self.assertEqual(b2.get(key), second_expected[key], f"second {key}")
            reopened.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
