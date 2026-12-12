"""Acceptance tests for online backup and offline restore.

The scenario is the tape-archive handover: the successor machine only gets
the backup disk, never the live library directory.  The suite verifies that:

* a backup registers without closing the library and returns before the copy
  finishes;
* one completed backup restores the exact committed point at registration
  (controller config, active and cancelled reservations, ordinary key/values
  and every named branch's view);
* writes after registration stay in the live library or a later backup;
* two completed recovery points never overwrite each other and the second
  one adds at most 2 MiB to the backup disk for the 24 MiB representative
  workload, because unchanged 256 KiB records are deduplicated;
* library merge I/O stalls and backup-disk stalls do not block the other
  side, and long-lived read transactions keep their own opening snapshot;
* a crash mid-copy leaves the old backup restorable, the half backup
  unrestorable, and the name retryable; and
* a torn WAL tail is never included in a backup taken after reopening.

Run with::

    PYTHONPATH=/workspace python3 -I test/backup_acceptance.py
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
from typing import Any, Dict, Optional

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from src.backup import (  # noqa: E402
    BACKUPS_DIRECTORY,
    COMPLETION_NAME,
    DuplicateBackupError,
    IncompleteBackupError,
    RestoreTargetNotEmptyError,
    BackupManager,
)
from src.lsm_store import MergeGate  # noqa: E402
from src.tape_scheduler import TapeScheduler  # noqa: E402

WORKER = Path(__file__).resolve().parent / "backup_crash_worker.py"

KEY_COUNT = 96
VALUE_SIZE = 256 * 1024
TOTAL_WORKLOAD = KEY_COUNT * VALUE_SIZE  # 24 MiB
SECOND_BACKUP_BUDGET = 2 * 1024 * 1024


def run_worker(
    mode: str,
    directory: Path,
    *,
    disk: Optional[Path] = None,
    name: Optional[str] = None,
    timeout: float = 300.0,
) -> subprocess.CompletedProcess:
    command = [
        sys.executable,
        "-I",
        str(WORKER),
        "--dir",
        str(directory),
        "--mode",
        mode,
    ]
    if disk is not None:
        command.extend(["--disk", str(disk)])
    if name is not None:
        command.extend(["--name", name])
    return subprocess.run(
        command,
        cwd=str(WORKSPACE),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def durable_bytes(directory: Path) -> int:
    """Sum logical sizes of all non-temp files under one directory."""
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            if name.endswith(".tmp") or name.startswith("."):
                continue
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def incompressible_value(index: int, tag: str, size: int = VALUE_SIZE) -> str:
    """Deterministic high-entropy text, distinct for every (index, tag)."""
    seed = (index * 2654435761 + (len(tag) * 40503) + 7) & 0xFFFFFFFF
    alphabet = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )
    pieces = [f"{tag}|{index}|"]
    remaining = size - len(pieces[0])
    while remaining > 0:
        block = []
        for _ in range(min(remaining, 256)):
            seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
            block.append(alphabet[(seed >> 16) % len(alphabet)])
        pieces.append("".join(block))
        remaining -= len(block)
    return "".join(pieces)[:size]


class BackupRestoreCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="backup-core-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"
        self.disk = self.root / "backup-disk"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def _populate(self) -> TapeScheduler:
        db = TapeScheduler(self.library)
        db.configure_controller("C1", 400, ["D1", "D2"])
        self.assertTrue(db.reserve("BOOK-1", "D1", 1, 4, 250).accepted)
        self.assertTrue(db.reserve("BOOK-2", "D2", 3, 100).accepted)
        db.db_set("transcript/01", "first-generation")
        db.db_set("transcript/02", "sibling-generation")
        db.db_set("device/reader-07", "healthy")
        branch = db.create_device_branch("rehearsal")
        branch.put("device/reader-07", "needs-calibration")
        branch.put("device/reader-08", "available")
        return db

    def test_registration_returns_before_copy_finishes(self) -> None:
        db = self._populate()
        entered = threading.Event()
        release = threading.Event()

        def stall(phase: str, context: Dict[str, Any]) -> None:
            if phase == "object" and context.get("count") == 1:
                entered.set()
                release.wait(30)

        job = db.register_backup("shift-a", self.disk, stall_hook=stall)
        self.assertTrue(entered.wait(10), "background copy never started")
        # Registration has returned while the copy is still blocked.
        self.assertFalse(job.is_set())
        self.assertEqual(
            db.backup_status("shift-a", self.disk)["status"], "pending"
        )
        release.set()
        job.wait(30)
        self.assertTrue(job.complete)
        db.close()

    def test_restore_matches_committed_point_in_every_view(self) -> None:
        db = self._populate()
        tx_before = db.begin_read_transaction()
        job = db.register_backup("shift-a", self.disk)
        job.wait(60)

        # Everything written after registration must stay out of this backup.
        db.db_set("transcript/03", "after-registration")
        db.db_set("transcript/01", "overwritten-after")
        db.cancel("BOOK-2")
        db.reserve("BOOK-3", "D1", 9, 100)
        live_branch = db.get_device_branch("rehearsal")
        live_branch.put("device/reader-08", "branch-later")
        tx_after = db.begin_read_transaction()
        self.assertEqual(tx_before.reservation_status("BOOK-2"), "active")
        self.assertEqual(tx_after.reservation_status("BOOK-2"), "cancelled")
        db.close()

        target = self.root / "restored"
        restored = TapeScheduler.restore_backup("shift-a", self.disk, target)
        self.assertEqual(
            restored.controller_info("C1")["capacity_mbps"], 400
        )
        self.assertEqual(
            restored.controller_info("C1")["drive_ids"], ["D1", "D2"]
        )
        self.assertEqual(restored.reservation_status("BOOK-1"), "active")
        # BOOK-2 was still active at the registration point.
        self.assertEqual(restored.reservation_status("BOOK-2"), "active")
        self.assertIsNone(restored.reservation_status("BOOK-3"))
        booking = restored.get_reservation("BOOK-1")
        self.assertIsNotNone(booking)
        self.assertEqual(booking.bandwidth, 250)
        self.assertEqual(list(booking.slots), [1, 2, 3, 4])
        self.assertEqual(restored.db_get("transcript/01"), "first-generation")
        self.assertEqual(restored.db_get("transcript/02"), "sibling-generation")
        self.assertIsNone(restored.db_get("transcript/03"))
        self.assertEqual(restored.db_get("device/reader-07"), "healthy")

        branch = restored.get_device_branch("rehearsal")
        self.assertEqual(branch.get("device/reader-07"), "needs-calibration")
        self.assertEqual(branch.get("device/reader-08"), "available")

        # The restored library is fully usable, including branches.
        restored.reserve("BOOK-4", "D2", 7, 80)
        restored.db_set("transcript/04", "post-restore")
        branch.put("device/reader-09", "post-restore")
        self.assertEqual(restored.reservation_status("BOOK-4"), "active")
        self.assertEqual(branch.get("device/reader-09"), "post-restore")
        tx = restored.begin_read_transaction()
        self.assertEqual(tx.reservation_status("BOOK-1"), "active")
        tx.close()
        restored.close()

        # Reopening the restored library again keeps every view.
        again = TapeScheduler(target)
        self.assertEqual(again.reservation_status("BOOK-4"), "active")
        self.assertEqual(again.db_get("transcript/04"), "post-restore")
        self.assertEqual(
            again.get_device_branch("rehearsal").get("device/reader-09"),
            "post-restore",
        )
        again.close()

    def test_completed_names_never_overwrite_and_both_restore(self) -> None:
        db = self._populate()
        db.register_backup("shift-a", self.disk).wait(60)

        db.db_set("transcript/01", "second-generation")
        db.cancel("BOOK-2")
        db.register_backup("shift-b", self.disk).wait(60)

        with self.assertRaises(DuplicateBackupError):
            db.register_backup("shift-a", self.disk)
        with self.assertRaises(DuplicateBackupError):
            db.register_backup("shift-b", self.disk)

        names = sorted(item["name"] for item in db.list_backups(self.disk))
        self.assertEqual(names, ["shift-a", "shift-b"])
        db.close()

        first = TapeScheduler.restore_backup(
            "shift-a", self.disk, self.root / "restore-a"
        )
        self.assertEqual(first.db_get("transcript/01"), "first-generation")
        self.assertEqual(first.reservation_status("BOOK-2"), "active")
        first.close()

        second = TapeScheduler.restore_backup(
            "shift-b", self.disk, self.root / "restore-b"
        )
        self.assertEqual(second.db_get("transcript/01"), "second-generation")
        self.assertEqual(second.reservation_status("BOOK-2"), "cancelled")
        # Cancelled IDs are retained forever.
        cancelled = second.get_reservation("BOOK-2")
        self.assertIsNotNone(cancelled)
        self.assertEqual(cancelled.status, "cancelled")
        second.close()

    def test_restore_requires_empty_directory(self) -> None:
        db = self._populate()
        db.register_backup("shift-a", self.disk).wait(60)
        db.close()

        occupied = self.root / "occupied"
        occupied.mkdir()
        (occupied / "sentinel").write_text("x")
        with self.assertRaises(RestoreTargetNotEmptyError):
            TapeScheduler.restore_backup("shift-a", self.disk, occupied)

    def test_unknown_and_incomplete_names_are_not_restorable(self) -> None:
        db = self._populate()
        db.register_backup("shift-a", self.disk).wait(60)
        db.close()
        manager = BackupManager(self.disk)
        with self.assertRaises(Exception):
            manager.restore("missing", self.root / "never")

    def test_pending_name_from_a_dead_process_is_retryable(self) -> None:
        manager = BackupManager(self.disk)
        manager.ensure_root()
        stale = manager.backup_directory("retry-me")
        stale.mkdir(parents=True)
        (stale / "status.json").write_text('{"status": "pending"}')
        self.assertFalse(manager.is_complete("retry-me"))
        self.assertEqual(manager.list_backups(), [])

        db = self._populate()
        job = db.register_backup("retry-me", self.disk)
        job.wait(60)
        self.assertTrue(job.complete)
        self.assertEqual(
            [item["name"] for item in db.list_backups(self.disk)],
            ["retry-me"],
        )
        db.close()

        restored = TapeScheduler.restore_backup(
            "retry-me", self.disk, self.root / "restored"
        )
        self.assertEqual(restored.db_get("transcript/01"), "first-generation")
        restored.close()

    def test_backup_directory_must_live_outside_the_library(self) -> None:
        db = self._populate()
        with self.assertRaises(Exception):
            db.register_backup("inside", self.library / "backups")
        db.close()


class TwoGenerationFootprintTests(unittest.TestCase):
    """The two-recovery-point scenario with the 2 MiB space budget."""

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="backup-space-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"
        self.disk = self.root / "backup-disk"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def _load_transcripts(self, db: TapeScheduler, tag: str) -> Dict[str, str]:
        values: Dict[str, str] = {}
        for index in range(KEY_COUNT):
            key = f"transcript/check-{index:03d}"
            value = incompressible_value(index, tag)
            values[key] = value
            db.db_set(key, value)
        return values

    def test_second_recovery_point_adds_at_most_two_mebibytes(self) -> None:
        db = TapeScheduler(self.library)
        db.configure_controller("C1", 400, ["D1", "D2"])
        first_generation = self._load_transcripts(db, "gen-1")
        db.reserve("BOOK-1", "D1", 1, 4, 250)
        db.reserve("BOOK-2", "D2", 3, 100)
        db.reserve("BOOK-3", "D1", 8, 150)
        db.db_set("device/reader-07", "healthy")
        db.db_set("device/reader-08", "available")
        branch = db.create_device_branch("rehearsal")
        branch.put("device/reader-07", "needs-calibration")
        db.flush()
        db.compact()
        branch.flush()

        db.register_backup("shift-a", self.disk).wait(300)
        first_size = durable_bytes(self.disk)
        self.assertGreaterEqual(first_size, TOTAL_WORKLOAD - 64 * 1024)

        # The shift changes: two equal-length replacements, one cancellation,
        # and a full LSM merge of the live library.
        replacement_1 = incompressible_value(0, "gen-2")
        replacement_2 = incompressible_value(1, "gen-2")
        self.assertEqual(len(replacement_1), len(first_generation["transcript/check-000"]))
        db.db_set("transcript/check-000", replacement_1)
        db.db_set("transcript/check-001", replacement_2)
        db.cancel("BOOK-2")
        db.db_set("device/reader-08", "offline")
        branch.put("device/reader-08", "branch-offline")
        db.flush()
        db.compact()
        branch.compact()

        db.register_backup("shift-b", self.disk).wait(300)
        second_size = durable_bytes(self.disk)
        delta = second_size - first_size
        self.assertLessEqual(
            delta,
            SECOND_BACKUP_BUDGET,
            f"second backup added {delta} bytes ({delta / 1024 / 1024:.2f} MiB); "
            f"budget {SECOND_BACKUP_BUDGET}",
        )
        db.close()

        # "Pull the live disk": both points restore from the backup disk only.
        restore_a = self.root / "restore-a"
        restore_b = self.root / "restore-b"
        db_a = TapeScheduler.restore_backup("shift-a", self.disk, restore_a)
        db_b = TapeScheduler.restore_backup("shift-b", self.disk, restore_b)

        for index in range(KEY_COUNT):
            key = f"transcript/check-{index:03d}"
            self.assertEqual(db_a.db_get(key), first_generation[key], key)
        self.assertEqual(
            db_b.db_get("transcript/check-000"), replacement_1
        )
        self.assertEqual(
            db_b.db_get("transcript/check-001"), replacement_2
        )
        for index in range(2, KEY_COUNT):
            key = f"transcript/check-{index:03d}"
            self.assertEqual(db_b.db_get(key), first_generation[key], key)

        self.assertEqual(db_a.reservation_status("BOOK-2"), "active")
        self.assertEqual(db_b.reservation_status("BOOK-2"), "cancelled")
        self.assertEqual(db_b.reservation_status("BOOK-1"), "active")
        # Slot 3 carries BOOK-1 (250 over slots 1-4) plus BOOK-2 (100); after
        # the cancellation only BOOK-1's 250 remains.
        self.assertEqual(
            db_a.controller_bandwidth("C1", 3), 250 + 100
        )
        self.assertEqual(db_b.controller_bandwidth("C1", 3), 250)

        for restored in (db_a, db_b):
            view = restored.get_device_branch("rehearsal")
            self.assertEqual(view.get("device/reader-07"), "needs-calibration")
            view.put("device/reader-07", "post-restore-write")
            self.assertEqual(view.get("device/reader-07"), "post-restore-write")
            restored.reserve(
                f"NEW-{id(restored)}", "D1", 20, 50
            )
            self.assertEqual(
                restored.reservation_status(f"NEW-{id(restored)}"), "active"
            )
            restored.close()

        # The two restored libraries are independent of each other.
        again_a = TapeScheduler(restore_a)
        again_b = TapeScheduler(restore_b)
        self.assertEqual(
            again_a.get_device_branch("rehearsal").get("device/reader-07"),
            "post-restore-write",
        )
        self.assertEqual(
            again_b.get_device_branch("rehearsal").get("device/reader-07"),
            "post-restore-write",
        )
        again_a.close()
        again_b.close()


class ConcurrencyAndStallTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="backup-stall-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"
        self.disk = self.root / "backup-disk"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_backup_registers_while_library_merge_io_is_paused(self) -> None:
        db = TapeScheduler(self.library, lsm_threshold=4000)
        db.configure_controller("C1", 400, ["D1"])
        for index in range(12):
            db.db_set(f"device/pad-{index}", "z" * 900)
        db.flush()
        db.create_device_branch("rehearsal")
        db.db_set("device/reader-07", "before-merge")
        db.flush()

        gate = MergeGate()
        gate.pause()
        merge_thread, active_gate = db.start_compaction(gate=gate)
        self.assertTrue(active_gate.wait_until_blocked(timeout=10))

        # The merge is stuck in disk I/O; registration must still capture a
        # consistent committed point and return without waiting for the merge.
        job = db.register_backup("during-merge", self.disk)
        job.wait(60)
        self.assertTrue(job.complete)

        # The backup holds the pre-remap state; live writes keep working.
        db.db_set("device/reader-07", "during-backup")
        self.assertTrue(db.reserve("BOOK-X", "D1", 5, 100).accepted)

        active_gate.resume()
        merge_thread.join(timeout=30)
        self.assertFalse(merge_thread.is_alive())
        db.close()

        restored = TapeScheduler.restore_backup(
            "during-merge", self.disk, self.root / "restored"
        )
        self.assertEqual(
            restored.db_get("device/reader-07"), "before-merge"
        )
        self.assertIsNone(restored.reservation_status("BOOK-X"))
        self.assertEqual(
            restored.get_device_branch("rehearsal").get("device/pad-0"),
            "z" * 900,
        )
        restored.close()

    def test_stalled_backup_disk_never_blocks_live_writes(self) -> None:
        db = TapeScheduler(self.library)
        db.configure_controller("C1", 400, ["D1"])
        db.reserve("BOOK-1", "D1", 1, 100)
        db.db_set("device/reader-07", "healthy")
        branch = db.create_device_branch("rehearsal")
        branch.put("device/reader-07", "baseline-branch-state")

        entered = threading.Event()
        release = threading.Event()

        def stall(phase: str, context: Dict[str, Any]) -> None:
            if phase == "object" and context.get("count") == 1:
                entered.set()
                release.wait(60)

        job = db.register_backup("stalled", self.disk, stall_hook=stall)
        self.assertTrue(entered.wait(10))

        # While the target disk is stalled, every live commitment path works.
        tx_first = db.begin_read_transaction()
        result = db.reserve("BOOK-2", "D1", 2, 150)
        self.assertTrue(result.accepted, result.message)
        db.db_set("device/reader-07", "official-state")
        branch.put("device/reader-07", "branch-state")
        db.db_set("ordinary/key", "value")
        tx_second = db.begin_read_transaction()

        self.assertEqual(tx_first.reservation_status("BOOK-2"), None)
        self.assertEqual(tx_second.reservation_status("BOOK-2"), "active")
        self.assertEqual(
            tx_second.controller_bandwidth("C1", 2), 150
        )
        self.assertEqual(db.db_get("device/reader-07"), "official-state")
        self.assertEqual(branch.get("device/reader-07"), "branch-state")
        # Both transactions keep their own opening point while the copy stalls.
        time.sleep(0.05)
        self.assertEqual(tx_first.reservation_status("BOOK-2"), None)
        self.assertEqual(tx_second.reservation_status("BOOK-2"), "active")
        tx_first.close()
        tx_second.close()

        release.set()
        job.wait(60)
        self.assertTrue(job.complete)
        db.close()

        restored = TapeScheduler.restore_backup(
            "stalled", self.disk, self.root / "restored"
        )
        self.assertIsNone(restored.reservation_status("BOOK-2"))
        # ordinary/key and the branch overwrite were both committed after
        # registration: they stay in the live library only.
        self.assertIsNone(restored.db_get("ordinary/key"))
        restored_branch = restored.get_device_branch("rehearsal")
        # The branch's pre-registration state is part of the recovery point.
        self.assertEqual(
            restored_branch.get("device/reader-07"), "baseline-branch-state"
        )
        # The restored branch is nevertheless live and writable.
        restored_branch.put("device/reader-07", "restored-branch-write")
        self.assertEqual(
            restored_branch.get("device/reader-07"), "restored-branch-write"
        )
        restored.close()


class CrashRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="backup-crash-")
        self.root = Path(self._temp.name)
        self.library = self.root / "library"
        self.disk = self.root / "backup-disk"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_half_backup_unrestorable_old_backup_safe_name_retryable(self) -> None:
        build = run_worker("build", self.library)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        first = run_worker(
            "first-backup", self.library, disk=self.disk
        )
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)

        crashed = run_worker(
            "crashed-second-backup", self.library, disk=self.disk
        )
        self.assertNotEqual(0, crashed.returncode, crashed.stdout + crashed.stderr)

        # The old completed backup is untouched and still restores.
        old_restore = self.root / "restore-old"
        old_db = TapeScheduler.restore_backup(
            "shift-a", self.disk, old_restore
        )
        self.assertEqual(
            old_db.db_get("transcript/01"), "first-generation-text"
        )
        self.assertEqual(old_db.reservation_status("BOOK-2"), "active")
        old_db.close()

        # The half backup has no completion marker and cannot be restored.
        manager = BackupManager(self.disk)
        staging = self.disk / BACKUPS_DIRECTORY / "shift-b"
        self.assertTrue(staging.is_dir())
        self.assertFalse((staging / COMPLETION_NAME).exists())
        with self.assertRaises(IncompleteBackupError):
            manager.restore("shift-b", self.root / "restore-half")

        # A fresh process retries the same name against the same backup disk.
        retry = TapeScheduler(self.library)
        job = retry.register_backup("shift-b", self.disk)
        job.wait(300)
        self.assertTrue(job.complete)
        retry.close()

        new_restore = self.root / "restore-new"
        new_db = TapeScheduler.restore_backup(
            "shift-b", self.disk, new_restore
        )
        self.assertEqual(
            new_db.db_get("transcript/01"), "second-generation-text"
        )
        self.assertEqual(new_db.reservation_status("BOOK-2"), "cancelled")
        self.assertEqual(
            new_db.get_device_branch("rehearsal").get("device/reader-07"),
            "needs-calibration",
        )
        new_db.close()

        # The first recovery point still restores correctly afterwards.
        old_db = TapeScheduler.restore_backup(
            "shift-a", self.disk, self.root / "restore-old-2"
        )
        self.assertEqual(
            old_db.db_get("transcript/01"), "first-generation-text"
        )
        old_db.close()

    def test_torn_wal_tail_never_enters_a_later_backup(self) -> None:
        build = run_worker("build", self.library)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)

        torn = run_worker("torn-wal-write", self.library, disk=self.disk)
        self.assertNotEqual(0, torn.returncode, torn.stdout + torn.stderr)

        # Reopen proves the torn frame was discarded, then back up.
        check = TapeScheduler(self.library)
        self.assertIsNone(check.db_get("transcript/torn"))
        check.close()

        later = run_worker(
            "backup-after-torn-wal",
            self.library,
            disk=self.disk,
            name="post-torn",
        )
        self.assertEqual(later.returncode, 0, later.stdout + later.stderr)

        restored = TapeScheduler.restore_backup(
            "post-torn", self.disk, self.root / "restored"
        )
        self.assertIsNone(restored.db_get("transcript/torn"))
        self.assertEqual(
            restored.db_get("transcript/01"), "first-generation-text"
        )
        self.assertEqual(restored.reservation_status("BOOK-1"), "active")
        restored.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
