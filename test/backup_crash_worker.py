#!/usr/bin/env python3
"""Deterministic crash workers for online-backup recovery tests.

Each mode runs in its own process so an ``os._exit`` inside the backup copy
is followed by a genuinely fresh process reopening both the library and the
backup disk.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from src.backup import FAULT_BACKUP_PARTIAL  # noqa: E402
from src.lsm_store import FAULT_WAL_PARTIAL  # noqa: E402
from src.tape_scheduler import TapeScheduler  # noqa: E402


def build_library(library: str) -> None:
    db = TapeScheduler(library)
    db.configure_controller("C1", 400, ["D1", "D2"])
    assert db.reserve("BOOK-1", "D1", 1, 4, 250).accepted
    assert db.reserve("BOOK-2", "D2", 3, 100).accepted
    db.db_set("transcript/01", "first-generation-text")
    db.db_set("transcript/02", "another-generation-text")
    db.db_set("device/reader-07", "healthy")
    branch = db.create_device_branch("rehearsal")
    branch.put("device/reader-07", "needs-calibration")
    branch.flush()
    db.close()
    print("build-complete")


def first_backup(library: str, disk: str) -> None:
    db = TapeScheduler(library)
    job = db.register_backup("shift-a", disk, wait=True, timeout=120)
    if not job.complete:
        sys.exit(91)
    print("first-backup-complete")


def crashed_second_backup(library: str, disk: str) -> None:
    """Die after only part of the second backup reached the target disk."""
    db = TapeScheduler(library)
    db.db_set("transcript/01", "second-generation-text")
    db.cancel("BOOK-2")
    db.flush()
    db.compact()
    job = db.register_backup(
        "shift-b",
        disk,
        fault_point=FAULT_BACKUP_PARTIAL,
    )
    job._event.wait(30)
    # The fault uses os._exit, so reaching here means it did not fire.
    print("backup unexpectedly survived", file=sys.stderr)
    sys.exit(92)


def torn_wal_write(library: str, disk: str) -> None:
    """Leave a partially written WAL frame, then die before acknowledgement."""
    db = TapeScheduler(library)
    db.store.wal.fault_point = FAULT_WAL_PARTIAL
    db.db_set("transcript/torn", "must-never-be-backed-up")
    print("torn write unexpectedly completed", file=sys.stderr)
    sys.exit(93)


def backup_after_torn_wal(library: str, disk: str, name: str) -> None:
    """A fresh process must back up only whole, checksum-valid WAL records."""
    db = TapeScheduler(library)
    assert db.db_get("transcript/torn") is None
    job = db.register_backup(name, disk, wait=True, timeout=120)
    if not job.complete:
        sys.exit(94)
    print("post-torn-backup-complete")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--disk")
    parser.add_argument("--name")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "build",
            "first-backup",
            "crashed-second-backup",
            "torn-wal-write",
            "backup-after-torn-wal",
        ],
    )
    args = parser.parse_args()
    if args.mode == "build":
        build_library(args.dir)
    elif args.mode == "first-backup":
        first_backup(args.dir, args.disk)
    elif args.mode == "crashed-second-backup":
        crashed_second_backup(args.dir, args.disk)
    elif args.mode == "torn-wal-write":
        torn_wal_write(args.dir, args.disk)
    elif args.mode == "backup-after-torn-wal":
        backup_after_torn_wal(args.dir, args.disk, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
