#!/usr/bin/env python3
"""Deterministic crash workers for device-state branch recovery tests."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from src.lsm_store import (  # noqa: E402
    FAULT_MERGE_PARTIAL,
    FAULT_WAL_COMPLETE_UNACKED,
    FAULT_WAL_PARTIAL,
)
from src.tape_scheduler import TapeScheduler  # noqa: E402


def setup_library(directory: str) -> None:
    db = TapeScheduler(directory)
    db.db_set("device/reader-07", "needs-calibration")
    db.db_set("device/reader-08", "available")
    db.db_set("other/key", "outside")
    db.flush()
    branch = db.create_device_branch("rehearsal")
    branch.put("device/reader-07", "available")
    branch.put("device/reader-08", "available")
    branch.flush()
    db.close()
    print("setup-complete")


def branch_write_partial(directory: str) -> None:
    db = TapeScheduler(directory)
    branch = db.get_device_branch("rehearsal")
    branch.store.wal.fault_point = FAULT_WAL_PARTIAL
    branch.put("device/torn", "must-not-appear")
    print("unexpected branch write completion", file=sys.stderr)
    sys.exit(94)


def branch_write_complete_unacked(directory: str) -> None:
    db = TapeScheduler(directory)
    branch = db.get_device_branch("rehearsal")
    branch.store.fault_point = FAULT_WAL_COMPLETE_UNACKED
    branch.put("device/reader-09", "complete-unacked")
    print("unexpected branch write completion", file=sys.stderr)
    sys.exit(95)


def merge_interrupted(directory: str) -> None:
    db = TapeScheduler(directory)
    for index in range(3):
        for item in range(8):
            db.db_set(
                f"merge-worker:seg-{index}:key-{item}",
                f"payload-{index}-{item}-" + ("x" * 128),
            )
        db.flush()
    # A merge of the main library while a branch baseline references the
    # old segments.
    db.compact(crash_point=FAULT_MERGE_PARTIAL)
    print("unexpected merge completion", file=sys.stderr)
    sys.exit(96)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "setup",
            "branch-write-partial",
            "branch-write-complete-unacked",
            "merge-interrupted",
        ],
    )
    args = parser.parse_args()
    if args.mode == "setup":
        setup_library(args.dir)
    elif args.mode == "branch-write-partial":
        branch_write_partial(args.dir)
    elif args.mode == "branch-write-complete-unacked":
        branch_write_complete_unacked(args.dir)
    elif args.mode == "merge-interrupted":
        merge_interrupted(args.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
