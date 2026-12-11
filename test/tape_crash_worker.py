#!/usr/bin/env python3
"""Deterministic crash workers for the tape scheduler acceptance tests.

These modes intentionally call os._exit at recovery-relevant points.  They are
not part of the library API; the unittest harness launches this script in a
separate process from a fresh temporary library directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from src.lsm_store import (  # noqa: E402
    FAULT_MERGE_PARTIAL,
    FAULT_MERGE_BEFORE_COMMIT,
    FAULT_WAL_COMPLETE_UNACKED,
    FAULT_WAL_PARTIAL,
)
from src.tape_scheduler import TapeScheduler  # noqa: E402


def setup_library(directory: str) -> None:
    db = TapeScheduler(directory)
    db.configure_controller("C1", 400, ["D1", "D2"])

    active = db.reserve("KEEP-ACTIVE", "D1", start_slot=5, end_slot=5, bandwidth=100)
    assert active.accepted, active.message

    cancelled = db.reserve("KEEP-CANCELLED", "D2", 5, 100)
    assert cancelled.accepted, cancelled.message
    cancelled_result = db.cancel("KEEP-CANCELLED")
    assert cancelled_result.accepted, cancelled_result.message

    # Ordinary single-key data must survive a clean close as well.
    db.db_set("legacy:single-key", "ordinary-value-42")
    db.close()
    print("setup-complete")


def wal_partial(directory: str) -> None:
    db = TapeScheduler(directory)
    db.store.wal.fault_point = FAULT_WAL_PARTIAL
    result = db.reserve("PARTIAL-WAL", "D1", 6, 300)
    # The fault exits inside WAL append.  Reaching here means injection failed.
    print(f"unexpected reserve result: {result.code} {result.message}", file=sys.stderr)
    sys.exit(90)


def wal_complete_unacked(directory: str) -> None:
    db = TapeScheduler(directory)
    db.store.fault_point = FAULT_WAL_COMPLETE_UNACKED
    result = db.reserve("COMPLETE-UNACKED", "D1", 6, 300)
    print(f"unexpected reserve result: {result.code} {result.message}", file=sys.stderr)
    sys.exit(91)


def merge_interrupted(directory: str) -> None:
    db = TapeScheduler(directory)

    # Build several live SSTables in addition to the setup segments.
    for index in range(3):
        for item in range(8):
            db.store.put(
                f"merge-worker:seg-{index}:key-{item}",
                f"payload-{index}-{item}-" + ("x" * 128),
            )
        db.store.flush(force=True)

    db.compact(crash_point=FAULT_MERGE_PARTIAL)
    print("unexpected merge completion", file=sys.stderr)
    sys.exit(92)


def merge_before_commit(directory: str) -> None:
    db = TapeScheduler(directory)
    for index in range(2):
        for item in range(12):
            db.store.put(
                f"merge-commit:seg-{index}:key-{item}",
                f"commit-payload-{index}-{item}-" + ("q" * 96),
            )
        db.store.flush(force=True)

    # The complete merged temp file is durable, but the process exits before
    # rename/manifest commit.
    db.compact(crash_point=FAULT_MERGE_BEFORE_COMMIT)
    print("unexpected merge completion", file=sys.stderr)
    sys.exit(93)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "setup",
            "wal-partial",
            "wal-complete-unacked",
            "merge-interrupted",
            "merge-before-commit",
        ],
    )
    args = parser.parse_args()

    if args.mode == "setup":
        setup_library(args.dir)
    elif args.mode == "wal-partial":
        wal_partial(args.dir)
    elif args.mode == "wal-complete-unacked":
        wal_complete_unacked(args.dir)
    elif args.mode == "merge-interrupted":
        merge_interrupted(args.dir)
    elif args.mode == "merge-before-commit":
        merge_before_commit(args.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
