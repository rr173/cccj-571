#!/usr/bin/env python3
"""Deterministic crash workers for proof-group recovery tests.

These modes intentionally call os._exit at recovery-relevant points, exactly
like the tape/branch crash workers.  The unittest harness launches this script
in a separate process against a fresh temporary library directory.
"""

from __future__ import annotations

import argparse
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
    # Register first, then write one submission that the east group signs.
    # The total group deliberately leaves it pending for later crash tests.
    db.register_proof_group("all", "proof/")
    db.register_proof_group("east", "proof/east/")
    db.db_set("proof/east/a", "baseline-jia")
    group = db.get_proof_group("east")
    batch = group.claim(10)
    assert batch, "expected the setup submission to be pending"
    assert group.ack(batch).accepted
    db.db_set("ordinary/key", "kept-outside-groups")
    db.close()
    print("setup-complete")


def submission_partial(directory: str) -> None:
    db = TapeScheduler(directory)
    db.store.wal.fault_point = FAULT_WAL_PARTIAL
    db.db_set("proof/east/a", "torn-submission")
    print("unexpected submission completion", file=sys.stderr)
    sys.exit(80)


def submission_complete_unacked(directory: str) -> None:
    db = TapeScheduler(directory)
    db.store.fault_point = FAULT_WAL_COMPLETE_UNACKED
    db.db_set("proof/east/a", "durable-unacked")
    print("unexpected submission completion", file=sys.stderr)
    sys.exit(81)


def ack_partial(directory: str) -> None:
    db = TapeScheduler(directory)
    group = db.get_proof_group("east")
    batch = group.claim(10)
    assert batch, "expected one pending submission from the setup worker"
    db.store.wal.fault_point = FAULT_WAL_PARTIAL
    group.ack(batch)
    print("unexpected ack completion", file=sys.stderr)
    sys.exit(82)


def ack_complete_unacked(directory: str) -> None:
    db = TapeScheduler(directory)
    group = db.get_proof_group("east")
    batch = group.claim(10)
    assert batch, "expected one pending submission"
    db.store.fault_point = FAULT_WAL_COMPLETE_UNACKED
    group.ack(batch)
    print("unexpected ack completion", file=sys.stderr)
    sys.exit(83)


def merge_interrupted(directory: str) -> None:
    db = TapeScheduler(directory)
    for index in range(3):
        for item in range(6):
            db.db_set(
                f"proof/merge/key-{item}",
                f"payload-{index}-{item}-" + ("x" * 128),
            )
        db.flush()
    db.compact(crash_point=FAULT_MERGE_PARTIAL)
    print("unexpected merge completion", file=sys.stderr)
    sys.exit(84)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "setup",
            "submission-partial",
            "submission-complete-unacked",
            "ack-partial",
            "ack-complete-unacked",
            "merge-interrupted",
        ],
    )
    args = parser.parse_args()
    if args.mode == "setup":
        setup_library(args.dir)
    elif args.mode == "submission-partial":
        submission_partial(args.dir)
    elif args.mode == "submission-complete-unacked":
        submission_complete_unacked(args.dir)
    elif args.mode == "ack-partial":
        ack_partial(args.dir)
    elif args.mode == "ack-complete-unacked":
        ack_complete_unacked(args.dir)
    elif args.mode == "merge-interrupted":
        merge_interrupted(args.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
