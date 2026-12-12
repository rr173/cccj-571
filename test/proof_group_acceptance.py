"""Acceptance tests for prefix-scoped proof-group acknowledgement.

The feature lets several proof-reading groups subscribe to overlapping
``proof/`` key prefixes, keep per-group signed baselines, claim and
acknowledge submissions in one process-wide commit order, and reclaim disk
space while some groups stay offline.

Run with::

    PYTHONPATH=/workspace python3 -m unittest test.proof_group_acceptance -v
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import List, Tuple

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from src.lsm_store import MergeGate  # noqa: E402
from src.tape_scheduler import (  # noqa: E402
    DuplicateProofGroupError,
    InvalidProofGroupError,
    ProofGroupNotFoundError,
    StaleProofBatchError,
    TapeScheduler,
)

WORKER = Path(__file__).resolve().parent / "proof_group_crash_worker.py"

MEBIBYTE = 1024 * 1024
TRANSCRIPT_SIZE = 256 * 1024


def run_worker(mode: str, directory: Path, timeout: float = 120.0):
    return subprocess.run(
        [sys.executable, "-I", str(WORKER), "--dir", str(directory), "--mode", mode],
        cwd=str(WORKSPACE),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def durable_bytes(directory: Path) -> int:
    """Sum logical sizes of all persistent files under one directory."""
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


def incompressible_text(index: int, tag: str, size: int = TRANSCRIPT_SIZE) -> str:
    """Deterministic printable-ASCII text that compresses essentially to zero."""
    seed = (index * 2654435761 + len(tag) * 40503 + size) & 0xFFFFFFFF
    alphabet = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        "!#$%&()*+,-./:;<=>?@[]^_{|}~"
    )
    chunks: List[str] = []
    remaining = size
    while remaining:
        block = []
        for _ in range(min(remaining, 256)):
            seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
            block.append(alphabet[(seed >> 16) % len(alphabet)])
        chunks.append("".join(block))
        remaining -= len(block)
    body = "".join(chunks)[:size]
    prefix = f"{tag}-{index}-"
    return (prefix + body)[:size]


class ProofGroupBasicTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="proof-basic-")
        self.library = Path(self._temp.name) / "library"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_registration_baseline_and_commit_ordered_delivery(self) -> None:
        db = TapeScheduler(self.library)
        # Existing matching keys become the initial signed baseline.
        db.db_set("proof/east/a", "old-jia")
        db.db_set("proof/west/b", "west-old")
        total = db.register_proof_group("total", "proof/")
        east = db.register_proof_group("east", "proof/east/")
        room = db.register_proof_group("room", "proof/east/1/")

        with total.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/a"), "old-jia")
            self.assertEqual(tx.get_baseline("proof/west/b"), "west-old")
            self.assertEqual(tx.pending_count(), 0)
        with east.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/a"), "old-jia")
            self.assertIsNone(tx.get_baseline("proof/west/b"))
        with room.begin_read_transaction() as tx:
            self.assertEqual(tx.baseline(), {})

        # 甲, 乙, 甲 through the ordinary key/value interface.  Identical
        # repeated content still produces a distinct submission each time.
        ids = []
        ids.append(db.db_set("proof/east/a", "jia-1"))
        ids.append(db.db_set("proof/east/b", "yi"))
        ids.append(db.db_set("proof/east/a", "jia-1"))
        self.assertEqual(len(set(ids)), 3)

        with east.begin_read_transaction() as tx:
            pending = tx.claim(10)
            self.assertEqual([item.commit_id for item in pending], ids)
            self.assertEqual(pending[0].key, "proof/east/a")
            self.assertEqual(pending[0].value, "jia-1")
            self.assertEqual(pending[1].key, "proof/east/b")
        with room.begin_read_transaction() as tx:
            # Nothing written beneath the more specific prefix.
            self.assertEqual(tx.claim(10), [])
        with total.begin_read_transaction() as tx:
            self.assertEqual([item.commit_id for item in tx.claim(10)], ids)

        # Claiming does not advance progress.
        again = east.claim(2)
        self.assertEqual([item.commit_id for item in again], ids[:2])
        with east.begin_read_transaction() as tx:
            self.assertEqual(tx.pending_count(), 3)
        db.close()

    def test_overlapping_groups_advance_independently(self) -> None:
        db = TapeScheduler(self.library)
        # Both groups start from the same signed 甲 baseline.
        db.db_set("proof/east/a", "jia")
        day = db.register_proof_group("day", "proof/")
        night = db.register_proof_group("night", "proof/east/")

        # Then 乙 (a new key) and 甲 (an overwrite) arrive in that order.
        db.db_set("proof/east/b", "yi")
        db.db_set("proof/east/a", "jia-2")

        day.ack(day.claim(10))
        night_batch = night.claim(10)
        # Night signs only the first submission (乙).
        self.assertTrue(night.ack(night_batch[:1]).accepted)

        db.flush()
        self.assertIsNotNone(db.compact())

        with day.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/a"), "jia-2")
            self.assertEqual(tx.get_baseline("proof/east/b"), "yi")
            self.assertEqual(tx.pending_count(), 0)
        with night.begin_read_transaction() as tx:
            # The 甲 overwrite is still unsigned; its baseline stays at 甲.
            self.assertEqual(tx.get_baseline("proof/east/a"), "jia")
            # 乙 was the first signed submission, so its baseline is 乙.
            self.assertEqual(tx.get_baseline("proof/east/b"), "yi")
            remaining = tx.claim(10)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0].key, "proof/east/a")
            self.assertEqual(remaining[0].value, "jia-2")
        db.close()

    def test_new_key_invisible_until_signed(self) -> None:
        db = TapeScheduler(self.library)
        group = db.register_proof_group("g", "proof/east/")
        db.db_set("proof/east/new", "first-version")
        with group.begin_read_transaction() as tx:
            self.assertIsNone(tx.get_baseline("proof/east/new"))
            pending = tx.claim(5)
            self.assertEqual(len(pending), 1)
        self.assertTrue(group.ack(group.claim(5)).accepted)
        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/new"), "first-version")
        # A later overwrite does not change the signed baseline until acked.
        db.db_set("proof/east/new", "second-version")
        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/new"), "first-version")
            self.assertEqual(tx.pending_count(), 1)
        db.close()

    def test_registration_validation_and_unknown_group(self) -> None:
        db = TapeScheduler(self.library)
        db.register_proof_group("g", "proof/east/")
        with self.assertRaises(DuplicateProofGroupError):
            db.register_proof_group("g", "proof/east/")
        for bad in ("east/", "/proof/east", "proof", "other/", "", 123):
            with self.assertRaises(InvalidProofGroupError):
                db.register_proof_group(f"g-{bad!r}", bad)
        with self.assertRaises(ProofGroupNotFoundError):
            db.get_proof_group("missing")
        self.assertEqual(db.list_proof_groups(), ["g"])
        db.close()

    def test_stale_duplicate_and_wrong_group_batches_do_not_advance(self) -> None:
        db = TapeScheduler(self.library)
        group = db.register_proof_group("g", "proof/east/")
        db.register_proof_group("o", "proof/west/")
        ids = [db.db_set("proof/east/a", f"v-{i}") for i in range(4)]

        batch = group.claim(2)
        self.assertTrue(group.ack(batch).accepted)
        # The same batch is now a duplicate behind the new head.
        stale = group.ack(batch)
        self.assertFalse(stale.accepted)
        self.assertEqual(stale.code, "STALE_BATCH")
        with self.assertRaises(StaleProofBatchError):
            db.acknowledge_proof_batch_strict(
                "g", [item.as_tuple() for item in batch]
            )

        # Reordering the current head is rejected.
        head = group.claim(2)
        reordered = list(reversed(head))
        self.assertFalse(group.ack(reordered).accepted)

        # A key from another group's prefix is a wrong-group error.  Use a
        # real committed (key, id, text) triple so prefix validation fails
        # before version validation can.
        west_id = db.db_set("proof/west/x", "nope")
        foreign = [("proof/west/x", west_id, "nope")]
        with self.assertRaises(InvalidProofGroupError):
            group.ack(foreign)
        # Signing through a handle for a group that was never registered fails
        # at group lookup, before any batch is inspected.
        with self.assertRaises(ProofGroupNotFoundError):
            db.acknowledge_proof_batch(
                "never-registered", [("proof/west/x", west_id, "nope")]
            )
        # Fabricated triples are invalid rather than silently accepted.
        with self.assertRaises(InvalidProofGroupError):
            group.ack([("proof/east/a", 999_999, "never-existed")])

        # None of the failed attempts changed the queue.
        with group.begin_read_transaction() as tx:
            self.assertEqual(
                [item.commit_id for item in tx.claim(10)], ids[2:]
            )
        # Empty batches and bad shapes are rejected.
        with self.assertRaises(InvalidProofGroupError):
            group.ack([])
        with self.assertRaises(InvalidProofGroupError):
            group.ack([("only", "two")])
        db.close()

    def test_claim_limit_validation(self) -> None:
        db = TapeScheduler(self.library)
        group = db.register_proof_group("g", "proof/")
        db.db_set("proof/a", "v")
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(Exception):
                group.claim(bad)
        # Fewer pending than the limit returns the whole queue.
        self.assertEqual(len(group.claim(5)), 1)
        db.close()

    def test_identifier_stable_across_groups_merge_and_reopen(self) -> None:
        db = TapeScheduler(self.library)
        g1 = db.register_proof_group("g1", "proof/")
        g2 = db.register_proof_group("g2", "proof/east/")
        commit_id = db.db_set("proof/east/a", "shared")
        for group in (g1, g2):
            entries = group.claim(5)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].commit_id, commit_id)
        db.flush()
        db.compact()
        for group in (g1, g2):
            entries = group.claim(5)
            self.assertEqual(entries[0].commit_id, commit_id)
        db.close()

        reopened = TapeScheduler(self.library)
        entries = reopened.get_proof_group("g2").claim(5)
        self.assertEqual(entries[0].commit_id, commit_id)
        reopened.close()


class ProofSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="proof-tx-")
        self.library = Path(self._temp.name) / "library"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_transactions_hold_their_commit_point(self) -> None:
        db = TapeScheduler(self.library)
        group = db.register_proof_group("g", "proof/")
        db.db_set("proof/a", "one")
        tx_before = group.begin_read_transaction()

        db.db_set("proof/a", "two")
        tx_mid = group.begin_read_transaction()
        group.ack(group.claim(1))
        tx_after_ack = group.begin_read_transaction()

        db.db_set("proof/a", "three")
        group.ack(group.claim(1))

        self.assertEqual(tx_before.pending_count(), 1)
        self.assertEqual(tx_before.claim(5)[0].value, "one")
        self.assertIsNone(tx_before.get_baseline("proof/a"))

        self.assertEqual(tx_mid.pending_count(), 2)
        self.assertEqual(
            [item.value for item in tx_mid.claim(5)], ["one", "two"]
        )
        self.assertIsNone(tx_mid.get_baseline("proof/a"))

        self.assertEqual(tx_after_ack.pending_count(), 1)
        self.assertEqual(tx_after_ack.get_baseline("proof/a"), "one")
        self.assertEqual(tx_after_ack.claim(5)[0].value, "two")

        tx_before.close()
        with self.assertRaises(Exception):
            tx_before.get_baseline("proof/a")
        db.close()

    def test_two_transactions_around_ack_see_own_lists(self) -> None:
        db = TapeScheduler(self.library)
        group = db.register_proof_group("g", "proof/")
        ids = [db.db_set("proof/a", f"v{i}") for i in range(3)]
        first = group.begin_read_transaction()
        group.ack(group.claim(2))
        second = group.begin_read_transaction()

        self.assertEqual(
            [item.commit_id for item in first.claim(10)], ids
        )
        self.assertEqual(
            [item.commit_id for item in second.claim(10)], ids[2:]
        )
        self.assertEqual(second.get_baseline("proof/a"), "v1")
        db.close()


class ProofConcurrentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="proof-conc-")
        self.library = Path(self._temp.name) / "library"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_concurrent_registration_and_submissions_share_one_order(self) -> None:
        db = TapeScheduler(self.library)
        errors: List[BaseException] = []

        # Coordinate the exact interleaving from the test thread: registration
        # and submission commits still run on separate worker threads, but
        # their relative commit order is fully deterministic.
        east_turn = threading.Event()
        total_turn = threading.Event()
        writer_turn = threading.Event()

        def register_total() -> None:
            try:
                total_turn.wait(timeout=10)
                db.register_proof_group("proof", "proof/")
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        def register_east() -> None:
            try:
                east_turn.wait(timeout=10)
                db.register_proof_group("proof-east", "proof/east/")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def write() -> None:
            try:
                writer_turn.wait(timeout=10)
                for i in range(40):
                    db.db_set("proof/east/a", f"w{i}")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=register_east),
            threading.Thread(target=register_total),
            threading.Thread(target=write),
        ]
        for thread in threads:
            thread.start()

        # One submission, then east registration, then more submissions, then
        # the total registration, then the rest.  All later commits are shared
        # by both groups, so an overlap with a single global order is certain.
        first_id = db.db_set("proof/east/a", "seed")
        east_turn.set()
        threads[0].join(timeout=10)
        middle_ids = [db.db_set("proof/east/a", f"m{i}") for i in range(5)]
        total_turn.set()
        threads[1].join(timeout=10)
        writer_turn.set()
        for thread in threads[2:]:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

        east = db.get_proof_group("proof-east")
        total = db.get_proof_group("proof")
        east_ids = [item.commit_id for item in east.claim(100)]
        total_ids = [item.commit_id for item in total.claim(100)]
        self.assertEqual(sorted(east_ids), east_ids)
        self.assertEqual(sorted(total_ids), total_ids)

        # The total group registered last.  Everything committed before that
        # point (the seed and the middle writes) is part of its signed
        # baseline, while the east group registered earlier and still has the
        # middle writes queued.
        with total.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/a"), "m4")
        for commit_id in middle_ids:
            self.assertIn(commit_id, east_ids)
            self.assertNotIn(commit_id, total_ids)

        # The writer's 40 commits start after both registrations, so they are
        # pending in both queues in the exact same global commit order.
        self.assertGreater(len(total_ids), 0)
        self.assertEqual(set(total_ids), set(total_ids) & set(east_ids))
        east_order = [
            commit for commit in east_ids if commit in set(total_ids)
        ]
        self.assertEqual(east_order, total_ids)
        db.close()

    def test_one_of_two_competing_batches_wins(self) -> None:
        db = TapeScheduler(self.library)
        group = db.register_proof_group("g", "proof/")
        ids = [db.db_set("proof/a", f"v{i}") for i in range(6)]
        tx1 = group.begin_read_transaction()
        tx2 = group.begin_read_transaction()
        short_batch = tx1.claim(2)
        long_batch = tx2.claim(4)

        outcomes = []
        barrier = threading.Barrier(2)

        def sign(batch) -> None:
            barrier.wait()
            outcomes.append(group.ack(batch).accepted)

        threads = [
            threading.Thread(target=sign, args=(short_batch,)),
            threading.Thread(target=sign, args=(long_batch,)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(sorted(outcomes), [False, True])

        with group.begin_read_transaction() as tx:
            remaining = [item.commit_id for item in tx.claim(10)]
        if remaining == ids[2:]:
            winner_length = 2
        else:
            self.assertEqual(remaining, ids[4:])
            winner_length = 4
        # The loser's exact batch can never succeed afterwards.
        loser = long_batch if winner_length == 2 else short_batch
        self.assertFalse(group.ack(loser).accepted)
        # The rest can still be drained.
        self.assertTrue(group.ack(group.claim(10)).accepted)
        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.pending_count(), 0)
            self.assertEqual(tx.get_baseline("proof/a"), "v5")
        db.close()


class ProofMergePauseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="proof-merge-")
        self.library = Path(self._temp.name) / "library"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_reads_writes_and_acks_finish_while_merge_io_paused(self) -> None:
        db = TapeScheduler(self.library, lsm_threshold=10_000)
        group = db.register_proof_group("g", "proof/")
        for index in range(6):
            db.db_set(f"proof/pad-{index}", "p" * 900)
        db.flush()
        db.db_set("proof/keep", "before")
        initial_pending = len(group.claim(100))
        tx_old = group.begin_read_transaction()
        # Sign everything up to and including "keep", then open a snapshot
        # whose signed baseline contains the "before" text.
        self.assertTrue(group.ack(group.claim(100)).accepted)
        tx_signed = group.begin_read_transaction()

        gate = MergeGate()
        gate.pause()
        worker, active_gate = db.start_compaction(gate=gate)
        self.assertTrue(active_gate.wait_until_blocked(timeout=5))
        self.assertTrue(worker.is_alive())

        errors: List[BaseException] = []

        def reader() -> None:
            try:
                self.assertEqual(tx_old.pending_count(), initial_pending)
                self.assertIsNone(tx_old.get_baseline("proof/keep"))
                self.assertEqual(tx_signed.get_baseline("proof/keep"), "before")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        reader()
        # New submissions and acks must commit through the WAL while merge
        # disk I/O is stalled.
        paused_id = db.db_set("proof/keep", "during-pause")
        batch = group.claim(100)
        self.assertIn(paused_id, [item.commit_id for item in batch])
        self.assertTrue(group.ack(batch).accepted)
        db.db_set("proof/other", "also-during-pause")
        active_gate.resume()
        worker.join(timeout=20)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])

        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/keep"), "during-pause")
            pending_keys = [item.key for item in tx.claim(10)]
            self.assertEqual(pending_keys, ["proof/other"])
        self.assertEqual(db.db_get("proof/keep"), "during-pause")
        db.close()

        reopened = TapeScheduler(self.library)
        group = reopened.get_proof_group("g")
        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/keep"), "during-pause")
            self.assertEqual(
                [item.key for item in tx.claim(10)], ["proof/other"]
            )
        reopened.close()


class ProofSpaceFootprintTests(unittest.TestCase):
    """Offline groups must not prevent the proof disk from reclaiming space."""

    EAST_VERSIONS = 32
    WEST_VERSIONS = 64

    def _build_scenario(self, directory: Path) -> TapeScheduler:
        db = TapeScheduler(directory, lsm_threshold=TRANSCRIPT_SIZE)
        db.register_proof_group("total", "proof/")
        db.register_proof_group("east", "proof/east/")
        db.register_proof_group("room", "proof/east/1/")
        for index in range(self.EAST_VERSIONS):
            db.db_set(
                "proof/east/1/a",
                incompressible_text(index, f"east-{index}"),
            )
        for index in range(self.WEST_VERSIONS):
            db.db_set(
                "proof/west/b",
                incompressible_text(1000 + index, f"west-{index}"),
            )
        # The total group signs everything; the two offline groups sign nothing.
        total = db.get_proof_group("total")
        result = total.ack(total.claim(1000))
        self.assertTrue(result.accepted)
        db.flush()
        merged = db.compact()
        self.assertIsNotNone(merged)
        return db

    def test_footprint_bounds_and_offline_group_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="proof-space-") as temp:
            directory = Path(temp) / "library"
            db = self._build_scenario(directory)
            db.close()

            first_footprint = durable_bytes(directory)
            self.assertLessEqual(
                first_footprint,
                11 * MEBIBYTE,
                f"offline groups retained {first_footprint} bytes",
            )

            db = TapeScheduler(directory)
            east = db.get_proof_group("east")
            room = db.get_proof_group("room")
            total = db.get_proof_group("total")

            for group in (east, room):
                with group.begin_read_transaction() as tx:
                    entries = tx.claim(1000)
                    self.assertEqual(len(entries), self.EAST_VERSIONS)
                    self.assertTrue(
                        all(item.key == "proof/east/1/a" for item in entries)
                    )
                    self.assertEqual(
                        len({item.commit_id for item in entries}),
                        self.EAST_VERSIONS,
                    )
            with total.begin_read_transaction() as tx:
                self.assertEqual(
                    tx.get_baseline("proof/east/1/a"),
                    incompressible_text(self.EAST_VERSIONS - 1, "east-31"),
                )
                self.assertEqual(
                    tx.get_baseline("proof/west/b"),
                    incompressible_text(
                        1000 + self.WEST_VERSIONS - 1, "west-63"
                    ),
                )
                self.assertEqual(tx.pending_count(), 0)

            # Both offline groups now sign their backlog.
            self.assertTrue(east.ack(east.claim(1000)).accepted)
            self.assertTrue(room.ack(room.claim(1000)).accepted)
            db.flush()
            self.assertIsNotNone(db.compact())
            db.close()

            second_footprint = durable_bytes(directory)
            self.assertLessEqual(
                second_footprint,
                3 * MEBIBYTE,
                f"fully signed library retained {second_footprint} bytes",
            )

            reopened = TapeScheduler(directory)
            for name in ("total", "east", "room"):
                group = reopened.get_proof_group(name)
                with group.begin_read_transaction() as tx:
                    self.assertEqual(tx.pending_count(), 0)
                    self.assertIsNotNone(tx.get_baseline("proof/east/1/a"))
            self.assertEqual(
                reopened.db_get("proof/west/b"),
                incompressible_text(1000 + self.WEST_VERSIONS - 1, "west-63"),
            )
            # Groups keep accepting new submissions after the full cycle.
            new_id = reopened.db_set("proof/east/1/a", "brand-new")
            pending = reopened.get_proof_group("room").claim(10)
            self.assertEqual([item.commit_id for item in pending], [new_id])
            reopened.close()


class ProofCrashRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="proof-crash-")
        self.library = Path(self._temp.name) / "library"
        self.library.mkdir()

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_partial_and_complete_unacked_submissions(self) -> None:
        setup = run_worker("setup", self.library)
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)

        partial = run_worker("submission-partial", self.library)
        self.assertNotEqual(partial.returncode, 0)

        db = TapeScheduler(self.library)
        self.assertEqual(db.db_get("proof/east/a"), "baseline-jia")
        group = db.get_proof_group("east")
        with group.begin_read_transaction() as tx:
            # The setup submission was already signed before the crash.
            self.assertEqual(tx.get_baseline("proof/east/a"), "baseline-jia")
            self.assertEqual(tx.pending_count(), 0)
        self.assertEqual(db.db_get("ordinary/key"), "kept-outside-groups")
        db.close()

        complete = run_worker("submission-complete-unacked", self.library)
        self.assertNotEqual(complete.returncode, 0)
        db = TapeScheduler(self.library)
        group = db.get_proof_group("east")
        self.assertEqual(db.db_get("proof/east/a"), "durable-unacked")
        with group.begin_read_transaction() as tx:
            pending = tx.claim(10)
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0].value, "durable-unacked")
        db.close()

    def test_partial_and_complete_unacked_acknowledgements(self) -> None:
        setup = run_worker("setup", self.library)
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)
        seed = run_worker("submission-complete-unacked", self.library)
        self.assertNotEqual(seed.returncode, 0)

        partial = run_worker("ack-partial", self.library)
        self.assertNotEqual(partial.returncode, 0)
        db = TapeScheduler(self.library)
        group = db.get_proof_group("east")
        with group.begin_read_transaction() as tx:
            # The torn acknowledgement moved nothing; baseline stays at setup.
            self.assertEqual(tx.get_baseline("proof/east/a"), "baseline-jia")
            pending = tx.claim(100)
            keys = {item.key: item.value for item in pending}
            self.assertIn("proof/east/a", keys)
            self.assertEqual(keys["proof/east/a"], "durable-unacked")
        db.close()

        complete = run_worker("ack-complete-unacked", self.library)
        self.assertNotEqual(complete.returncode, 0)
        db = TapeScheduler(self.library)
        group = db.get_proof_group("east")
        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/a"), "durable-unacked")
            self.assertNotIn(
                "proof/east/a", {item.key for item in tx.claim(100)}
            )
        # The total group never received an ack frame for this submission.
        with db.get_proof_group("all").begin_read_transaction() as tx:
            self.assertIn(
                "proof/east/a", {item.key for item in tx.claim(100)}
            )
        db.close()

    def test_interrupted_merge_keeps_one_consistent_history(self) -> None:
        setup = run_worker("setup", self.library)
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)
        crashed = run_worker("merge-interrupted", self.library)
        self.assertNotEqual(crashed.returncode, 0)
        self.assertTrue(list(self.library.glob("segment-*.sst.tmp")))

        db = TapeScheduler(self.library)
        group = db.get_proof_group("east")
        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/a"), "baseline-jia")
        self.assertEqual(db.db_get("proof/merge/key-0"), "payload-2-0-" + "x" * 128)
        # Recovery can finish the merge and then keep accepting work.
        self.assertIsNotNone(db.compact())
        new_id = db.db_set("proof/east/a", "after-recovery")
        entries = group.claim(10)
        self.assertEqual([item.commit_id for item in entries], [new_id])
        self.assertTrue(group.ack(entries).accepted)
        db.close()

        reopened = TapeScheduler(self.library)
        group = reopened.get_proof_group("east")
        with group.begin_read_transaction() as tx:
            self.assertEqual(tx.get_baseline("proof/east/a"), "after-recovery")
            self.assertEqual(tx.pending_count(), 0)
        self.assertEqual(
            reopened.db_get("proof/merge/key-3"), "payload-2-3-" + "x" * 128
        )
        reopened.close()


class ProofBackupRestoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="proof-backup-")
        self.root = Path(self._temp.name)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_groups_survive_backup_and_restore_at_one_point(self) -> None:
        library = self.root / "library"
        backup_disk = self.root / "backup"
        restored = self.root / "restored"

        db = TapeScheduler(library)
        group = db.register_proof_group("g", "proof/east/")
        captured_id = db.db_set("proof/east/a", "v1")
        job = db.register_backup("point", backup_disk)
        job.wait(60)
        # A write committed after registration is excluded from that point.
        db.db_set("proof/east/a", "v2")
        db.close()

        reopened = TapeScheduler.restore_backup("point", backup_disk, restored)
        group = reopened.get_proof_group("g")
        with group.begin_read_transaction() as tx:
            self.assertEqual(
                [item.commit_id for item in tx.claim(10)], [captured_id]
            )
            self.assertIsNone(tx.get_baseline("proof/east/a"))
        self.assertEqual(reopened.db_get("proof/east/a"), "v1")
        self.assertTrue(group.ack(group.claim(10)).accepted)
        reopened.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
