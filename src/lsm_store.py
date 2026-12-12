"""A small, thread-safe LSM key-value store used by the tape scheduler.

The implementation has the parts required by the acceptance scenario:

* a framed, checksummed write-ahead log so a torn tail is ignored on recovery;
* an in-memory sorted memtable;
* sorted JSON-lines SSTables flushed atomically via temp file + rename;
* a manifest describing the live SSTables;
* a streaming merge/compaction that never holds the metadata lock while doing
  disk I/O;
* injection points for deterministic partial-WAL and interrupted-merge
  recovery tests; and
* named "proof groups": prefix-scoped subscriptions with per-group baselines,
  pending submission queues, monotonic commit identifiers and group-aware
  garbage collection so offline groups can still reclaim disk space.

The store is intentionally standard-library only.  Domain records are ordinary
key/value records in this same local LSM directory.

Every mutating commit (an ordinary put, a group registration or a group
acknowledgement) is one checksummed WAL frame carrying one strictly increasing
commit sequence number.  That number is also the unique, stable submission
identifier of an ordinary write: it never changes across groups, merges or
reopens.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import zlib
from dataclasses import dataclass, field
from heapq import heappop, heappush
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

WAL_MAGIC = b"TAPELSM"
WAL_HEADER = struct.Struct(">7sII")  # magic, payload length, CRC32(payload)
CRASH_EXIT_CODE = 73

FAULT_WAL_PARTIAL = "wal-partial"
FAULT_WAL_COMPLETE_UNACKED = "wal-complete-unacked"
FAULT_MERGE_PARTIAL = "merge-partial-write"
FAULT_MERGE_BEFORE_COMMIT = "merge-before-commit"

# Typed WAL record kinds.  Frames written before typed records existed carry
# only {"k": ..., "v": ...} and are recovered as ordinary puts at seq 0.
RECORD_PUT = "put"
RECORD_GROUP_REGISTER = "group-register"
RECORD_GROUP_ACK = "group-ack"

GROUPS_STATE_NAME = "groups.json"


def fsync_directory(path: os.PathLike[str] | str) -> None:
    """Fsync a directory so renames and directory entries are durable."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        # Some filesystems do not support directory fsync; durability of the
        # file contents and rename is still sufficient for the test filesystem.
        pass
    finally:
        os.close(fd)


class WriteAheadLog:
    """Append-only framed WAL with one persistent file handle."""

    def __init__(self, path: os.PathLike[str] | str, fault_point: Optional[str] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fault_point = fault_point
        self._lock = threading.RLock()
        self._stream = open(self.path, "a+b")

    def _frame(self, payload: bytes) -> bytes:
        return WAL_HEADER.pack(
            WAL_MAGIC, len(payload), zlib.crc32(payload) & 0xFFFFFFFF
        ) + payload

    def append(self, payload: bytes) -> None:
        """Append and fsync one complete frame.

        A deterministic fault can write only the first half of a frame and
        terminate the process.  That emulates a process killed while the WAL
        write was still partial; recovery validates frames and discards the
        incomplete tail.
        """
        frame = self._frame(payload)
        with self._lock:
            # Never append behind a torn tail.  If a previous process died
            # mid-frame, new bytes could otherwise complete that old frame and
            # resurrect a write that was never acknowledged.
            self._discard_torn_tail_locked()
            if self.fault_point == FAULT_WAL_PARTIAL:
                partial = frame[: max(1, len(frame) // 2)]
                self._stream.write(partial)
                self._stream.flush()
                os.fsync(self._stream.fileno())
                os._exit(CRASH_EXIT_CODE)

            self._stream.write(frame)
            self._stream.flush()
            os.fsync(self._stream.fileno())

    def _discard_torn_tail_locked(self) -> None:
        try:
            self._stream.flush()
            size = self._stream.seek(0, os.SEEK_END)
        except (OSError, ValueError):
            return
        if size <= 0:
            return
        _, valid_end = self.recover()
        if valid_end != size:
            self._stream.seek(valid_end)
            self._stream.truncate(valid_end)
            self._stream.flush()
            os.fsync(self._stream.fileno())

    def read_records(self) -> List[bytes]:
        """Return all complete, checksum-valid payloads in WAL order."""
        records, _ = self.recover()
        return records

    def recover(self) -> Tuple[List[bytes], int]:
        """Read valid frames and truncate a torn/corrupt tail.

        Crash experiments can leave a partially appended frame.  Recovery must
        ignore that frame and must not let a later append sit behind the torn
        bytes in the same log.
        """
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return [], 0

        records: List[bytes] = []
        pos = 0
        header_size = WAL_HEADER.size
        while pos + header_size <= len(data):
            magic, payload_len, crc = WAL_HEADER.unpack_from(data, pos)
            if magic != WAL_MAGIC:
                break
            payload_start = pos + header_size
            payload_end = payload_start + payload_len
            if payload_end > len(data):
                # Torn write at the end of the log.
                break
            payload = data[payload_start:payload_end]
            if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
                # A corrupt/torn frame is never applied.
                break
            records.append(payload)
            pos = payload_end

        if pos != len(data):
            with self._lock:
                self._stream.truncate(pos)
                self._stream.flush()
                os.fsync(self._stream.fileno())
        return records, pos

    def clear(self) -> None:
        """Remove all WAL records after their memtable has been flushed."""
        with self._lock:
            self._stream.seek(0)
            self._stream.truncate(0)
            self._stream.flush()
            os.fsync(self._stream.fileno())

    def close(self) -> None:
        with self._lock:
            try:
                self._stream.flush()
                os.fsync(self._stream.fileno())
            finally:
                self._stream.close()


class MergeGate:
    """A pause point used by tests for merge-only disk I/O.

    The gate never blocks ordinary WAL writes or in-memory snapshot reads.
    """

    def __init__(self) -> None:
        self._resume = threading.Event()
        self._resume.set()
        self._blocked = threading.Event()
        self.stage: Optional[str] = None
        self.checkpoint_count = 0

    def pause(self) -> None:
        self._resume.clear()

    def resume(self) -> None:
        self._resume.set()
        self._blocked.clear()

    def wait_until_blocked(self, timeout: float = 5.0) -> bool:
        return self._blocked.wait(timeout)

    @property
    def is_blocked(self) -> bool:
        return self._blocked.is_set()

    def checkpoint(self, stage: str) -> None:
        self.checkpoint_count += 1
        self.stage = stage
        if not self._resume.is_set():
            self._blocked.set()
            self._resume.wait()
            self._blocked.clear()


@dataclass(frozen=True)
class Version:
    """One immutable committed version of one key."""

    seq: int
    key: str
    value: str


@dataclass
class GroupState:
    """In-memory state of one registered proof group."""

    name: str
    prefix: str
    registered_seq: int
    # key -> full text last acknowledged by this group (the group baseline).
    baseline: Dict[str, str] = field(default_factory=dict)
    # key -> commit sequence of the acknowledged baseline version.  This is
    # what checkpoints persist, so group metadata never duplicates large
    # transcript values; the text is reconstructed from the version index.
    baseline_seqs: Dict[str, int] = field(default_factory=dict)
    # Ordered head of the group's not-yet-acknowledged submission list.  Each
    # entry is a commit sequence number; entries are removed in order.
    pending: List[int] = field(default_factory=list)
    # Sequence numbers whose baseline text has already been acknowledged.  The
    # set lets recovery replay ack frames without relying on the pending queue
    # as it existed in an earlier process.
    acked: set[int] = field(default_factory=set)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "prefix": self.prefix,
            "registered_seq": self.registered_seq,
            "baseline_seqs": dict(self.baseline_seqs),
            "pending": list(self.pending),
            "acked": sorted(self.acked),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroupState":
        baseline_seqs = {
            str(key): int(seq)
            for key, seq in dict(data.get("baseline_seqs", {})).items()
        }
        # Older checkpoints stored the full baseline text directly.  Keep that
        # readable while new checkpoints only persist sequence references.
        legacy_baseline = {
            str(key): str(value)
            for key, value in dict(data.get("baseline", {})).items()
        }
        return cls(
            name=str(data["name"]),
            prefix=str(data["prefix"]),
            registered_seq=int(data.get("registered_seq", 0)),
            baseline=legacy_baseline,
            baseline_seqs=baseline_seqs,
            pending=[int(item) for item in data.get("pending", ())],
            acked=set(int(item) for item in data.get("acked", ())),
        )


class LSMStore:
    """Thread-safe LSM key-value store with WAL, SSTables, merge and groups."""

    MANIFEST_NAME = "manifest.json"
    WAL_NAME = "wal.log"
    SEGMENT_PREFIX = "segment-"
    SEGMENT_SUFFIX = ".sst"

    def __init__(
        self,
        directory: os.PathLike[str] | str,
        *,
        threshold: int = 256 * 1024,
        fault_point: Optional[str] = None,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.threshold = int(threshold)
        self.fault_point = fault_point

        self._lock = threading.RLock()
        # Pending ordinary puts not yet in an SSTable.  One entry per commit.
        self._mem: List[Version] = []
        self._mem_bytes = 0
        self._segments: List[str] = []
        self._segment_seq = 0
        self._closed = False
        # Segment files referenced by a branch baseline must never be removed:
        # branches read those immutable files directly instead of copying them.
        self._protected_segments: set[str] = set()

        # Global commit order.  Every put, registration and acknowledgement
        # consumes one sequence number.
        self._commit_seq = 0
        # All versions still needed by some reader, keyed by key and then by
        # commit sequence.  Rebuilt from SSTables + WAL on recovery and pruned
        # to the current liveness set whenever a merge commits.
        self._versions: Dict[str, Dict[int, str]] = {}
        # Reverse index commit sequence -> key for O(1) pending entry lookup.
        self._seq_keys: Dict[int, str] = {}

        # Registered proof groups keyed by their unique group name.
        self._groups: Dict[str, GroupState] = {}
        self._groups_path = self.directory / GROUPS_STATE_NAME

        self._manifest_path = self.directory / self.MANIFEST_NAME
        self.wal = WriteAheadLog(self.directory / self.WAL_NAME, fault_point)
        # Segment files are immutable, so their parsed contents can be cached.
        # Each cache entry maps a key to an oldest-to-newest list of
        # (seq, value) versions.  Values are shared string objects so repeated
        # point reads of large values stay cheap.
        self._segment_cache: Dict[str, Dict[str, List[Tuple[int, str]]]] = {}

        self._load_manifest()
        self._recover()

    # ------------------------------------------------------------------
    # Recovery and metadata
    # ------------------------------------------------------------------
    def _load_manifest(self) -> None:
        if self._manifest_path.exists():
            try:
                with open(self._manifest_path, "r", encoding="utf-8") as handle:
                    metadata = json.load(handle)
                names = list(metadata.get("segments", []))
                self._segments = [
                    name for name in names
                    if (self.directory / name).is_file()
                ]
            except (OSError, ValueError, TypeError):
                self._segments = []

        if not self._segments:
            self._segments = sorted(
                path.name
                for path in self.directory.glob(
                    f"{self.SEGMENT_PREFIX}*{self.SEGMENT_SUFFIX}"
                )
                if path.is_file()
            )

        for name in self._segments:
            self._segment_seq = max(self._segment_seq, self._segment_number(name))

    @staticmethod
    def _segment_number(name: str) -> int:
        stem = name[len(LSMStore.SEGMENT_PREFIX):-len(LSMStore.SEGMENT_SUFFIX)]
        try:
            return int(stem)
        except ValueError:
            return 0

    def _recover(self) -> None:
        """Rebuild versions, groups and the memtable from durable state."""
        # 1. Every SSTable version feeds the in-memory version index.  Old
        #    single-version segments (no explicit seq) are treated as seq 0.
        for name in list(self._segments):
            for key, versions in self._segment_versions(name).items():
                bucket = self._versions.setdefault(key, {})
                for seq, value in versions:
                    bucket.setdefault(seq, value)
                    self._seq_keys.setdefault(seq, key)
                    self._commit_seq = max(self._commit_seq, seq)

        # 2. Group metadata is normally checkpointed next to the manifest.
        self._load_groups_state()

        # 3. Replay the surviving WAL on top in commit order.  The same frames
        #    reconstruct the memtable, group registration frames rebuild any
        #    groups not yet checkpointed, and ack frames move the queues.
        for payload in self.wal.recover()[0]:
            try:
                record = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, ValueError, TypeError):
                continue
            kind = record.get("t", RECORD_PUT)
            if kind == RECORD_PUT:
                try:
                    key = record["k"]
                    value = record["v"]
                except (KeyError, TypeError):
                    continue
                seq = int(record.get("s", 0))
                self._apply_put_recovery(seq, key, value)
            elif kind == RECORD_GROUP_REGISTER:
                self._replay_group_register(record)
            elif kind == RECORD_GROUP_ACK:
                self._replay_group_ack(record)

        # 4. A checkpointed groups.json is only valid up to the last flush.
        #    Rebuild every queue from the full durable commit history so that
        #    registrations and acks which only survived in the WAL are handled
        #    by one uniform, ordering-independent rule.  Baseline text is
        #    reconstructed from the persisted sequence references.
        self._rebuild_group_queues_locked()
        self._rebuild_group_baselines_locked()

        self._commit_seq = max(
            self._commit_seq,
            max((group.registered_seq for group in self._groups.values()), default=0),
        )

    def _rebuild_group_queues_locked(self) -> None:
        for group in self._groups.values():
            pending = [
                seq
                for seq, key in self._seq_keys.items()
                if seq > group.registered_seq
                and seq not in group.acked
                and key.startswith(group.prefix)
            ]
            group.pending = sorted(pending)

    def _rebuild_group_baselines_locked(self) -> None:
        """Resolve persisted baseline sequence numbers back to full text."""
        for group in self._groups.values():
            resolved: Dict[str, str] = {}
            for key, seq in group.baseline_seqs.items():
                bucket = self._versions.get(key)
                if bucket and seq in bucket:
                    resolved[key] = bucket[seq]
                elif key in group.baseline:
                    # Legacy checkpoints carried the text directly.
                    resolved[key] = group.baseline[key]
            group.baseline = resolved

    def _apply_put_recovery(self, seq: int, key: str, value: str) -> None:
        self._commit_seq = max(self._commit_seq, seq)
        self._versions.setdefault(key, {})[seq] = value
        self._seq_keys[seq] = key
        # A frame still in the WAL has not yet been flushed into an SSTable.
        self._mem.append(Version(seq, key, value))
        self._mem_bytes += len(key) + len(value)

    def _replay_group_register(self, record: Any) -> None:
        try:
            name = str(record["g"])
            prefix = str(record["p"])
            seq = int(record["s"])
            baseline = dict(record.get("b", {}))
        except (KeyError, TypeError, ValueError):
            return
        if name in self._groups:
            # A checkpointed group already reflects this registration.
            return
        baseline = {str(k): str(v) for k, v in baseline.items()}
        baseline_seqs = {
            key: max(self._versions[key])
            for key in baseline
            if key in self._versions and self._versions[key]
        }
        state = GroupState(
            name=name,
            prefix=prefix,
            registered_seq=seq,
            baseline=baseline,
            baseline_seqs=baseline_seqs,
        )
        self._groups[name] = state
        self._commit_seq = max(self._commit_seq, seq)

    def _replay_group_ack(self, record: Any) -> None:
        try:
            name = str(record["g"])
            seq = int(record["s"])
            entries = [(str(item[0]), int(item[1]), str(item[2]))
                       for item in record.get("e", [])]
            accepted = bool(record.get("ok", True))
        except (KeyError, TypeError, ValueError):
            return
        self._commit_seq = max(self._commit_seq, seq)
        state = self._groups.get(name)
        if state is None or not accepted:
            return
        for key, entry_seq, value in entries:
            state.acked.add(entry_seq)
            state.baseline[key] = value
            state.baseline_seqs[key] = entry_seq

    def _load_groups_state(self) -> None:
        if not self._groups_path.exists():
            return
        try:
            with open(self._groups_path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
            groups = document.get("groups", [])
        except (OSError, ValueError, TypeError):
            return
        for item in groups:
            try:
                state = GroupState.from_dict(item)
            except (KeyError, TypeError, ValueError):
                continue
            self._groups[state.name] = state
            self._commit_seq = max(self._commit_seq, state.registered_seq)

    def _write_groups_state_locked(self) -> None:
        """Atomically checkpoint group baselines and pending queues."""
        document = {
            "version": 1,
            "groups": [state.to_dict() for state in self._groups.values()],
        }
        tmp_path = self._groups_path.with_name(GROUPS_STATE_NAME + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._groups_path)
        fsync_directory(self.directory)

    def _checkpoint_after_group_frame_locked(self) -> None:
        """Make a group frame durable outside the WAL and then clear it.

        Group frames can carry large baseline snapshots.  Flushing the pending
        memtable first moves every ordinary put into an immutable SSTable; the
        group checkpoint then captures registration/ack state, so the WAL can
        be truncated without losing any committed history.
        """
        if self._mem:
            self._flush_locked()
        else:
            self._write_manifest_locked()
            self._write_groups_state_locked()
            self.wal.clear()

    def _write_manifest_locked(self) -> None:
        data = {"version": 1, "segments": list(self._segments)}
        tmp_path = self._manifest_path.with_name(self.MANIFEST_NAME + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._manifest_path)
        fsync_directory(self.directory)

    def _next_segment_name_locked(self) -> str:
        self._segment_seq += 1
        return f"{self.SEGMENT_PREFIX}{self._segment_seq:06d}{self.SEGMENT_SUFFIX}"

    def reserve_segment_name(self, name: str) -> None:
        """Advance the sequence past ``name`` so it is never reused."""
        with self._lock:
            self._segment_seq = max(self._segment_seq, self._segment_number(name))

    def _next_commit_seq_locked(self) -> int:
        self._commit_seq += 1
        return self._commit_seq

    def _append_frame_locked(self, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
        self.wal.append(raw)
        # This fault is after the complete WAL frame is durable but before
        # the process can answer.  Recovery must apply the whole record.
        if self.fault_point == FAULT_WAL_COMPLETE_UNACKED:
            os._exit(CRASH_EXIT_CODE + 1)

    # ------------------------------------------------------------------
    # Ordinary key/value API
    # ------------------------------------------------------------------
    def put(self, key: str, value: str) -> int:
        """Commit one ordinary write and return its unique commit sequence."""
        if not isinstance(key, str):
            raise TypeError("LSM keys must be strings")
        if not isinstance(value, str):
            raise TypeError("LSM values must be strings")

        with self._lock:
            if self._closed:
                raise ValueError("cannot write to a closed store")
            seq = self._next_commit_seq_locked()
            self._append_frame_locked(
                {"t": RECORD_PUT, "s": seq, "k": key, "v": value}
            )
            self._mem.append(Version(seq, key, value))
            self._mem_bytes += len(key) + len(value)
            self._versions.setdefault(key, {})[seq] = value
            self._seq_keys[seq] = key
            self._index_pending_put(seq, key)

            if self._mem_bytes >= self.threshold:
                self._flush_locked()
            return seq

    def _index_pending_put(self, seq: int, key: str) -> None:
        """Add one committed write to every matching group's pending queue."""
        for group in self._groups.values():
            if seq > group.registered_seq and key.startswith(group.prefix):
                group.pending.append(seq)

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            bucket = self._versions.get(key)
            if not bucket:
                return None
            return bucket[max(bucket)]

    def version_at(self, key: str, seq: int) -> Optional[str]:
        """Return the exact text one key had at commit ``seq``."""
        with self._lock:
            bucket = self._versions.get(key)
            if not bucket:
                return None
            return bucket.get(seq)

    def _segment_versions(self, name: str) -> Dict[str, List[Tuple[int, str]]]:
        """Return parsed (seq, value) versions per key for one segment."""
        with self._lock:
            cached = self._segment_cache.get(name)
        if cached is not None:
            return cached
        versions: Dict[str, List[Tuple[int, str]]] = {}
        path = self.directory / name
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    key = record["k"]
                    seq = int(record.get("s", 0))
                    versions.setdefault(key, []).append((seq, record["v"]))
        except FileNotFoundError:
            versions = {}
        with self._lock:
            self._segment_cache[name] = versions
        return versions

    def _segment_records(self, name: str) -> Dict[str, str]:
        """Return the newest value per key in one immutable segment."""
        return {
            key: max(entries, key=lambda item: item[0])[1]
            for key, entries in self._segment_versions(name).items()
        }

    def _read_key_from_segment(self, key: str, name: str) -> Optional[str]:
        entries = self._segment_versions(name).get(key)
        if not entries:
            return None
        return max(entries, key=lambda item: item[0])[1]

    def scan_prefix(self, prefix: str) -> Dict[str, str]:
        """Return the latest value for every key with ``prefix``."""
        with self._lock:
            result = {
                key: bucket[max(bucket)]
                for key, bucket in self._versions.items()
                if key.startswith(prefix)
            }
        return result

    # ------------------------------------------------------------------
    # Historical reads and baselines
    # ------------------------------------------------------------------
    def get_from_segments(
        self, key: str, names: Sequence[str]
    ) -> Optional[str]:
        """Look up one key in a fixed oldest-to-newest segment list.

        The caller must hold the segment list stable (a branch does so under
        its own lock) because a concurrent merge may otherwise replace it.
        """
        best: Optional[Tuple[int, str]] = None
        for name in list(names):
            entries = self._segment_versions(name).get(key)
            if not entries:
                continue
            candidate = max(entries, key=lambda item: item[0])
            if best is None or candidate[0] >= best[0]:
                best = candidate
        return best[1] if best is not None else None

    def protect_segments(self, names: Iterable[str]) -> None:
        """Keep the given immutable segment files from being deleted."""
        with self._lock:
            self._protected_segments.update(names)

    def capture_protected_segments(self) -> List[str]:
        """Atomically snapshot live segments and protect them from deletion.

        A merge may commit and unlink superseded files at any time.  Taking
        the list and the protection under one lock means the caller either
        sees the post-commit list (safe) or protects files the merge will then
        leave on disk.
        """
        with self._lock:
            names = list(self._segments)
            self._protected_segments.update(names)
            return names

    def release_segments(self, names: Iterable[str]) -> None:
        """Allow removal of segments no live branch baseline references."""
        with self._lock:
            for name in names:
                self._protected_segments.discard(name)

    def release_unprotected_segments(self) -> List[str]:
        """Delete superseded segment files no branch baseline reads.

        Returns the file names actually removed.  The live segment list and
        manifest are untouched; only files already dropped by a merge are
        eligible.
        """
        with self._lock:
            live = set(self._segments)
            protected = set(self._protected_segments)
            removed: List[str] = []
            for path in self.directory.glob(
                f"{self.SEGMENT_PREFIX}*{self.SEGMENT_SUFFIX}"
            ):
                name = path.name
                if name in live or name in protected:
                    continue
                try:
                    path.unlink()
                except FileNotFoundError:
                    continue
                except OSError:
                    continue
                self._segment_cache.pop(name, None)
                removed.append(name)
            return removed

    def segment_view(
        self, names: Sequence[str], prefix: str
    ) -> Dict[str, str]:
        """Read a historical view of ``prefix`` keys from immutable segments."""
        result: Dict[str, Tuple[int, str]] = {}
        for name in list(names):
            for key, entries in self._segment_versions(name).items():
                if not key.startswith(prefix):
                    continue
                candidate = max(entries, key=lambda item: item[0])
                current = result.get(key)
                if current is None or candidate[0] >= current[0]:
                    result[key] = candidate
        return {key: item[1] for key, item in result.items()}

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    # ------------------------------------------------------------------
    # Flush
    # ------------------------------------------------------------------
    def flush(self, *, force: bool = True) -> Optional[str]:
        with self._lock:
            if not self._mem:
                return None
            return self._flush_locked() if force or self._mem_bytes else None

    def _flush_locked(self) -> Optional[str]:
        if not self._mem:
            return None

        # One SSTable line per committed version, ordered by (key, seq).  The
        # memtable is append-only, so duplicate (key, seq) pairs never occur.
        items = sorted(
            ((version.key, version.seq, version.value) for version in self._mem),
            key=lambda item: (item[0], item[1]),
        )
        segment_name = self._next_segment_name_locked()
        final_path = self.directory / segment_name
        self._write_sstable(final_path, items)

        self._segments.append(segment_name)
        self._write_manifest_locked()
        # Group queues/baselines must be durable before the WAL that also
        # contained their registration/ack frames is discarded.
        self._write_groups_state_locked()

        # The SSTable and the group checkpoint are now the durable copy of
        # this memtable.  The WAL can be reused; all later writes have their
        # own frames after this point and no concurrent writer can enter
        # because the store lock is held.
        self.wal.clear()
        self._mem.clear()
        self._mem_bytes = 0
        return segment_name

    @staticmethod
    def _write_sstable(path: Path, items: Sequence[Tuple[str, int, str]]) -> None:
        tmp_path = Path(str(path) + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            for key, seq, value in items:
                record = json.dumps(
                    {"k": key, "s": seq, "v": value},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                handle.write(record + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        fsync_directory(path.parent)

    # ------------------------------------------------------------------
    # Proof groups: registration, acknowledgement and snapshots
    # ------------------------------------------------------------------
    def register_group(self, name: str, prefix: str) -> GroupState:
        """Register one unique proof group over a ``proof/`` key prefix.

        Every currently committed key matching the prefix becomes the group's
        initial acknowledged baseline.  Writes committed before this call are
        never delivered to the group; later matching puts enter its pending
        queue in commit order.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("group name must be a non-empty string")
        if not isinstance(prefix, str) or not prefix.startswith("proof/"):
            raise ValueError("group prefixes must start with 'proof/'")

        with self._lock:
            if self._closed:
                raise ValueError("cannot register a group on a closed store")
            if name in self._groups:
                raise KeyError(f"proof group {name!r} already exists")

            # Flush first so the baseline snapshot is taken at one durable
            # commit point and every baseline sequence already lives in an
            # immutable SSTable (the groups.json checkpoint stores only those
            # sequence references).
            if self._mem:
                self._flush_locked()

            seq = self._next_commit_seq_locked()
            baseline = self.scan_prefix(prefix)
            self._append_frame_locked({
                "t": RECORD_GROUP_REGISTER,
                "s": seq,
                "g": name,
                "p": prefix,
                "b": baseline,
            })
            baseline_seqs = {
                key: max(self._versions[key]) for key in baseline
            }
            state = GroupState(
                name=name,
                prefix=prefix,
                registered_seq=seq,
                baseline=dict(baseline),
                baseline_seqs=baseline_seqs,
            )
            self._groups[name] = state
            # The registration frame carries the whole baseline snapshot.
            # Persist that checkpoint and clear the WAL so the large values
            # are not retained twice; the same flush keeps ordinary puts in
            # the memtable durable through their SSTable.
            self._checkpoint_after_group_frame_locked()
            return state

    def has_group(self, name: str) -> bool:
        with self._lock:
            return name in self._groups

    def list_groups(self) -> List[str]:
        with self._lock:
            return sorted(self._groups)

    def _group_locked(self, name: str) -> GroupState:
        state = self._groups.get(name)
        if state is None:
            raise KeyError(f"unknown proof group {name!r}")
        return state

    def group_snapshot(self, name: str) -> Dict[str, Any]:
        """Capture an immutable view of one group at the current commit point."""
        with self._lock:
            state = self._group_locked(name)
            baseline = dict(state.baseline)
            pending: List[Dict[str, Any]] = []
            for seq in state.pending:
                entry = self._entry_for_seq_locked(seq)
                if entry is not None:
                    pending.append(dict(entry))
            return {
                "name": state.name,
                "prefix": state.prefix,
                "registered_seq": state.registered_seq,
                "baseline": baseline,
                "pending": pending,
                "commit_seq": self._commit_seq,
            }

    def _entry_for_seq_locked(self, seq: int) -> Optional[Dict[str, Any]]:
        key = self._seq_keys.get(seq)
        if key is None:
            return None
        bucket = self._versions.get(key)
        if bucket is None or seq not in bucket:
            return None
        return {"seq": seq, "key": key, "value": bucket[seq]}

    def claim_pending(self, name: str, limit: int) -> List[Dict[str, Any]]:
        """Return the earliest ``limit`` pending submissions without progress."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("the claim limit must be a positive integer")
        snapshot = self.group_snapshot(name)
        return snapshot["pending"][:limit]

    def ack_batch(
        self, name: str, entries: Sequence[Tuple[str, int, str]]
    ) -> Dict[str, Any]:
        """Acknowledge one claimed batch if it is still this group's queue head.

        Every entry is validated against the group: the key must match the
        group prefix, the sequence must identify a live version of that exact
        key, the text must match that version, and the whole batch must equal
        the first ``len(entries)`` items still waiting.  A wrong group, a
        duplicate acknowledgement, a reordered batch or a batch made stale by
        another acknowledgement therefore never advances the queue.
        """
        with self._lock:
            if self._closed:
                raise ValueError("cannot acknowledge on a closed store")
            state = self._group_locked(name)
            normalized = self._normalize_batch_locked(state, entries)
            head = state.pending[: len(normalized)]
            accepted = (
                len(normalized) > 0
                and [item[1] for item in normalized] == head
            )
            seq = self._next_commit_seq_locked()
            self._append_frame_locked({
                "t": RECORD_GROUP_ACK,
                "s": seq,
                "g": name,
                "e": [list(item) for item in normalized],
                "ok": accepted,
            })
            if accepted:
                self._apply_ack_locked(state, seq, normalized)
            self._checkpoint_after_group_frame_locked()
            return {
                "accepted": accepted,
                "seq": seq,
                "group": name,
                "advanced": len(normalized) if accepted else 0,
                "remaining": list(state.pending),
            }

    def _normalize_batch_locked(
        self, state: GroupState, entries: Sequence[Tuple[str, int, str]]
    ) -> List[Tuple[str, int, str]]:
        normalized: List[Tuple[str, int, str]] = []
        for item in entries:
            try:
                key, seq, value = item
            except (TypeError, ValueError):
                raise ValueError("each batch entry must be (key, seq, value)")
            key = str(key)
            seq = int(seq)
            value = str(value)
            if not key.startswith(state.prefix):
                raise KeyError(
                    f"key {key!r} is outside group {state.name!r} "
                    f"prefix {state.prefix!r}"
                )
            bucket = self._versions.get(key)
            if bucket is None or bucket.get(seq) != value:
                raise KeyError(
                    "batch entry does not match a live committed version"
                )
            normalized.append((key, seq, value))
        return normalized

    def _apply_ack_locked(
        self,
        state: GroupState,
        seq: int,
        entries: Sequence[Tuple[str, int, str]],
    ) -> None:
        head_seqs = [item[1] for item in entries]
        if state.pending[: len(head_seqs)] != head_seqs:
            # Recovery replay of an ack frame only applies it when the batch
            # is still the head, exactly as the live path does.
            return
        for key, entry_seq, value in entries:
            state.baseline[key] = value
            state.baseline_seqs[key] = entry_seq
            state.acked.add(entry_seq)
        del state.pending[: len(head_seqs)]

    # ------------------------------------------------------------------
    # Group-aware liveness and garbage collection
    # ------------------------------------------------------------------
    def _liveness_locked(self) -> Dict[str, set[int]]:
        """Compute the versions that must remain on disk after a merge.

        A version of a key stays live when it is the current value, a group's
        acknowledged baseline, or still waiting in some group's pending queue.
        Everything else (superseded versions every relevant group has already
        signed for) can be reclaimed even while that group is offline.
        """
        live: Dict[str, set[int]] = {}

        def keep(key: str, seq: int) -> None:
            live.setdefault(key, set()).add(seq)

        for key, bucket in self._versions.items():
            if bucket:
                keep(key, max(bucket))
        for group in self._groups.values():
            for key, seq in group.baseline_seqs.items():
                bucket = self._versions.get(key)
                if bucket and seq in bucket:
                    keep(key, seq)
                elif key in bucket:
                    # Older checkpoints without an exact reference keep the
                    # oldest surviving version carrying the baseline text.
                    value = group.baseline.get(key)
                    matches = [s for s, v in bucket.items() if v == value]
                    if matches:
                        keep(key, min(matches))
            for seq in group.pending:
                key = self._seq_keys.get(seq)
                if key is not None and seq in self._versions.get(key, {}):
                    keep(key, seq)
        return live

    # ------------------------------------------------------------------
    # Compaction / merge
    # ------------------------------------------------------------------
    def segment_names(self) -> List[str]:
        with self._lock:
            return list(self._segments)

    def merge_segments(
        self,
        segment_names: Optional[Sequence[str]] = None,
        *,
        gate: Optional[MergeGate] = None,
        crash_point: Optional[str] = None,
        io_hook: Optional[Callable[[str, Any], None]] = None,
    ) -> Optional[str]:
        """Merge sorted SSTables into one newer, garbage-collected SSTable.

        The merge writes a temporary file and only commits the new manifest
        after the complete merged file is durable.  Old files are removed only
        after that commit.  A crash at any earlier point therefore leaves the
        previously live segments usable.  Only versions satisfying the current
        group liveness set are copied, so disk space is reclaimed even when
        some groups stay offline.
        """
        gate = gate or MergeGate()
        with self._lock:
            if segment_names is None:
                selected = list(self._segments)
            else:
                current = set(self._segments)
                selected = [name for name in segment_names if name in current]
            if not selected:
                return None
            merged_name = self._next_segment_name_locked()
            selected_set = set(selected)
            # Freeze the garbage-collection decision at merge start.  Commits
            # made while the merge thread is doing disk I/O land in the
            # memtable or later segments and are never part of the selection.
            liveness = self._liveness_locked()

        final_path = self.directory / merged_name
        tmp_path = Path(str(final_path) + ".tmp")

        heap: List[Tuple[str, int, int, str, Iterator[Tuple[str, int, str]]]] = []
        for order, name in enumerate(selected):
            generator = self._iter_sstable(name, gate, io_hook)
            try:
                key, seq, value = next(generator)
            except StopIteration:
                continue
            heappush(heap, (key, seq, order, value, generator))

        written = 0
        try:
            with open(tmp_path, "w", encoding="utf-8") as output:
                while heap:
                    key = heap[0][0]
                    # Collapse every stream's versions of this key.  Segment
                    # order is oldest-to-newest, so the largest (seq, order)
                    # wins duplicate (key, seq) pairs.
                    best_by_seq: Dict[int, Tuple[int, str]] = {}
                    while heap and heap[0][0] == key:
                        _, seq, order, value, generator = heappop(heap)
                        current = best_by_seq.get(seq)
                        if current is None or order >= current[0]:
                            best_by_seq[seq] = (order, value)
                        try:
                            next_key, next_seq, next_value = next(generator)
                            heappush(
                                heap,
                                (next_key, next_seq, order, next_value, generator),
                            )
                        except StopIteration:
                            pass

                    keep_seqs = liveness.get(key, set())
                    for seq in sorted(best_by_seq):
                        if seq not in keep_seqs:
                            continue
                        _, value = best_by_seq[seq]
                        gate.checkpoint("merge-write")
                        if io_hook is not None:
                            io_hook("write", key)
                        output.write(
                            json.dumps(
                                {"k": key, "s": seq, "v": value},
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ) + "\n"
                        )
                        written += 1

                        if crash_point == FAULT_MERGE_PARTIAL and written >= 2:
                            output.flush()
                            os.fsync(output.fileno())
                            os._exit(CRASH_EXIT_CODE + 2)

                output.flush()
                os.fsync(output.fileno())

            gate.checkpoint("merge-finish")
            if io_hook is not None:
                io_hook("finished", merged_name)

            if crash_point == FAULT_MERGE_BEFORE_COMMIT:
                os._exit(CRASH_EXIT_CODE + 3)

            os.replace(tmp_path, final_path)
            fsync_directory(self.directory)
        except BaseException:
            # Real I/O errors should not leave a half-built temp as the only
            # intended output.  Crash injections use os._exit and bypass this.
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

        with self._lock:
            replacement: List[str] = []
            inserted = False
            for name in self._segments:
                if name in selected_set:
                    if not inserted:
                        replacement.append(merged_name)
                        inserted = True
                else:
                    replacement.append(name)
            if not inserted:
                replacement.append(merged_name)
            self._segments = replacement
            self._write_manifest_locked()

            # Rebuild the in-memory index from the new live set so it matches
            # the garbage-collected bytes on disk exactly.  The rebuild reads
            # every live segment (including the freshly merged one) through the
            # immutable segment cache.
            self._rebuild_versions_locked()

        with self._lock:
            protected_after_commit = set(self._protected_segments)
        for name in selected:
            if name in protected_after_commit:
                # A branch baseline still reads this immutable file directly.
                # It stays on disk until the branch is deleted.
                continue
            try:
                (self.directory / name).unlink()
            except FileNotFoundError:
                pass
            with self._lock:
                self._segment_cache.pop(name, None)

        return merged_name

    def _rebuild_versions_locked(self) -> None:
        rebuilt: Dict[str, Dict[int, str]] = {}
        seq_keys: Dict[int, str] = {}
        for name in list(self._segments):
            for key, entries in self._segment_versions(name).items():
                bucket = rebuilt.setdefault(key, {})
                for seq, value in entries:
                    bucket[seq] = value
                    seq_keys[seq] = key
        # Memtable commits produced after the merge started were never in the
        # selected segments and must remain in the index.
        for version in self._mem:
            rebuilt.setdefault(version.key, {})[version.seq] = version.value
            seq_keys[version.seq] = version.key
        self._versions = rebuilt
        self._seq_keys = seq_keys

    def _iter_sstable(
        self,
        name: str,
        gate: MergeGate,
        io_hook: Optional[Callable[[str, Any], None]],
    ) -> Iterator[Tuple[str, int, str]]:
        path = self.directory / name
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle):
                gate.checkpoint("merge-read")
                if io_hook is not None:
                    io_hook("read", {"segment": name, "line": line_number})
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                yield record["k"], int(record.get("s", 0)), record["v"]

    def start_merge(
        self,
        segment_names: Optional[Sequence[str]] = None,
        *,
        gate: Optional[MergeGate] = None,
        io_hook: Optional[Callable[[str, Any], None]] = None,
        crash_point: Optional[str] = None,
    ) -> Tuple[threading.Thread, MergeGate]:
        """Run :meth:`merge_segments` in a daemon thread."""
        gate = gate or MergeGate()
        thread = threading.Thread(
            target=self.merge_segments,
            args=(segment_names,),
            kwargs={
                "gate": gate,
                "io_hook": io_hook,
                "crash_point": crash_point,
            },
            name="tape-lsm-merge",
            daemon=True,
        )
        thread.start()
        return thread, gate

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.flush(force=True)
            self.wal.close()
            self._closed = True

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "directory": str(self.directory),
                "memtable_versions": len(self._mem),
                "memtable_bytes": self._mem_bytes,
                "segments": list(self._segments),
                "threshold": self.threshold,
                "commit_seq": self._commit_seq,
                "groups": sorted(self._groups),
            }
