"""A small, thread-safe LSM key-value store used by the tape scheduler.

The implementation has the parts required by the acceptance scenario:

* a framed, checksummed write-ahead log so a torn tail is ignored on recovery;
* an in-memory sorted memtable;
* sorted JSON-lines SSTables flushed atomically via temp file + rename;
* a manifest describing the live SSTables;
* a streaming merge/compaction that never holds the metadata lock while doing
  disk I/O; and
* injection points for deterministic partial-WAL and interrupted-merge recovery
  tests.

The store is intentionally standard-library only.  Domain records are ordinary
key/value records in this same local LSM directory.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import zlib
from heapq import heappop, heappush
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

WAL_MAGIC = b"TAPELSM"
WAL_HEADER = struct.Struct(">7sII")  # magic, payload length, CRC32(payload)
CRASH_EXIT_CODE = 73

FAULT_WAL_PARTIAL = "wal-partial"
FAULT_WAL_COMPLETE_UNACKED = "wal-complete-unacked"
FAULT_MERGE_PARTIAL = "merge-partial-write"
FAULT_MERGE_BEFORE_COMMIT = "merge-before-commit"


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


class LSMStore:
    """Thread-safe LSM key-value store with WAL, SSTables and merge."""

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
        self._mem: Dict[str, str] = {}
        self._mem_bytes = 0
        self._segments: List[str] = []
        self._segment_seq = 0
        self._closed = False
        # Segment files referenced by a branch baseline must never be removed:
        # branches read those immutable files directly instead of copying them.
        self._protected_segments: set[str] = set()

        self._manifest_path = self.directory / self.MANIFEST_NAME
        self.wal = WriteAheadLog(self.directory / self.WAL_NAME, fault_point)
        # Segment files are immutable, so their parsed contents can be cached.
        # Values are shared string objects; this keeps repeated point reads of
        # large values cheap without changing on-disk representation.
        self._segment_cache: Dict[str, Dict[str, str]] = {}

        self._load_manifest()
        self._replay_wal()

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

    def _replay_wal(self) -> None:
        for payload in self.wal.recover()[0]:
            try:
                record = json.loads(payload.decode("utf-8"))
                key = record["k"]
                value = record["v"]
            except (UnicodeDecodeError, ValueError, KeyError, TypeError):
                # A valid framed record with an unsupported payload is skipped
                # rather than preventing recovery of earlier committed records.
                continue
            self._mem[key] = value
            self._mem_bytes += len(key) + len(value)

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

    # ------------------------------------------------------------------
    # Ordinary key/value API
    # ------------------------------------------------------------------
    def put(self, key: str, value: str) -> None:
        if not isinstance(key, str):
            raise TypeError("LSM keys must be strings")
        if not isinstance(value, str):
            raise TypeError("LSM values must be strings")

        payload = json.dumps(
            {"k": key, "v": value}, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

        with self._lock:
            self.wal.append(payload)

            # This fault is after the complete WAL frame is durable but before
            # the process can answer.  Recovery must apply the whole record.
            if self.fault_point == FAULT_WAL_COMPLETE_UNACKED:
                os._exit(CRASH_EXIT_CODE + 1)

            old_size = len(key) + len(value)
            if key in self._mem:
                old_key_value = self._mem[key]
                self._mem_bytes -= len(key) + len(old_key_value)
            self._mem[key] = value
            self._mem_bytes += old_size

            if self._mem_bytes >= self.threshold:
                self._flush_locked()

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            if key in self._mem:
                return self._mem[key]
            segment_names = list(self._segments)

        # Newest segment is at the end of the oldest-to-newest list.
        for name in reversed(segment_names):
            value = self._read_key_from_segment(key, name)
            if value is not None:
                return value
        return None

    def _segment_records(self, name: str) -> Dict[str, str]:
        """Return the parsed records of one immutable segment, cached."""
        with self._lock:
            cached = self._segment_cache.get(name)
        if cached is not None:
            return cached
        records: Dict[str, str] = {}
        path = self.directory / name
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    records[record["k"]] = record["v"]
        except FileNotFoundError:
            records = {}
        with self._lock:
            self._segment_cache[name] = records
        return records

    def _read_key_from_segment(self, key: str, name: str) -> Optional[str]:
        return self._segment_records(name).get(key)

    def scan_prefix(self, prefix: str) -> Dict[str, str]:
        """Return the latest value for every key with ``prefix``."""
        with self._lock:
            result = {
                key: value for key, value in self._mem.items()
                if key.startswith(prefix)
            }
            segment_names = list(self._segments)

        for name in reversed(segment_names):
            for key, value in self._segment_records(name).items():
                if key.startswith(prefix) and key not in result:
                    result[key] = value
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
        for name in reversed(list(names)):
            value = self._read_key_from_segment(key, name)
            if value is not None:
                return value
        return None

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
        result: Dict[str, str] = {}
        for name in reversed(list(names)):
            for key, value in self._segment_records(name).items():
                if key.startswith(prefix) and key not in result:
                    result[key] = value
        return result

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

        items = sorted(self._mem.items(), key=lambda item: item[0])
        segment_name = self._next_segment_name_locked()
        final_path = self.directory / segment_name
        self._write_sstable(final_path, items)

        self._segments.append(segment_name)
        self._write_manifest_locked()

        # The SSTable is now the durable copy of this memtable.  The WAL can
        # be reused; all later writes have their own frames after this point
        # and no concurrent writer can enter because the store lock is held.
        self.wal.clear()
        self._mem.clear()
        self._mem_bytes = 0
        return segment_name

    @staticmethod
    def _write_sstable(path: Path, items: Sequence[Tuple[str, str]]) -> None:
        tmp_path = Path(str(path) + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            for key, value in items:
                record = json.dumps(
                    {"k": key, "v": value}, ensure_ascii=False, separators=(",", ":")
                )
                handle.write(record + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        fsync_directory(path.parent)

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
        io_hook: Optional[Callable[[str, Any], None]] = None,
        crash_point: Optional[str] = None,
    ) -> Optional[str]:
        """Merge sorted SSTables into one newer SSTable.

        The merge writes a temporary file and only commits the new manifest
        after the complete merged file is durable.  Old files are removed only
        after that commit.  A crash at any earlier point therefore leaves the
        previously live segments usable.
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

        final_path = self.directory / merged_name
        tmp_path = Path(str(final_path) + ".tmp")

        heap: List[Tuple[str, int, str, Iterator[Tuple[str, str]]]] = []
        for order, name in enumerate(selected):
            generator = self._iter_sstable(name, gate, io_hook)
            try:
                key, value = next(generator)
            except StopIteration:
                continue
            heappush(heap, (key, order, value, generator))

        written = 0
        try:
            with open(tmp_path, "w", encoding="utf-8") as output:
                while heap:
                    key = heap[0][0]
                    best_value: Optional[str] = None
                    best_order = -1

                    # Merge all streams containing this key.  Segment order is
                    # oldest-to-newest, so the largest order wins duplicates.
                    while heap and heap[0][0] == key:
                        _, order, value, generator = heappop(heap)
                        if order >= best_order:
                            best_order = order
                            best_value = value
                        try:
                            next_key, next_value = next(generator)
                            heappush(
                                heap,
                                (next_key, order, next_value, generator),
                            )
                        except StopIteration:
                            pass

                    gate.checkpoint("merge-write")
                    if io_hook is not None:
                        io_hook("write", key)
                    output.write(
                        json.dumps(
                            {"k": key, "v": best_value},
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

        return merged_name

    def _iter_sstable(
        self,
        name: str,
        gate: MergeGate,
        io_hook: Optional[Callable[[str, Any], None]],
    ) -> Iterator[Tuple[str, str]]:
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
                yield record["k"], record["v"]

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
                "memtable_keys": len(self._mem),
                "memtable_bytes": self._mem_bytes,
                "segments": list(self._segments),
                "threshold": self.threshold,
            }
