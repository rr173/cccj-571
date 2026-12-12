"""Online backup and offline restore for the tape scheduling library.

The backup design is built around the same property the rehearsal branches
already rely on: once an SSTable has been published it is immutable, and a
flush moves every committed memtable record into such an SSTable while
clearing the WAL.  Registering a backup therefore only has to:

1. flush the main store and every branch store while holding the same locks
   that serialize commits and merges, and capture each store's live segment
   list (protecting those files from compaction deletion); and
2. let a background worker copy the captured, immutable files to the backup
   directory.  No lock that serves live writes is held while copying, so a
   stalled backup disk never blocks a reservation or a device/branch write.

Backup data lands in a content-addressed object store.  SSTables are stored
one JSON line per object, so a second recovery point shares every unchanged
record with the first one byte-for-byte: replacing two 256 KiB transcript
values only adds the two new line objects, regardless of how the live LSM
segments were merged in between.

A backup directory is only published as restorable once every object and the
manifest are durable and a completion marker has been renamed into place.
A process killed mid-copy leaves no completion marker, so the half backup is
never restored; the name can simply be registered again.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:  # pragma: no cover - import only for type checkers
    from .tape_scheduler import TapeScheduler

BACKUP_FORMAT = 1
ROOT_MARKER_NAME = "backup-root.json"
OBJECTS_DIRECTORY = "objects"
BACKUPS_DIRECTORY = "backups"
MANIFEST_NAME = "manifest.json"
STATUS_NAME = "status.json"
COMPLETION_NAME = "backup.json"

# Deterministic crash point used by the subprocess recovery tests.
FAULT_BACKUP_PARTIAL = "backup-partial"
CRASH_EXIT_CODE = 76

STATUS_PENDING = "pending"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"


class BackupError(Exception):
    """Base class for backup and restore failures."""

    code = "BACKUP_ERROR"

    def __init__(self, message: str = "", *, details: Optional[Dict[str, Any]] = None):
        super().__init__(message or self.code)
        self.message = message or self.code
        self.details = details or {}


class DuplicateBackupError(BackupError):
    code = "BACKUP_ALREADY_EXISTS"


class BackupNotFoundError(BackupError):
    code = "BACKUP_NOT_FOUND"


class IncompleteBackupError(BackupError):
    code = "BACKUP_INCOMPLETE"


class BackupCorruptError(BackupError):
    code = "BACKUP_CORRUPT"


class RestoreTargetNotEmptyError(BackupError):
    code = "RESTORE_TARGET_NOT_EMPTY"


def validate_backup_name(value: Any) -> str:
    if value is None or isinstance(value, bool):
        raise BackupError("backup name is required")
    name = str(value) if not isinstance(value, str) else value
    if not name:
        raise BackupError("backup name must be non-empty")
    if name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise BackupError(
            "backup name may not contain path separators",
        )
    return name


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        # Some filesystems do not support directory fsync; the test filesystem
        # does, and this only degrades to rename durability elsewhere.
        pass
    finally:
        os.close(fd)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp_path, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)
    _fsync_directory(path.parent)


def _atomic_write_json(path: Path, document: Dict[str, Any]) -> None:
    data = json.dumps(document, ensure_ascii=False, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(path, data)


def _read_bytes(path: Path) -> Optional[bytes]:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


@dataclass
class BackupJob:
    """Handle to one registration, copied asynchronously by a worker thread."""

    name: str
    backup_root: Path
    backup_directory: Path
    started_at: str
    fault_point: Optional[str] = None
    stall_hook: Optional[Any] = None
    status: str = STATUS_PENDING
    error: Optional[str] = None
    manifest: Optional[Dict[str, Any]] = None
    completed_at: Optional[str] = None
    _event: threading.Event = field(default_factory=threading.Event)

    @property
    def complete(self) -> bool:
        return self.status == STATUS_COMPLETE

    @property
    def failed(self) -> bool:
        return self.status == STATUS_FAILED

    def wait(self, timeout: Optional[float] = None) -> "BackupJob":
        self._event.wait(timeout)
        if not self._event.is_set():
            raise TimeoutError(f"backup {self.name!r} did not finish within {timeout}s")
        if self.failed:
            raise BackupError(self.error or f"backup {self.name!r} failed")
        return self

    def is_set(self) -> bool:
        return self._event.is_set()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "backup_root": str(self.backup_root),
            "backup_directory": str(self.backup_directory),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }


class BackupManager:
    """Manage one backup disk (root directory) and restore from it."""

    def __init__(self, backup_root: os.PathLike[str] | str) -> None:
        self.backup_root = Path(backup_root)
        self.objects_dir = self.backup_root / OBJECTS_DIRECTORY
        self.backups_dir = self.backup_root / BACKUPS_DIRECTORY
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Root layout
    # ------------------------------------------------------------------
    def ensure_root(self) -> None:
        """Create the on-disk root marker and directories.

        This touches the backup target disk, so callers running an online
        registration invoke it from the worker thread rather than the thread
        that serves live library writes.
        """
        self.backup_root.mkdir(parents=True, exist_ok=True)
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        marker = self.backup_root / ROOT_MARKER_NAME
        if not marker.exists():
            _atomic_write_json(
                marker,
                {"format": BACKUP_FORMAT, "created_at": _now()},
            )
        _fsync_directory(self.backup_root)

    def backup_directory(self, name: str) -> Path:
        return self.backups_dir / name

    def _object_path(self, digest: str) -> Path:
        return self.objects_dir / digest[:2] / digest

    def store_object(self, data: bytes) -> str:
        """Write one immutable content-addressed object, returning its hash."""
        digest = _sha256_hex(data)
        final_path = self._object_path(digest)
        if final_path.exists():
            return digest
        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = final_path.with_name(f".{digest}.{uuid.uuid4().hex}.tmp")
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, final_path)
        _fsync_directory(final_path.parent)
        return digest

    def read_object(self, digest: str) -> bytes:
        path = self._object_path(digest)
        data = path.read_bytes()
        if _sha256_hex(data) != digest:
            raise BackupCorruptError(
                f"backup object {digest!r} failed checksum verification",
            )
        return data

    # ------------------------------------------------------------------
    # Discovery of backups already committed on this disk
    # ------------------------------------------------------------------
    def list_backups(self) -> List[Dict[str, Any]]:
        if not self.backups_dir.is_dir():
            return []
        result: List[Dict[str, Any]] = []
        for entry in sorted(self.backups_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            completion = entry / COMPLETION_NAME
            if not completion.is_file():
                # A staging directory left by an interrupted copy is not a
                # visible backup; it is cleaned up when the name is retried.
                continue
            try:
                with open(completion, "r", encoding="utf-8") as handle:
                    document = json.load(handle)
            except (OSError, ValueError):
                continue
            result.append(document)
        return result

    def backup_state(self, name: str) -> Optional[Dict[str, Any]]:
        directory = self.backup_directory(name)
        completion = directory / COMPLETION_NAME
        if completion.is_file():
            with open(completion, "r", encoding="utf-8") as handle:
                return json.load(handle)
        if directory.is_dir():
            status_path = directory / STATUS_NAME
            if status_path.is_file():
                with open(status_path, "r", encoding="utf-8") as handle:
                    return json.load(handle)
        return None

    def is_complete(self, name: str) -> bool:
        return (self.backup_directory(name) / COMPLETION_NAME).is_file()

    # ------------------------------------------------------------------
    # Online registration
    # ------------------------------------------------------------------
    def start_backup(
        self,
        name: str,
        snapshot: Dict[str, Any],
        *,
        fault_point: Optional[str] = None,
        stall_hook: Optional[Any] = None,
    ) -> BackupJob:
        name = validate_backup_name(name)
        directory = self.backup_directory(name)
        completion = directory / COMPLETION_NAME
        if completion.is_file():
            raise DuplicateBackupError(
                f"completed backup {name!r} already exists on this backup disk",
            )

        job = BackupJob(
            name=name,
            backup_root=self.backup_root,
            backup_directory=directory,
            started_at=_now(),
            fault_point=fault_point,
            stall_hook=stall_hook,
        )
        worker = threading.Thread(
            target=self._run_backup,
            args=(job, snapshot),
            name=f"tape-backup-{name}",
            daemon=True,
        )
        worker.start()
        return job

    def _run_backup(self, job: BackupJob, snapshot: Dict[str, Any]) -> None:
        try:
            # Every byte of target-disk I/O happens here, never under a lock
            # that the live library needs for its own writes.
            self.ensure_root()
            directory = job.backup_directory
            if directory.exists():
                # An earlier attempt with this name never completed.  Remove
                # its staging directory; shared objects stay in the object
                # store and are reused by this attempt.
                shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True)
            _fsync_directory(self.backups_dir)
            _atomic_write_json(
                directory / STATUS_NAME,
                {
                    "status": STATUS_PENDING,
                    "name": job.name,
                    "started_at": job.started_at,
                },
            )
            self._invoke_hook(job, "pending", {"name": job.name})

            manifest = self._copy_snapshot(job, snapshot)
            manifest["name"] = job.name
            manifest["format"] = BACKUP_FORMAT
            manifest["created_at"] = job.started_at
            job.completed_at = _now()
            manifest["completed_at"] = job.completed_at

            manifest_bytes = json.dumps(
                manifest, ensure_ascii=False, sort_keys=True
            ).encode("utf-8")
            manifest_hash = self.store_object(manifest_bytes)
            _atomic_write_bytes(directory / MANIFEST_NAME, manifest_bytes)

            completion_document = {
                "status": STATUS_COMPLETE,
                "name": job.name,
                "format": BACKUP_FORMAT,
                "manifest": MANIFEST_NAME,
                "manifest_hash": manifest_hash,
                "started_at": job.started_at,
                "completed_at": job.completed_at,
            }
            _atomic_write_json(directory / COMPLETION_NAME, completion_document)
            _fsync_directory(directory)

            job.manifest = manifest
            job.status = STATUS_COMPLETE
        except BaseException as exc:  # pragma: no cover - reported on the job
            job.status = STATUS_FAILED
            job.error = str(exc) or exc.__class__.__name__
        finally:
            self._release_snapshot(snapshot)
            job._event.set()

    def _invoke_hook(self, job: BackupJob, phase: str, context: Dict[str, Any]) -> None:
        if job.stall_hook is not None:
            job.stall_hook(phase, context)

    def _copy_snapshot(
        self, job: BackupJob, snapshot: Dict[str, Any]
    ) -> Dict[str, Any]:
        object_counter = {"count": 0}

        def add_object(data: bytes) -> str:
            digest = self.store_object(data)
            object_counter["count"] += 1
            self._invoke_hook(
                job,
                "object",
                {"count": object_counter["count"], "bytes": len(data)},
            )
            if (
                job.fault_point == FAULT_BACKUP_PARTIAL
                and object_counter["count"] >= 3
            ):
                # Emulate the process being killed after only a prefix of the
                # backup objects reached the target disk.
                os._exit(CRASH_EXIT_CODE)
            return digest

        main_manifest = self._copy_store(snapshot["main"], add_object)
        groups_hash = None
        if snapshot["main"].get("groups_bytes") is not None:
            groups_hash = add_object(snapshot["main"]["groups_bytes"])
        main_manifest["groups"] = groups_hash
        branches: List[Dict[str, Any]] = []
        for branch_snapshot in snapshot["branches"]:
            branch_manifest = self._copy_store(branch_snapshot["store"], add_object)
            state_hash = add_object(branch_snapshot["state_bytes"])
            branches.append(
                {
                    "name": branch_snapshot["name"],
                    "dir": branch_snapshot["dir"],
                    "state": state_hash,
                    "store": branch_manifest,
                }
            )
        return {"main": main_manifest, "branches": branches}

    def _copy_store(
        self, store_snapshot: Dict[str, Any], add_object: Any
    ) -> Dict[str, Any]:
        manifest_hash: Optional[str] = None
        if store_snapshot["manifest_bytes"] is not None:
            manifest_hash = add_object(store_snapshot["manifest_bytes"])
        # A captured store has just been flushed, so its WAL is empty.  Store
        # the fixed empty bytes rather than reading a file that may grow later.
        wal_hash = add_object(store_snapshot["wal_bytes"])

        segments: List[Dict[str, Any]] = []
        store = store_snapshot["store"]
        for name in store_snapshot["segments"]:
            line_hashes: List[str] = []
            path = store.directory / name
            with open(path, "rb") as handle:
                for raw_line in handle:
                    if raw_line.endswith(b"\n"):
                        line = raw_line[:-1]
                    else:
                        line = raw_line
                    line_hashes.append(add_object(line))
            segments.append({"name": name, "lines": line_hashes})
        return {
            "manifest": manifest_hash,
            "wal": wal_hash,
            "segments": segments,
        }

    @staticmethod
    def _release_snapshot(snapshot: Dict[str, Any]) -> None:
        try:
            snapshot["main"]["store"].release_segments(snapshot["main"]["protected"])
        except Exception:
            pass
        for branch_snapshot in snapshot.get("branches", []):
            try:
                branch_snapshot["store"]["store"].release_segments(
                    branch_snapshot["store"]["protected"]
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Offline restore
    # ------------------------------------------------------------------
    def restore(
        self,
        name: str,
        target_directory: os.PathLike[str] | str,
    ) -> Path:
        """Materialize one completed backup into an empty directory.

        Only a completed backup (completion marker present and every referenced
        object checksum-verified) can be restored.  Nothing is written into the
        target until the whole backup has been validated, so a corrupt or half
        # finished backup never leaves a partial library behind.
        """
        name = validate_backup_name(name)
        directory = self.backup_directory(name)
        completion_path = directory / COMPLETION_NAME
        if not completion_path.is_file():
            if directory.exists():
                raise IncompleteBackupError(
                    f"backup {name!r} has no completion marker and cannot be restored",
                )
            raise BackupNotFoundError(f"backup {name!r} does not exist")

        with open(completion_path, "r", encoding="utf-8") as handle:
            completion = json.load(handle)
        manifest_path = directory / MANIFEST_NAME
        if not manifest_path.is_file():
            raise BackupCorruptError(f"backup {name!r} is missing its manifest")
        manifest_bytes = manifest_path.read_bytes()
        if _sha256_hex(manifest_bytes) != completion.get("manifest_hash"):
            raise BackupCorruptError(f"backup {name!r} manifest checksum mismatch")
        manifest = json.loads(manifest_bytes.decode("utf-8"))

        # Validate every referenced object before touching the target.
        self._verify_manifest_objects(manifest)

        target = Path(target_directory)
        if target.exists():
            if not target.is_dir() or any(target.iterdir()):
                raise RestoreTargetNotEmptyError(
                    f"restore target {str(target)!r} must be an empty directory",
                )
        else:
            target.mkdir(parents=True)

        try:
            self._restore_store(target, manifest["main"])
            groups_hash = manifest["main"].get("groups")
            if groups_hash:
                _atomic_write_bytes(
                    target / "groups.json",
                    self.read_object(groups_hash),
                )
            branches_dir = target / "device-branches"
            for branch in manifest.get("branches", []):
                branch_dir = branches_dir / branch["dir"]
                branch_dir.mkdir(parents=True, exist_ok=True)
                self._restore_store(branch_dir, branch["store"])
                _atomic_write_bytes(
                    branch_dir / "branch.json",
                    self.read_object(branch["state"]),
                )
                _fsync_directory(branch_dir)
            if branches_dir.is_dir():
                _fsync_directory(branches_dir)
            _fsync_directory(target)
        except BaseException:
            # Never leave a half-restored library pretending to be usable.
            shutil.rmtree(target, ignore_errors=True)
            raise
        return target

    def _verify_manifest_objects(self, manifest: Dict[str, Any]) -> None:
        stores = [manifest["main"]]
        stores.extend(branch["store"] for branch in manifest.get("branches", []))
        state_hashes = [branch["state"] for branch in manifest.get("branches", [])]
        referenced: List[str] = list(state_hashes)
        if manifest["main"].get("groups"):
            referenced.append(manifest["main"]["groups"])
        for store_manifest in stores:
            if store_manifest.get("manifest") is not None:
                referenced.append(store_manifest["manifest"])
            referenced.append(store_manifest["wal"])
            for segment in store_manifest["segments"]:
                referenced.extend(segment["lines"])
        missing: List[str] = []
        for digest in referenced:
            path = self._object_path(digest)
            if not path.is_file():
                missing.append(digest)
                continue
            # Checksum verification happens through read_object at restore
            # time; pre-warming the check here keeps corrupt objects from
            # touching the target directory.
            if _sha256_hex(path.read_bytes()) != digest:
                raise BackupCorruptError(
                    f"backup object {digest!r} failed checksum verification",
                )
        if missing:
            raise BackupCorruptError(
                f"backup is missing {len(missing)} object(s): {missing[:3]}",
            )

    def _restore_store(self, directory: Path, store_manifest: Dict[str, Any]) -> None:
        manifest_hash = store_manifest.get("manifest")
        if manifest_hash is not None:
            _atomic_write_bytes(
                directory / "manifest.json",
                self.read_object(manifest_hash),
            )
        _atomic_write_bytes(
            directory / "wal.log",
            self.read_object(store_manifest["wal"]),
        )
        for segment in store_manifest["segments"]:
            pieces = [
                self.read_object(line_hash) + b"\n"
                for line_hash in segment["lines"]
            ]
            _atomic_write_bytes(
                directory / segment["name"],
                b"".join(pieces),
            )
        _fsync_directory(directory)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ----------------------------------------------------------------------
# Snapshot capture driven by the live TapeScheduler
# ----------------------------------------------------------------------
def capture_library_snapshot(db: "TapeScheduler") -> Dict[str, Any]:
    """Capture one consistent committed point without stopping the library.

    All stores are flushed first so the snapshot consists solely of immutable
    SSTables plus an empty WAL.  The live segment files are protected from
    compaction for the copy's lifetime and released again once copying ends.
    Device locks are held only for this short, local-disk phase; backup-target
    I/O happens later without any of these locks.
    """
    import json as _json

    with db._device_lock:
        db._ensure_open()

        with db.store._lock:
            db.store.flush(force=True)
            # Make sure proof-group metadata is checkpointed at the same
            # committed point as the flushed SSTables before capturing it.
            db.store._write_groups_state_locked()
            main_segments = db.store.capture_protected_segments()
        main_snapshot = {
            "store": db.store,
            "segments": list(main_segments),
            "protected": list(main_segments),
            "manifest_bytes": _read_bytes(db.store._manifest_path),
            # Proof-group baselines and pending queues live next to the
            # manifest.  None means a library that never registered a group.
            "groups_bytes": _read_bytes(db.store._groups_path),
            # A flush makes the durable SSTables the sole source of truth and
            # clears the WAL; read whatever tail remains so the snapshot is
            # never coupled to that internal invariant.
            "wal_bytes": _read_bytes(db.store.wal.path) or b"",
        }

        branch_snapshots: List[Dict[str, Any]] = []
        for branch_name in sorted(db._branches):
            branch = db._branches[branch_name]
            with branch._lock:
                branch._ensure_open()
                branch.store.flush(force=True)
                segments = branch.store.capture_protected_segments()
                manifest_bytes = _read_bytes(branch.store._manifest_path)
                wal_bytes = _read_bytes(branch.store.wal.path) or b""
                state_bytes = _read_bytes(branch._state_path)
                if state_bytes is None:
                    state_bytes = _json.dumps(
                        {
                            "version": 1,
                            "name": branch.name,
                            "baseline_segments": list(branch._baseline_segments),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                branch_snapshots.append(
                    {
                        "name": branch.name,
                        "dir": branch.directory.name,
                        "state_bytes": state_bytes,
                        "store": {
                            "store": branch.store,
                            "segments": list(segments),
                            "protected": list(segments),
                            "manifest_bytes": manifest_bytes,
                            "wal_bytes": wal_bytes,
                        },
                    }
                )

    return {"main": main_snapshot, "branches": branch_snapshots}
