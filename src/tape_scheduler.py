"""Tape transcription scheduling built on the local LSM store.

The public API is intentionally tolerant of common naming conventions while
keeping one clear contract:

* :meth:`TapeScheduler.configure_controller` installs a controller's fixed
  capacity and the tape drives attached to it.
* :meth:`TapeScheduler.reserve` atomically reserves one unique booking for one
  drive over one contiguous integer slot range at one positive bandwidth.
* :meth:`TapeScheduler.cancel` releases every slot and bandwidth unit.
* :meth:`TapeScheduler.begin_read_transaction` opens an MVCC-style immutable
  snapshot; both reservation and bandwidth queries on that transaction observe
  the same committed state.
* :meth:`TapeScheduler.create_device_branch` cuts a named, copy-on-write
  rehearsal branch of the ``device/`` key space.  The main library and every
  branch can then overwrite or add device keys without affecting each other,
  and each view supports its own immutable read transaction.

Rejection outcomes are represented by :class:`ReservationResult` codes and by
matching exception types for callers that prefer exceptions.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import quote as _url_quote

from .backup import (
    BackupError,
    BackupManager,
    BackupJob,
    BackupNotFoundError,
    DuplicateBackupError,
    capture_library_snapshot,
    validate_backup_name,
)
from .lsm_store import LSMStore, MergeGate

CONFIG_KEY = "tape:config:v1"
RESERVATION_PREFIX = "tape:reservation:"

# Device-state rehearsal branches cover only ordinary string keys beneath this
# prefix.  Scheduling records and all other keys are outside the branch scope.
DEVICE_PREFIX = "device/"
BRANCHES_DIRECTORY = "device-branches"

# Proof groups track ordinary transcript submissions beneath this prefix.
PROOF_PREFIX = "proof/"

STATUS_ACTIVE = "active"
STATUS_CANCELLED = "cancelled"

CODE_ACCEPTED = "ACCEPTED"
CODE_CANCELLED = "CANCELLED"
CODE_ALREADY_CANCELLED = "ALREADY_CANCELLED"
CODE_DUPLICATE_ID = "DUPLICATE_RESERVATION_ID"
CODE_DRIVE_BUSY = "DRIVE_OCCUPIED"
CODE_BANDWIDTH_EXCEEDED = "BANDWIDTH_INSUFFICIENT"
CODE_INVALID_ARGUMENT = "INVALID_ARGUMENT"
CODE_UNKNOWN_CONTROLLER = "UNKNOWN_CONTROLLER"
CODE_UNKNOWN_DRIVE = "UNKNOWN_DRIVE"
CODE_RESERVATION_NOT_FOUND = "RESERVATION_NOT_FOUND"
CODE_CONFIGURATION_ERROR = "CONFIGURATION_ERROR"

ReservationId = str
DriveId = str
ControllerId = str
Slot = int
Bandwidth = int


class TapeSchedulerError(Exception):
    """Base class for scheduler errors."""

    code = "SCHEDULER_ERROR"

    def __init__(self, message: str = "", *, details: Optional[Dict[str, Any]] = None):
        super().__init__(message or self.code)
        self.message = message or self.code
        self.details = details or {}


class ConfigurationError(TapeSchedulerError):
    code = CODE_CONFIGURATION_ERROR


class InvalidReservationError(TapeSchedulerError):
    code = CODE_INVALID_ARGUMENT


class DuplicateReservationError(TapeSchedulerError):
    code = CODE_DUPLICATE_ID


class DriveOccupiedError(TapeSchedulerError):
    code = CODE_DRIVE_BUSY


class BandwidthExceededError(TapeSchedulerError):
    code = CODE_BANDWIDTH_EXCEEDED


class UnknownControllerError(TapeSchedulerError):
    code = CODE_UNKNOWN_CONTROLLER


class UnknownDriveError(TapeSchedulerError):
    code = CODE_UNKNOWN_DRIVE


class ReservationNotFoundError(TapeSchedulerError):
    code = CODE_RESERVATION_NOT_FOUND


class TransactionClosedError(TapeSchedulerError):
    code = "TRANSACTION_CLOSED"


class BranchError(TapeSchedulerError):
    """Base class for device-state rehearsal branch errors."""

    code = "BRANCH_ERROR"


class DuplicateBranchError(BranchError):
    code = "BRANCH_ALREADY_EXISTS"


class BranchNotFoundError(BranchError):
    code = "BRANCH_NOT_FOUND"


class InvalidBranchError(BranchError):
    code = "INVALID_BRANCH"


class ProofGroupError(TapeSchedulerError):
    """Base class for proof-group acknowledgement errors."""

    code = "PROOF_GROUP_ERROR"


class DuplicateProofGroupError(ProofGroupError):
    code = "PROOF_GROUP_ALREADY_EXISTS"


class ProofGroupNotFoundError(ProofGroupError):
    code = "PROOF_GROUP_NOT_FOUND"


class InvalidProofGroupError(ProofGroupError):
    code = "INVALID_PROOF_GROUP"


class StaleProofBatchError(ProofGroupError):
    """A claimed batch is no longer the group's pending queue head."""

    code = "PROOF_BATCH_STALE"


@dataclass(frozen=True)
class Reservation:
    """An immutable, fully persisted reservation record."""

    id: str
    controller_id: str
    drive_id: str
    slots: Tuple[int, ...]
    bandwidth: int
    status: str = STATUS_ACTIVE
    revision: int = 1
    created_seq: int = 0
    updated_seq: int = 0
    cancelled_seq: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def start_slot(self) -> int:
        return self.slots[0]

    @property
    def end_slot(self) -> int:
        return self.slots[-1]

    @property
    def is_active(self) -> bool:
        return self.status == STATUS_ACTIVE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "controller_id": self.controller_id,
            "drive_id": self.drive_id,
            "slots": list(self.slots),
            "bandwidth": self.bandwidth,
            "status": self.status,
            "revision": self.revision,
            "created_seq": self.created_seq,
            "updated_seq": self.updated_seq,
            "cancelled_seq": self.cancelled_seq,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Reservation":
        slots = tuple(int(slot) for slot in data.get("slots", ()))
        return cls(
            id=str(data["id"]),
            controller_id=str(data["controller_id"]),
            drive_id=str(data["drive_id"]),
            slots=slots,
            bandwidth=int(data["bandwidth"]),
            status=str(data.get("status", STATUS_ACTIVE)),
            revision=int(data.get("revision", 1)),
            created_seq=int(data.get("created_seq", 0)),
            updated_seq=int(data.get("updated_seq", 0)),
            cancelled_seq=data.get("cancelled_seq"),
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


@dataclass
class ReservationResult:
    """Outcome of a reserve or cancel operation."""

    accepted: bool
    code: str
    message: str = ""
    reservation: Optional[Reservation] = None
    conflicting_reservation_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.accepted

    @property
    def success(self) -> bool:
        return self.accepted

    def __bool__(self) -> bool:
        return self.accepted

    def raise_if_rejected(self) -> Reservation:
        if self.accepted and self.reservation is not None:
            return self.reservation
        exception_type = {
            CODE_DUPLICATE_ID: DuplicateReservationError,
            CODE_DRIVE_BUSY: DriveOccupiedError,
            CODE_BANDWIDTH_EXCEEDED: BandwidthExceededError,
            CODE_UNKNOWN_CONTROLLER: UnknownControllerError,
            CODE_UNKNOWN_DRIVE: UnknownDriveError,
            CODE_CONFIGURATION_ERROR: ConfigurationError,
            CODE_RESERVATION_NOT_FOUND: ReservationNotFoundError,
            CODE_INVALID_ARGUMENT: InvalidReservationError,
        }.get(self.code, TapeSchedulerError)
        raise exception_type(self.message, details=self.details)


@dataclass(frozen=True)
class ScheduleSnapshot:
    version: int
    config: Dict[str, Any]
    reservations: Dict[str, Reservation]
    drive_slots: Dict[Tuple[str, int], str]
    controller_usage: Dict[Tuple[str, int], int]
    device_values: Dict[str, str] = field(default_factory=dict)


class ReadTransaction:
    """A read-only transaction bound to one committed scheduler snapshot.

    The snapshot is copied when the transaction is opened.  Later commits,
    cancellations and rebookings cannot change either query result.
    """

    def __init__(self, snapshot: ScheduleSnapshot):
        self._snapshot = snapshot
        self._closed = False

    @property
    def version(self) -> int:
        return self._snapshot.version

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise TransactionClosedError("read transaction is closed")

    def get_reservation(self, reservation_id: Union[str, int]) -> Optional[Reservation]:
        """Return the reservation as of the snapshot, including cancelled IDs."""
        self._ensure_open()
        return self._snapshot.reservations.get(_identifier(reservation_id))

    def reservation_status(self, reservation_id: Union[str, int]) -> Optional[str]:
        """Return ``active``, ``cancelled``, or ``None`` if the ID was never used."""
        self._ensure_open()
        reservation = self.get_reservation(reservation_id)
        return reservation.status if reservation is not None else None

    def get_status(self, reservation_id: Union[str, int]) -> Optional[str]:
        return self.reservation_status(reservation_id)

    def controller_bandwidth(self, controller_id: Union[str, int], slot: int) -> int:
        """Return reserved bandwidth for one controller and integer slot."""
        self._ensure_open()
        cid = _identifier(controller_id)
        slot = _integer_slot(slot)
        if cid not in self._snapshot.config.get("controllers", {}):
            raise UnknownControllerError(
                f"unknown controller {cid!r}", details={"controller_id": cid}
            )
        return self._snapshot.controller_usage.get((cid, slot), 0)

    # Descriptive aliases used by acceptance callers.
    get_controller_bandwidth = controller_bandwidth
    bandwidth_at_slot = controller_bandwidth
    used_bandwidth = controller_bandwidth
    reserved_bandwidth = controller_bandwidth
    controller_reserved_bandwidth = controller_bandwidth
    get_controller_reserved_bandwidth = controller_bandwidth

    def controller_capacity(self, controller_id: Union[str, int]) -> int:
        self._ensure_open()
        cid = _identifier(controller_id)
        controller = self._snapshot.config.get("controllers", {}).get(cid)
        if controller is None:
            raise UnknownControllerError(f"unknown controller {cid!r}")
        return int(controller["capacity_mbps"])

    def drive_reservation_at_slot(
        self, drive_id: Union[str, int], slot: int
    ) -> Optional[str]:
        """Return the active reservation ID occupying a drive/slot."""
        self._ensure_open()
        return self._snapshot.drive_slots.get((_identifier(drive_id), _integer_slot(slot)))

    def list_reservations(self, status: Optional[str] = None) -> List[Reservation]:
        self._ensure_open()
        result = list(self._snapshot.reservations.values())
        if status is not None:
            result = [item for item in result if item.status == status]
        return sorted(result, key=lambda item: (item.created_seq, item.id))

    def snapshot_dict(self) -> Dict[str, Any]:
        self._ensure_open()
        return {
            "version": self._snapshot.version,
            "config": copy.deepcopy(self._snapshot.config),
            "reservations": {
                rid: reservation.to_dict()
                for rid, reservation in self._snapshot.reservations.items()
            },
            "controller_usage": {
                f"{cid}\u0000{slot}": usage
                for (cid, slot), usage in self._snapshot.controller_usage.items()
            },
        }

    # ------------------------------------------------------------------
    # Device state visible at the same commit point
    # ------------------------------------------------------------------
    def get_device(self, key: str) -> Optional[str]:
        """Return a ``device/`` value fixed when this transaction opened."""
        self._ensure_open()
        if not isinstance(key, str) or not key.startswith(DEVICE_PREFIX):
            raise InvalidBranchError(
                f"device reads only cover {DEVICE_PREFIX!r} keys",
                details={"key": key},
            )
        return self._snapshot.device_values.get(key)

    device_get = get_device
    get_device_state = get_device

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "ReadTransaction":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


class DeviceBranch:
    """A named rehearsal branch for ``device/`` state inside one library.

    A branch covers exactly the ordinary string keys beneath
    :data:`DEVICE_PREFIX`.  Its baseline is the parent's committed device
    state at creation time.  The baseline is stored as a reference to the
    parent's immutable SSTables, so creating a branch copies no values at all.
    A branch's own writes, plus any value that must be frozen because the
    parent later overwrote it, live in a private LSM store below the library.

    Reads overlay, from highest to lowest precedence: branch writes, frozen
    baseline values, frozen "absent" markers, and the parent's baseline
    SSTables.  Every layer is immutable, so a write in one view can never
    change another view.
    """

    OWN_PREFIX = "own:"
    FROZEN_PREFIX = "frz:"
    ABSENT_PREFIX = "abs:"

    def __init__(
        self,
        parent: "TapeScheduler",
        name: str,
        directory: Path,
        *,
        baseline_segments: Sequence[str],
        threshold: int = 64 * 1024,
        fault_point: Optional[str] = None,
    ) -> None:
        self.parent = parent
        self.name = name
        self.directory = directory
        self.threshold = threshold
        self.fault_point = fault_point
        self._lock = threading.RLock()
        self._closed = False
        self._baseline_segments: List[str] = list(baseline_segments)

        self.directory.mkdir(parents=True, exist_ok=True)
        # A branch directory is committed with a single atomic rename.  Any
        # staging directory left by an interrupted creation is not a branch.
        for leftover in self.directory.glob(".*.tmp"):
            shutil.rmtree(leftover, ignore_errors=True)
        self.store = LSMStore(
            self.directory,
            threshold=threshold,
            fault_point=fault_point,
        )
        self._state_path = self.directory / "branch.json"

    # -- persistence ---------------------------------------------------
    def _write_state_locked(self) -> None:
        state = {
            "version": 1,
            "name": self.name,
            "baseline_segments": list(self._baseline_segments),
        }
        tmp_path = self._state_path.with_name(self._state_path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._state_path)
        _fsync_directory(self.directory)

    # -- baseline maintenance (parent holds its device lock) -----------
    def _replace_baseline_segments(self, mapping: Mapping[str, str]) -> bool:
        with self._lock:
            changed = False
            replaced: List[str] = []
            for name in self._baseline_segments:
                new_name = mapping.get(name, name)
                if new_name != name:
                    changed = True
                replaced.append(new_name)
            if not changed:
                return False
            # Several baseline files can collapse into one merged file.  Keep
            # the *last* occurrence: the merged file's recency equals the
            # newest file it replaced, so oldest-to-newest order is preserved.
            replacement: List[str] = []
            for index, name in enumerate(replaced):
                if name in replaced[index + 1:]:
                    continue
                replacement.append(name)
            self._baseline_segments = replacement
            self._write_state_locked()
            return True

    def _freeze(self, key: str, value: Optional[str]) -> None:
        """Remember a parent value as it was when this branch was created."""
        with self._lock:
            if self.store.get(self.OWN_PREFIX + key) is not None:
                # A branch write already shadows the parent permanently.
                return
            if self.store.get(self.FROZEN_PREFIX + key) is not None:
                return
            if self.store.get(self.ABSENT_PREFIX + key) is not None:
                return
            if value is None:
                self.store.put(self.ABSENT_PREFIX + key, "1")
            else:
                self.store.put(self.FROZEN_PREFIX + key, value)

    # -- key scope -----------------------------------------------------
    @staticmethod
    def _check_key(key: str) -> None:
        if not isinstance(key, str):
            raise InvalidBranchError("device keys must be strings")
        if not key.startswith(DEVICE_PREFIX):
            raise InvalidBranchError(
                f"device branch only covers keys starting with {DEVICE_PREFIX!r}",
                details={"key": key},
            )

    def _ensure_open(self) -> None:
        if self._closed or self.parent._closed:
            raise BranchError(f"device branch {self.name!r} is closed")

    # -- public API ----------------------------------------------------
    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def baseline_segments(self) -> List[str]:
        with self._lock:
            return list(self._baseline_segments)

    def get(self, key: str) -> Optional[str]:
        """Read one device key from this branch's isolated view.

        Branch reads take only the branch lock.  A parent merge swaps baseline
        segments under that same lock before deleting any old file, so reads
        remain correct (and non-blocking) even while merge I/O is paused.
        """
        self._check_key(key)
        with self._lock:
            self._ensure_open()
            value = self.store.get(self.OWN_PREFIX + key)
            if value is not None:
                return value
            value = self.store.get(self.FROZEN_PREFIX + key)
            if value is not None:
                return value
            if self.store.get(self.ABSENT_PREFIX + key) is not None:
                return None
            return self.parent.store.get_from_segments(
                key, self._baseline_segments
            )

    def put(self, key: str, value: str) -> None:
        """Write one device key to this branch only."""
        self._check_key(key)
        if not isinstance(value, str):
            raise InvalidBranchError("device values must be strings")
        with self._lock:
            self._ensure_open()
            self.store.put(self.OWN_PREFIX + key, value)

    set = put
    write = put
    db_set = put
    put_kv = put
    db_get = get
    get_kv = get
    read = get

    def _view_locked(self, prefix: str) -> Dict[str, str]:
        result = self.parent.store.segment_view(
            self._baseline_segments, prefix
        )
        for key, value in self.store.scan_prefix(self.FROZEN_PREFIX).items():
            result[key[len(self.FROZEN_PREFIX):]] = value
        for key in self.store.scan_prefix(self.ABSENT_PREFIX):
            result.pop(key[len(self.ABSENT_PREFIX):], None)
        for key, value in self.store.scan_prefix(self.OWN_PREFIX).items():
            result[key[len(self.OWN_PREFIX):]] = value
        return result

    def scan(self, prefix: str = DEVICE_PREFIX) -> Dict[str, str]:
        """Return this complete device view as of one committed point."""
        self._check_key(prefix)
        with self._lock:
            self._ensure_open()
            return self._view_locked(prefix)

    def begin_read_transaction(self) -> "DeviceReadTransaction":
        """Open a read-only transaction fixed at this branch's commit point."""
        with self._lock:
            self._ensure_open()
            snapshot = self._view_locked(DEVICE_PREFIX)
        return DeviceReadTransaction(DeviceSnapshot(self.name, snapshot))

    read_transaction = begin_read_transaction
    open_read_transaction = begin_read_transaction
    begin_read_only_transaction = begin_read_transaction
    open_read_only_transaction = begin_read_transaction
    begin_snapshot = begin_read_transaction
    open_snapshot = begin_read_transaction
    snapshot = begin_read_transaction

    def flush(self) -> None:
        with self._lock:
            self._ensure_open()
            self.store.flush(force=True)

    def compact(
        self,
        *,
        gate: Optional[MergeGate] = None,
        io_hook: Optional[Any] = None,
        crash_point: Optional[str] = None,
    ) -> Optional[str]:
        with self._lock:
            self._ensure_open()
            return self.store.merge_segments(
                gate=gate, io_hook=io_hook, crash_point=crash_point
            )

    merge = compact

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            info = self.store.stats()
        info["branch"] = self.name
        info["baseline_segments"] = list(self._baseline_segments)
        return info

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._write_state_locked()
            self.store.close()
            self._closed = True

    def __enter__(self) -> "DeviceBranch":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


@dataclass(frozen=True)
class DeviceSnapshot:
    name: str
    values: Dict[str, str]


class DeviceReadTransaction:
    """Immutable multi-key device snapshot for the main library or a branch."""

    def __init__(self, snapshot: DeviceSnapshot):
        self._snapshot = snapshot
        self._closed = False

    @property
    def branch_name(self) -> str:
        return self._snapshot.name

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise TransactionClosedError("read transaction is closed")

    def get(self, key: str) -> Optional[str]:
        self._ensure_open()
        if not isinstance(key, str) or not key.startswith(DEVICE_PREFIX):
            raise InvalidBranchError(
                f"device read transactions only cover {DEVICE_PREFIX!r} keys",
                details={"key": key},
            )
        return self._snapshot.values.get(key)

    db_get = get
    get_kv = get
    read = get

    def get_many(self, keys: Sequence[str]) -> Dict[str, Optional[str]]:
        self._ensure_open()
        return {key: self.get(key) for key in keys}

    read_many = get_many

    def snapshot_dict(self) -> Dict[str, str]:
        self._ensure_open()
        return dict(self._snapshot.values)

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "DeviceReadTransaction":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


@dataclass(frozen=True)
class ProofSubmission:
    """One pending transcript submission as seen through a group view."""

    key: str
    value: str
    commit_id: int

    @property
    def seq(self) -> int:
        return self.commit_id

    def as_tuple(self) -> Tuple[str, int, str]:
        """The (key, commit id, full text) triple an acknowledgement expects."""
        return (self.key, self.commit_id, self.value)

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "value": self.value, "commit_id": self.commit_id}


@dataclass(frozen=True)
class ProofSnapshot:
    """Immutable group view captured at one commit point."""

    name: str
    prefix: str
    registered_commit_id: int
    baseline: Dict[str, str]
    pending: Tuple[ProofSubmission, ...]
    commit_seq: int


class ProofReadTransaction:
    """A read-only transaction over one proof group, fixed at open time.

    Both baseline lookups and pending-queue claims observe the same committed
    point: later transcript submissions or acknowledgements never change any
    answer returned through this transaction.
    """

    def __init__(self, snapshot: ProofSnapshot):
        self._snapshot = snapshot
        self._closed = False

    @property
    def group_name(self) -> str:
        return self._snapshot.name

    @property
    def prefix(self) -> str:
        return self._snapshot.prefix

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise TransactionClosedError("proof read transaction is closed")

    def get_baseline(self, key: str) -> Optional[str]:
        """Return this group's acknowledged full text for one key.

        A key the group has never acknowledged (including a key outside its
        prefix, or one that already exists but has not reached the signed
        baseline) is invisible until it is acknowledged by this group.
        """
        self._ensure_open()
        if not isinstance(key, str) or not key.startswith(self._snapshot.prefix):
            return None
        return self._snapshot.baseline.get(key)

    # Descriptive aliases used by acceptance callers.
    get = get_baseline
    read = get_baseline
    db_get = get_baseline
    get_signed = get_baseline
    get_acknowledged = get_baseline

    def baseline(self) -> Dict[str, str]:
        self._ensure_open()
        return dict(self._snapshot.baseline)

    def list_baseline_keys(self) -> List[str]:
        self._ensure_open()
        return sorted(self._snapshot.baseline)

    def claim(self, limit: int) -> List[ProofSubmission]:
        """Return the earliest ``limit`` pending submissions at open time.

        Claiming never advances the group's progress; calling it repeatedly or
        from several transactions returns the same head.
        """
        self._ensure_open()
        number = _positive_int(limit, "claim limit")
        return list(self._snapshot.pending[:number])

    claim_pending = claim
    fetch_pending = claim
    pending = claim

    def pending_count(self) -> int:
        self._ensure_open()
        return len(self._snapshot.pending)

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "ProofReadTransaction":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


@dataclass(frozen=True)
class ProofAckResult:
    """Outcome of one batch acknowledgement."""

    accepted: bool
    code: str
    group: str
    commit_id: int
    advanced: int
    remaining_commit_ids: Tuple[int, ...]
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.accepted

    def __bool__(self) -> bool:
        return self.accepted


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class ProofGroup:
    """Handle for one registered proof group inside a tape scheduler.

    The handle itself is lightweight; every operation reads or mutates the
    shared library under the scheduler's commit lock.  Opening a read
    transaction copies an immutable group snapshot, so two proof readers never
    observe a half-applied acknowledgement.
    """

    def __init__(self, db: "TapeScheduler", name: str) -> None:
        self._db = db
        self.name = name

    @property
    def prefix(self) -> str:
        return self._db.proof_group_prefix(self.name)

    def begin_read_transaction(self) -> ProofReadTransaction:
        return self._db.begin_proof_read_transaction(self.name)

    # Aliases matching the rest of the scheduler's tolerant naming surface.
    read_transaction = begin_read_transaction
    open_read_transaction = begin_read_transaction
    begin_read_only_transaction = begin_read_transaction
    open_read_only_transaction = begin_read_transaction
    begin_snapshot = begin_read_transaction
    open_snapshot = begin_read_transaction
    transaction = begin_read_transaction
    snapshot = begin_read_transaction

    def get_baseline(self, key: str) -> Optional[str]:
        with self.begin_read_transaction() as tx:
            return tx.get_baseline(key)

    get = get_baseline
    read = get_baseline
    db_get = get_baseline

    def claim(self, limit: int) -> List[ProofSubmission]:
        with self.begin_read_transaction() as tx:
            return tx.claim(limit)

    claim_pending = claim
    fetch_pending = claim

    def ack(
        self, entries: Sequence[Union[ProofSubmission, Tuple[str, int, str], Mapping[str, Any]]]
    ) -> ProofAckResult:
        return self._db.acknowledge_proof_batch(self.name, entries)

    acknowledge = ack
    sign = ack
    ack_batch = ack

    def ack_claim(self, limit: int) -> ProofAckResult:
        """Claim the current head of length ``limit`` and sign it at once."""
        batch = self.claim(limit)
        return self.ack(batch)

    def pending_count(self) -> int:
        with self.begin_read_transaction() as tx:
            return tx.pending_count()

    def baseline(self) -> Dict[str, str]:
        with self.begin_read_transaction() as tx:
            return tx.baseline()

    def __repr__(self) -> str:
        return f"ProofGroup(name={self.name!r})"


class TapeScheduler:
    """Transactional tape scheduling service over one local LSM directory."""

    def __init__(
        self,
        directory: Union[str, Path],
        controllers: Optional[Sequence[Mapping[str, Any]]] = None,
        controller_configs: Optional[Union[Mapping[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]]] = None,
        controller_config: Optional[Union[Mapping[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]]] = None,
        *,
        controller_id: Optional[Union[str, int]] = None,
        capacity_mbps: Optional[Union[int, str]] = None,
        drive_ids: Optional[Union[Sequence[Union[str, int]], str, int]] = None,
        lsm_threshold: int = 256 * 1024,
        branch_threshold: Optional[int] = None,
        fault_point: Optional[str] = None,
        store: Optional[LSMStore] = None,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.store = store or LSMStore(
            self.directory,
            threshold=lsm_threshold,
            fault_point=fault_point,
        )

        self._lock = threading.RLock()
        self._closed = False
        self._version = 0
        self.config: Dict[str, Any] = {
            "version": 1,
            "controllers": {},
            "drives": {},
        }
        self.reservations: Dict[str, Reservation] = {}
        self.drive_slots: Dict[Tuple[str, int], str] = {}
        self.controller_usage: Dict[Tuple[str, int], int] = {}

        # Device-state rehearsal branches live beside the main store inside the
        # same library directory.  A dedicated lock serializes branch
        # creation, reads, and parent-write baseline freezing.
        self._device_lock = threading.RLock()
        self._branches_dir = self.directory / BRANCHES_DIRECTORY
        self._branches: Dict[str, DeviceBranch] = {}
        self._baseline_refs: Dict[str, set[str]] = {}
        self._branch_threshold = (
            int(branch_threshold) if branch_threshold is not None else 64 * 1024
        )
        self._fault_point = fault_point
        self._load_branches_locked()

        # Online backups started from this process.  Registration only holds
        # library locks long enough to flush and capture immutable segments;
        # the actual copy runs on the job's background thread.
        self._backup_jobs: Dict[Tuple[str, str], BackupJob] = {}
        self._backup_lock = threading.RLock()

        self._load_committed_state()

        controller_specs: List[Mapping[str, Any]] = list(controllers or [])
        for extra in (controller_configs, controller_config):
            if extra is None:
                continue
            if isinstance(extra, Mapping):
                for controller_id, spec in extra.items():
                    if isinstance(spec, Mapping) and (
                        "controller_id" in spec or "id" in spec
                    ):
                        controller_specs.append(spec)
                    elif isinstance(spec, Mapping):
                        normalized = dict(spec)
                        normalized.setdefault("controller_id", controller_id)
                        controller_specs.append(normalized)
                    else:
                        controller_specs.append(
                            {"controller_id": controller_id, "capacity_mbps": spec}
                        )
            else:
                controller_specs.extend(extra)

        for controller_spec in controller_specs:
            self._configure_controller_spec(controller_spec)

        if controller_id is not None:
            self.configure_controller(
                controller_id,
                capacity_mbps,
                drive_ids,
            )

    # ------------------------------------------------------------------
    # Recovery / state loading
    # ------------------------------------------------------------------
    def _load_committed_state(self) -> None:
        config_raw = self.store.get(CONFIG_KEY)
        if config_raw:
            try:
                loaded = json.loads(config_raw)
                if isinstance(loaded, Mapping):
                    self.config["controllers"] = dict(loaded.get("controllers", {}))
                    self.config["drives"] = dict(loaded.get("drives", {}))
            except (ValueError, TypeError):
                # A corrupt config must not prevent opening; an absent config
                # is the safe empty state.  Valid frames/checksums already make
                # corruption unlikely.
                pass

        records = self.store.scan_prefix(RESERVATION_PREFIX)
        for key, raw in records.items():
            try:
                data = json.loads(raw)
                reservation = Reservation.from_dict(data)
            except (ValueError, TypeError, KeyError):
                continue
            # Prefix scan already returns the newest LSM/WAL value for each ID.
            self.reservations[reservation.id] = reservation
            if reservation.status == STATUS_ACTIVE:
                for slot in reservation.slots:
                    self.drive_slots[(reservation.drive_id, slot)] = reservation.id
                    usage_key = (reservation.controller_id, slot)
                    self.controller_usage[usage_key] = (
                        self.controller_usage.get(usage_key, 0)
                        + reservation.bandwidth
                    )
            self._version = max(
                self._version,
                reservation.updated_seq,
                reservation.created_seq,
            )

    # ------------------------------------------------------------------
    # Controller configuration
    # ------------------------------------------------------------------
    def _configure_controller_spec(self, spec: Mapping[str, Any]) -> ReservationResult:
        cid = spec.get("controller_id", spec.get("id", spec.get("controller")))
        capacity = spec.get("capacity_mbps", spec.get("capacity", spec.get("bandwidth")))
        drives = spec.get("drive_ids", spec.get("drives", spec.get("tape_drives")))
        return self.configure_controller(
            cid,
            capacity,
            drive_ids=drives,
        )

    def configure_controller(
        self,
        controller_id: Union[str, int],
        capacity_mbps: Optional[Union[int, str]] = None,
        drive_ids: Optional[Union[Sequence[Union[str, int]], str, int]] = None,
        *,
        capacity: Optional[Union[int, str]] = None,
        drives: Optional[Union[Sequence[Union[str, int]], str, int]] = None,
        drive_id: Optional[Union[str, int]] = None,
    ) -> Dict[str, Any]:
        """Install or verify a controller's fixed capacity and drive membership."""
        cid = _identifier(controller_id)
        capacity_value = capacity_mbps if capacity_mbps is not None else capacity
        if capacity_value is None:
            existing = self.config["controllers"].get(cid)
            if existing is None:
                raise ConfigurationError(
                    f"controller {cid!r} requires a fixed capacity",
                    details={"controller_id": cid},
                )
            capacity_int = int(existing["capacity_mbps"])
        else:
            capacity_int = _positive_int(capacity_value, "controller capacity")

        normalized_drives = _normalize_id_list(drive_ids)
        normalized_drives.extend(_normalize_id_list(drives))
        if drive_id is not None:
            normalized_drives.append(_identifier(drive_id))
        # Preserve order and uniqueness.
        drive_list = list(dict.fromkeys(normalized_drives))

        with self._lock:
            existing_controller = self.config["controllers"].get(cid)
            if existing_controller is not None:
                old_capacity = int(existing_controller["capacity_mbps"])
                if old_capacity != capacity_int and capacity_value is not None:
                    raise ConfigurationError(
                        f"controller {cid!r} capacity is fixed at {old_capacity} MB/s",
                        details={
                            "controller_id": cid,
                            "existing_capacity_mbps": old_capacity,
                            "requested_capacity_mbps": capacity_int,
                        },
                    )

            # Validate all membership conflicts before mutating configuration.
            for drive in drive_list:
                owner = self.config["drives"].get(drive)
                if owner is not None and owner != cid:
                    raise ConfigurationError(
                        f"drive {drive!r} already belongs to controller {owner!r}",
                        details={"drive_id": drive, "controller_id": cid, "owner": owner},
                    )

            if existing_controller is not None:
                member_set = set(existing_controller.get("drive_ids", []))
                for drive in drive_list:
                    self.config["drives"][drive] = cid
                    member_set.add(drive)
                existing_controller["drive_ids"] = sorted(member_set)
                existing_controller["capacity_mbps"] = old_capacity
            else:
                self.config["controllers"][cid] = {
                    "controller_id": cid,
                    "capacity_mbps": capacity_int,
                    "drive_ids": list(drive_list),
                }
                for drive in drive_list:
                    self.config["drives"][drive] = cid

            self._persist_config_locked()
            return copy.deepcopy(self.config["controllers"][cid])

    # Friendly aliases.
    enable_controller = configure_controller
    register_controller = configure_controller
    add_controller = configure_controller
    setup_controller = configure_controller

    def assign_drive(
        self, drive_id: Union[str, int], controller_id: Union[str, int]
    ) -> Dict[str, Any]:
        did = _identifier(drive_id)
        cid = _identifier(controller_id)
        with self._lock:
            if cid not in self.config["controllers"]:
                raise UnknownControllerError(
                    f"unknown controller {cid!r}", details={"controller_id": cid}
                )
            owner = self.config["drives"].get(did)
            if owner is not None and owner != cid:
                raise ConfigurationError(
                    f"drive {did!r} already belongs to controller {owner!r}",
                    details={"drive_id": did, "owner": owner},
                )
            self.config["drives"][did] = cid
            members = self.config["controllers"][cid].setdefault("drive_ids", [])
            if did not in members:
                members.append(did)
                members.sort()
            self._persist_config_locked()
            return copy.deepcopy(self.config["controllers"][cid])

    def _persist_config_locked(self) -> None:
        self.store.put(
            CONFIG_KEY,
            json.dumps(self.config, ensure_ascii=False, sort_keys=True),
        )

    def controller_info(self, controller_id: Union[str, int]) -> Dict[str, Any]:
        with self._lock:
            cid = _identifier(controller_id)
            info = self.config["controllers"].get(cid)
            if info is None:
                raise UnknownControllerError(
                    f"unknown controller {cid!r}", details={"controller_id": cid}
                )
            return copy.deepcopy(info)

    def list_controllers(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(item) for item in self.config["controllers"].values()]

    # ------------------------------------------------------------------
    # Reservations
    # ------------------------------------------------------------------
    def reserve(
        self,
        reservation_id: Optional[Union[str, int]] = None,
        drive_id: Optional[Union[str, int]] = None,
        *args: Any,
        bandwidth: Optional[Union[int, str]] = None,
        slots: Optional[Union[int, Sequence[int], str]] = None,
        start_slot: Optional[Union[int, str]] = None,
        end_slot: Optional[Union[int, str]] = None,
        controller_id: Optional[Union[str, int]] = None,
        strict: bool = False,
        raise_on_rejection: bool = False,
        **aliases: Any,
    ) -> Union[ReservationResult, Reservation]:
        """Create an atomic reservation.

        Supported calling styles include::

            reserve("R1", "D1", 4, 250)
            reserve("R1", "D1", [4, 5], 250)
            reserve("R1", "D1", 4, 6, 250)
            reserve("R1", drive_id="D1", slots=range(4, 7), bandwidth=250)

        By default a rejected request returns :class:`ReservationResult` with a
        distinguishable code.  Pass ``strict=True`` (or call
        :meth:`reserve_strict`) to raise the matching exception.
        """
        try:
            parsed = self._parse_reservation_arguments(
                reservation_id,
                drive_id,
                args,
                bandwidth=bandwidth,
                slots=slots,
                start_slot=start_slot,
                end_slot=end_slot,
                controller_id=controller_id,
                aliases=aliases,
            )
        except (InvalidReservationError, ValueError, TypeError) as exc:
            result = ReservationResult(
                False,
                CODE_INVALID_ARGUMENT,
                str(exc),
                details=getattr(exc, "details", {}),
            )
            if strict or raise_on_rejection:
                result.raise_if_rejected()
            return result

        rid = parsed["reservation_id"]
        did = parsed["drive_id"]
        requested_cid = parsed["controller_id"]
        slot_tuple = parsed["slots"]
        bw = parsed["bandwidth"]

        with self._lock:
            if self._closed:
                raise TapeSchedulerError("scheduler is closed")

            owner_cid = self.config["drives"].get(did)
            cid = requested_cid or owner_cid
            if cid is None:
                result = self._rejection(
                    CODE_UNKNOWN_DRIVE,
                    f"drive {did!r} has no configured controller",
                    details={"drive_id": did},
                )
                return self._finish_reserve(result, strict or raise_on_rejection)
            cid = _identifier(cid)
            if cid not in self.config["controllers"]:
                result = self._rejection(
                    CODE_UNKNOWN_CONTROLLER,
                    f"unknown controller {cid!r}",
                    details={"controller_id": cid},
                )
                return self._finish_reserve(result, strict or raise_on_rejection)

            controller = self.config["controllers"][cid]
            if did not in controller.get("drive_ids", []):
                # The drive map and controller membership are maintained together,
                # but check both for defensive consistency.
                result = self._rejection(
                    CODE_UNKNOWN_DRIVE,
                    f"drive {did!r} is not attached to controller {cid!r}",
                    details={"drive_id": did, "controller_id": cid},
                )
                return self._finish_reserve(result, strict or raise_on_rejection)

            capacity = _positive_int(controller["capacity_mbps"], "controller capacity")

            if rid in self.reservations:
                existing = self.reservations[rid]
                result = self._rejection(
                    CODE_DUPLICATE_ID,
                    f"reservation ID {rid!r} has already been used",
                    reservation=existing,
                    conflicting_reservation_id=rid,
                    details={
                        "reservation_id": rid,
                        "existing_status": existing.status,
                    },
                )
                return self._finish_reserve(result, strict or raise_on_rejection)

            # Drive exclusivity is checked for every slot before any mutation.
            for slot in slot_tuple:
                occupant_id = self.drive_slots.get((did, slot))
                if occupant_id is not None:
                    occupant = self.reservations.get(occupant_id)
                    result = self._rejection(
                        CODE_DRIVE_BUSY,
                        f"drive {did!r} is occupied at slot {slot} by {occupant_id!r}",
                        reservation=occupant,
                        conflicting_reservation_id=occupant_id,
                        details={
                            "drive_id": did,
                            "slot": slot,
                            "conflicting_reservation_id": occupant_id,
                        },
                    )
                    return self._finish_reserve(result, strict or raise_on_rejection)

            # Controller aggregate bandwidth is checked for every slot.
            for slot in slot_tuple:
                used = self.controller_usage.get((cid, slot), 0)
                if used + bw > capacity:
                    result = self._rejection(
                        CODE_BANDWIDTH_EXCEEDED,
                        (
                            f"controller {cid!r} at slot {slot}: requested {bw} MB/s, "
                            f"already reserved {used} MB/s, capacity {capacity} MB/s"
                        ),
                        details={
                            "controller_id": cid,
                            "slot": slot,
                            "requested_bandwidth_mbps": bw,
                            "reserved_bandwidth_mbps": used,
                            "capacity_mbps": capacity,
                            "available_bandwidth_mbps": max(0, capacity - used),
                        },
                    )
                    return self._finish_reserve(result, strict or raise_on_rejection)

            sequence = self._version + 1
            reservation = Reservation(
                id=rid,
                controller_id=cid,
                drive_id=did,
                slots=slot_tuple,
                bandwidth=bw,
                status=STATUS_ACTIVE,
                revision=1,
                created_seq=sequence,
                updated_seq=sequence,
            )

            # One key carries the whole multi-slot booking.  One WAL frame makes
            # the entire segment-range commit atomic from recovery's perspective.
            self.store.put(
                RESERVATION_PREFIX + rid,
                json.dumps(reservation.to_dict(), ensure_ascii=False, sort_keys=True),
            )

            self.reservations[rid] = reservation
            for slot in slot_tuple:
                self.drive_slots[(did, slot)] = rid
                usage_key = (cid, slot)
                self.controller_usage[usage_key] = (
                    self.controller_usage.get(usage_key, 0) + bw
                )
            self._version = sequence

            return ReservationResult(
                True,
                CODE_ACCEPTED,
                f"reservation {rid!r} accepted for {did!r}, slots {list(slot_tuple)}",
                reservation=reservation,
                details={
                    "controller_id": cid,
                    "drive_id": did,
                    "slots": list(slot_tuple),
                    "bandwidth_mbps": bw,
                },
            )

    def reserve_strict(self, *args: Any, **kwargs: Any) -> Reservation:
        kwargs["strict"] = True
        result = self.reserve(*args, **kwargs)
        assert isinstance(result, ReservationResult)
        return result.raise_if_rejected()  # type: ignore[return-value]

    # Common semantic aliases.
    create_reservation = reserve
    book_reservation = reserve
    add_reservation = reserve
    schedule_reservation = reserve
    reserve_booking = reserve
    create_booking = reserve
    book_booking = reserve
    book = reserve_strict

    @staticmethod
    def _rejection(
        code: str,
        message: str,
        *,
        reservation: Optional[Reservation] = None,
        conflicting_reservation_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> ReservationResult:
        return ReservationResult(
            False,
            code,
            message,
            reservation=reservation,
            conflicting_reservation_id=conflicting_reservation_id,
            details=details or {},
        )

    @staticmethod
    def _finish_reserve(
        result: ReservationResult, strict: bool
    ) -> Union[ReservationResult, Reservation]:
        if strict:
            return result.raise_if_rejected()
        return result

    def _parse_reservation_arguments(
        self,
        reservation_id: Optional[Union[str, int]],
        drive_id: Optional[Union[str, int]],
        args: Tuple[Any, ...],
        *,
        bandwidth: Optional[Union[int, str]],
        slots: Optional[Union[int, Sequence[int], str]],
        start_slot: Optional[Union[int, str]],
        end_slot: Optional[Union[int, str]],
        controller_id: Optional[Union[str, int]],
        aliases: Mapping[str, Any],
    ) -> Dict[str, Any]:
        rid_value = reservation_id if reservation_id is not None else aliases.get("id")
        if rid_value is None:
            rid_value = aliases.get("reservation_id", aliases.get("booking_id"))
        did_value = drive_id if drive_id is not None else aliases.get("drive")
        if did_value is None:
            did_value = aliases.get("tape_drive", aliases.get("drive_id"))

        bw_value = bandwidth
        if bw_value is None:
            bw_value = aliases.get(
                "bandwidth_mbps",
                aliases.get("bw", aliases.get("rate_mbps")),
            )

        slot_value = slots
        if slot_value is None:
            slot_value = aliases.get(
                "time_slots",
                aliases.get("slot_list", aliases.get("slots_list")),
            )

        start_value = start_slot
        if start_value is None:
            start_value = aliases.get("start", aliases.get("start_slot"))
        end_value = end_slot
        if end_value is None:
            end_value = aliases.get("end", aliases.get("end_slot"))

        if len(args) == 1:
            if slot_value is None:
                slot_value = args[0]
        elif len(args) == 2:
            if slot_value is None:
                slot_value = args[0]
            if bw_value is None:
                bw_value = args[1]
        elif len(args) == 3:
            if start_value is None:
                start_value = args[0]
            if end_value is None:
                end_value = args[1]
            if bw_value is None:
                bw_value = args[2]
        elif args:
            raise InvalidReservationError("too many positional reservation arguments")

        if rid_value is None or str(rid_value).strip() == "":
            raise InvalidReservationError("reservation_id is required")
        if did_value is None or str(did_value).strip() == "":
            raise InvalidReservationError("drive_id is required")
        if bw_value is None:
            raise InvalidReservationError("bandwidth is required and must be a positive integer")
        bw = _positive_int(bw_value, "bandwidth")

        if start_value is not None or end_value is not None:
            if start_value is None or end_value is None:
                raise InvalidReservationError("both start_slot and end_slot are required")
            start = _integer_slot(start_value)
            end = _integer_slot(end_value)
            if start > end:
                raise InvalidReservationError(
                    f"start_slot {start} cannot be after end_slot {end}"
                )
            slot_tuple = tuple(range(start, end + 1))
        elif slot_value is not None:
            slot_tuple = _normalize_slots(slot_value)
        else:
            raise InvalidReservationError(
                "slots or start_slot/end_slot are required for a reservation"
            )

        if not slot_tuple:
            raise InvalidReservationError("a reservation must include at least one slot")
        if len(slot_tuple) > 100_000:
            raise InvalidReservationError("reservation slot range is too large")

        return {
            "reservation_id": _identifier(rid_value),
            "drive_id": _identifier(did_value),
            "controller_id": _identifier(controller_id) if controller_id is not None else None,
            "slots": slot_tuple,
            "bandwidth": bw,
        }

    # ------------------------------------------------------------------
    # Cancellation and current queries
    # ------------------------------------------------------------------
    def cancel(
        self,
        reservation_id: Union[str, int],
        *,
        strict: bool = False,
        raise_on_rejection: bool = False,
    ) -> ReservationResult:
        rid = _identifier(reservation_id)
        with self._lock:
            if self._closed:
                raise TapeSchedulerError("scheduler is closed")
            reservation = self.reservations.get(rid)
            if reservation is None:
                result = self._rejection(
                    CODE_RESERVATION_NOT_FOUND,
                    f"reservation {rid!r} does not exist",
                    details={"reservation_id": rid},
                )
                if strict or raise_on_rejection:
                    result.raise_if_rejected()
                return result

            if reservation.status == STATUS_CANCELLED:
                return ReservationResult(
                    True,
                    CODE_ALREADY_CANCELLED,
                    f"reservation {rid!r} was already cancelled",
                    reservation=reservation,
                    details={"reservation_id": rid},
                )

            sequence = self._version + 1
            cancelled = replace(
                reservation,
                status=STATUS_CANCELLED,
                revision=reservation.revision + 1,
                updated_seq=sequence,
                cancelled_seq=sequence,
            )
            self.store.put(
                RESERVATION_PREFIX + rid,
                json.dumps(cancelled.to_dict(), ensure_ascii=False, sort_keys=True),
            )

            for slot in cancelled.slots:
                occupancy_key = (cancelled.drive_id, slot)
                if self.drive_slots.get(occupancy_key) == rid:
                    del self.drive_slots[occupancy_key]
                usage_key = (cancelled.controller_id, slot)
                remaining = self.controller_usage.get(usage_key, 0) - cancelled.bandwidth
                if remaining <= 0:
                    self.controller_usage.pop(usage_key, None)
                else:
                    self.controller_usage[usage_key] = remaining

            self.reservations[rid] = cancelled
            self._version = sequence
            return ReservationResult(
                True,
                CODE_CANCELLED,
                f"reservation {rid!r} cancelled and all slots released",
                reservation=cancelled,
                details={
                    "reservation_id": rid,
                    "released_slots": list(cancelled.slots),
                    "released_bandwidth_mbps": cancelled.bandwidth,
                },
            )

    cancel_reservation = cancel
    release_reservation = cancel
    cancel_booking = cancel
    cancel_booking_id = cancel

    def get_reservation(self, reservation_id: Union[str, int]) -> Optional[Reservation]:
        with self._lock:
            return self.reservations.get(_identifier(reservation_id))

    get_booking = get_reservation
    get_booking_status = lambda self, reservation_id: self.reservation_status(reservation_id)  # noqa: E731

    def reservation_status(self, reservation_id: Union[str, int]) -> Optional[str]:
        reservation = self.get_reservation(reservation_id)
        return reservation.status if reservation is not None else None

    def controller_bandwidth(
        self, controller_id: Union[str, int], slot: int
    ) -> int:
        with self._lock:
            cid = _identifier(controller_id)
            if cid not in self.config["controllers"]:
                raise UnknownControllerError(f"unknown controller {cid!r}")
            return self.controller_usage.get((cid, _integer_slot(slot)), 0)

    get_controller_bandwidth = controller_bandwidth
    bandwidth_at_slot = controller_bandwidth
    reserved_bandwidth = controller_bandwidth
    used_bandwidth = controller_bandwidth
    controller_reserved_bandwidth = controller_bandwidth
    get_controller_reserved_bandwidth = controller_bandwidth
    get_controller_slot_bandwidth = controller_bandwidth

    def drive_reservation_at_slot(
        self, drive_id: Union[str, int], slot: int
    ) -> Optional[str]:
        with self._lock:
            return self.drive_slots.get((_identifier(drive_id), _integer_slot(slot)))

    def list_reservations(self, status: Optional[str] = None) -> List[Reservation]:
        with self._lock:
            result = list(self.reservations.values())
            if status is not None:
                result = [item for item in result if item.status == status]
            return sorted(result, key=lambda item: (item.created_seq, item.id))

    def usage_snapshot(self) -> Dict[str, Dict[int, int]]:
        """Return current controller/slot bandwidth map."""
        with self._lock:
            result: Dict[str, Dict[int, int]] = {}
            for (cid, slot), usage in self.controller_usage.items():
                result.setdefault(cid, {})[slot] = usage
            return result

    # ------------------------------------------------------------------
    # Read-only snapshots / transactions
    # ------------------------------------------------------------------
    def begin_read_transaction(self) -> ReadTransaction:
        # Capture both scheduling state and the device memtable/segments under
        # the device lock.  No flush is needed: the device snapshot is the
        # committed memtable overlay on the immutable segments.
        with self._device_lock:
            device_values = self.store.scan_prefix(DEVICE_PREFIX)
            with self._lock:
                snapshot = ScheduleSnapshot(
                    version=self._version,
                    config=copy.deepcopy(self.config),
                    reservations=dict(self.reservations),
                    drive_slots=dict(self.drive_slots),
                    controller_usage=dict(self.controller_usage),
                    device_values=device_values,
                )
        return ReadTransaction(snapshot)

    read_transaction = begin_read_transaction
    open_read_transaction = begin_read_transaction
    begin_snapshot = begin_read_transaction
    snapshot_transaction = begin_read_transaction
    begin_read_only_transaction = begin_read_transaction
    open_read_only_transaction = begin_read_transaction
    read_only_transaction = begin_read_transaction
    readonly_transaction = begin_read_transaction
    transaction = begin_read_transaction
    read_only = begin_read_transaction
    open_snapshot = begin_read_transaction

    # ------------------------------------------------------------------
    # Device-state rehearsal branches
    # ------------------------------------------------------------------
    def _branch_directory(self, name: str) -> Path:
        return self._branches_dir / _url_quote(name, safe="")

    def _load_branches_locked(self) -> None:
        self._branches_dir.mkdir(parents=True, exist_ok=True)
        # A previous interrupted branch creation may have left a staging dir.
        for leftover in self._branches_dir.glob(".*.tmp"):
            shutil.rmtree(leftover, ignore_errors=True)
        self._branches = {}
        self._baseline_refs = {}
        for entry in sorted(self._branches_dir.iterdir()):
            if not entry.is_dir():
                continue
            state_path = entry / "branch.json"
            try:
                with open(state_path, "r", encoding="utf-8") as handle:
                    state = json.load(handle)
                name = str(state["name"])
                baseline = [str(item) for item in state.get("baseline_segments", [])]
            except (OSError, ValueError, TypeError, KeyError):
                # An incomplete creation (no committed branch.json) does not
                # produce a visible branch; leave it untouched for inspection.
                continue
            branch = DeviceBranch(
                self,
                name,
                entry,
                baseline_segments=baseline,
                threshold=self._branch_threshold,
                fault_point=self._fault_point,
            )
            self._branches[name] = branch
            self._baseline_refs[name] = set(baseline)
        for name, segments in self._baseline_refs.items():
            self.store.protect_segments(segments)

    def create_device_branch(self, name: Union[str, int]) -> DeviceBranch:
        """Create a named branch of committed ``device/`` state.

        The branch sees every ``device/`` value committed in the main library
        at this point, including values written before branch support was
        enabled.  Creating a name that already exists fails and leaves the
        existing branch unchanged.  Branches are only created from the main
        library, never from another branch.
        """
        branch_name = _branch_name(name)
        with self._device_lock:
            self._ensure_open()
            if branch_name in self._branches:
                existing = self._branches[branch_name]
                if existing.closed:
                    self._reopen_branch(branch_name)
                raise DuplicateBranchError(
                    f"device branch {branch_name!r} already exists",
                    details={"branch": branch_name},
                )
            directory = self._branch_directory(branch_name)
            state_path = directory / "branch.json"
            if state_path.exists():
                # A committed branch directory always wins over a stale handle.
                raise DuplicateBranchError(
                    f"device branch {branch_name!r} already exists",
                    details={"branch": branch_name},
                )
            if directory.exists():
                # An interrupted creation without branch.json never produced a
                # visible branch.  Clear it so this attempt starts cleanly.
                shutil.rmtree(directory, ignore_errors=True)

            with self.store._lock:
                # Flush first so the baseline covers every committed value,
                # including device values written before branch support was
                # enabled and still resident in the WAL-backed memtable.
                self.store.flush(force=True)
                # Snapshot live segments and protect them in the same critical
                # section a merge uses to commit, so no file can disappear
                # between being listed and being protected.
                baseline_segments = self.store.capture_protected_segments()

            staging = directory.with_name(f".{directory.name}.tmp")
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            branch = DeviceBranch(
                self,
                branch_name,
                staging,
                baseline_segments=baseline_segments,
                threshold=self._branch_threshold,
                fault_point=self._fault_point,
            )
            # Fsync the branch's WAL files before the rename makes the branch
            # visible; branch.json is written last in its own directory.
            branch.store.close()
            branch._write_state_locked()
            _fsync_directory(staging)
            os.replace(staging, directory)
            _fsync_directory(self._branches_dir)

            branch = DeviceBranch(
                self,
                branch_name,
                directory,
                baseline_segments=baseline_segments,
                threshold=self._branch_threshold,
                fault_point=self._fault_point,
            )
            self._branches[branch_name] = branch
            self._baseline_refs[branch_name] = set(baseline_segments)
            return branch

    create_branch = create_device_branch
    create_rehearsal_branch = create_device_branch
    branch = create_device_branch
    open_branch = create_device_branch
    fork_device_branch = create_device_branch

    def _reopen_branch(self, name: str) -> DeviceBranch:
        """Replace a closed handle with one bound to the same directory."""
        existing = self._branches[name]
        branch = DeviceBranch(
            self,
            name,
            existing.directory,
            baseline_segments=existing.baseline_segments,
            threshold=self._branch_threshold,
            fault_point=self._fault_point,
        )
        self._branches[name] = branch
        return branch

    def get_device_branch(self, name: Union[str, int]) -> DeviceBranch:
        """Return a branch by name, failing if it was never created."""
        branch_name = _branch_name(name)
        with self._device_lock:
            self._ensure_open()
            branch = self._branches.get(branch_name)
            if branch is None:
                raise BranchNotFoundError(
                    f"device branch {branch_name!r} does not exist",
                    details={"branch": branch_name},
                )
            if branch.closed:
                for segments in self._baseline_refs.get(branch_name, set()):
                    self.store.protect_segments([segments])
                branch = self._reopen_branch(branch_name)
            return branch

    get_branch = get_device_branch
    open_device_branch = get_device_branch
    use_branch = get_device_branch
    device_branch = get_device_branch

    def list_device_branches(self) -> List[str]:
        with self._device_lock:
            return sorted(self._branches)

    list_branches = list_device_branches
    branch_names = list_device_branches

    def has_device_branch(self, name: Union[str, int]) -> bool:
        with self._device_lock:
            return _branch_name(name) in self._branches

    branch_exists = has_device_branch

    def delete_device_branch(self, name: Union[str, int]) -> bool:
        """Remove a branch and release baseline files no other branch needs."""
        branch_name = _branch_name(name)
        with self._device_lock:
            self._ensure_open()
            branch = self._branches.pop(branch_name, None)
            if branch is None:
                raise BranchNotFoundError(
                    f"device branch {branch_name!r} does not exist",
                    details={"branch": branch_name},
                )
            segment_refs = self._baseline_refs.pop(branch_name, set())
            branch.close()
            shutil.rmtree(branch.directory, ignore_errors=True)
            still_referenced: set[str] = set()
            for segments in self._baseline_refs.values():
                still_referenced.update(segments)
            released = segment_refs - still_referenced
            self.store.release_segments(released)
            self.store.release_unprotected_segments()
            return True

    drop_device_branch = delete_device_branch
    remove_device_branch = delete_device_branch
    delete_branch = delete_device_branch

    def begin_device_read_transaction(self) -> DeviceReadTransaction:
        """Open a read-only transaction over the main library's device state.

        The snapshot is fixed at open time.  Values are served from the
        committed memtable and immutable segments, so a later parent overwrite
        cannot change it.  The main store is flushed first so branch-visible
        baseline files stay complete; the flush is a normal committed point.
        """
        with self._device_lock:
            self._ensure_open()
            self.store.flush(force=True)
            values = self.store.scan_prefix(DEVICE_PREFIX)
        return DeviceReadTransaction(DeviceSnapshot("", values))

    begin_main_read_transaction = begin_device_read_transaction
    begin_device_snapshot = begin_device_read_transaction
    open_device_read_transaction = begin_device_read_transaction
    device_read_transaction = begin_device_read_transaction

    # ------------------------------------------------------------------
    # Same LSM library also exposes ordinary single-key operations.
    # ------------------------------------------------------------------
    def db_set(self, key: str, value: str) -> int:
        """Commit one ordinary key/value write and return its commit id.

        The returned integer is the write's unique, stable submission
        identifier: it is identical for every matching proof group and never
        changes across merges or reopenings.
        """
        if isinstance(key, str) and key.startswith(DEVICE_PREFIX):
            with self._device_lock:
                self._freeze_device_baselines(key)
                return self.store.put(key, value)
        return self.store.put(key, value)

    def db_get(self, key: str) -> Optional[str]:
        return self.store.get(key)

    def put_kv(self, key: str, value: str) -> None:
        self.db_set(key, value)

    def get_kv(self, key: str) -> Optional[str]:
        return self.store.get(key)

    def _freeze_device_baselines(self, key: str) -> None:
        """Freeze ``key``'s current committed value into every live branch.

        Called under ``_device_lock`` immediately before the main library
        overwrites a device key.  The first freeze per key records exactly the
        value visible when the branch was created; later parent writes cannot
        disturb it again.  Closed branch handles are reopened so a parent
        overwrite never bypasses a branch's baseline, even if the caller held
        no branch handle at that moment.
        """
        value = self.store.get(key)
        for branch_name in list(self._branches):
            with self._device_lock:
                branch = self._branches.get(branch_name)
                if branch is None:
                    continue
                if branch.closed:
                    branch = self._reopen_branch(branch_name)
            branch._freeze(key, value)

    def flush(self) -> Optional[str]:
        return self.store.flush(force=True)

    def compact(
        self,
        segment_names: Optional[Sequence[str]] = None,
        *,
        gate: Optional[MergeGate] = None,
        io_hook: Optional[Any] = None,
        crash_point: Optional[str] = None,
    ) -> Optional[str]:
        with self._device_lock:
            # Flush so the merge sees one stable, complete set of segments.
            self.store.flush(force=True)
            merged = self.store.merge_segments(
                segment_names,
                gate=gate,
                io_hook=io_hook,
                crash_point=crash_point,
            )
            if merged is not None:
                self._remap_branch_baselines_locked(merged)
            return merged

    merge = compact

    def _remap_branch_baselines(self) -> None:
        with self._device_lock:
            self._remap_branch_baselines_locked(None)

    def _remap_branch_baselines_locked(self, merged_name: Optional[str]) -> None:
        """Point branch baselines at merged segments instead of removed ones.

        The main store keeps every baseline file alive until this remap, so
        the new segment (containing the same committed values) is already
        complete.  Unreferenced old files are removed only afterwards.
        """
        live = self.store.segment_names()
        if not live:
            return
        live_set = set(live)
        if merged_name is None:
            # Recovery after an interrupted merge: any referenced segment
            # that is no longer live was incorporated into the newest one.
            merged_name = live[-1]
        changed: set[str] = set()
        for branch_name, segments in list(self._baseline_refs.items()):
            branch = self._branches.get(branch_name)
            if branch is None:
                continue
            if branch.closed:
                branch = self._reopen_branch(branch_name)
            mapping: Dict[str, str] = {}
            for segment in segments:
                if segment not in live_set:
                    mapping[segment] = merged_name
            if not mapping:
                continue
            if branch._replace_baseline_segments(mapping):
                changed.update(mapping)
                # A partial merge may leave both the merged file and some
                # untouched baseline files.  Only release references that are
                # no longer needed by any branch's new baseline.
                self._baseline_refs[branch_name] = set(
                    branch.baseline_segments
                )
        for segments in self._baseline_refs.values():
            changed -= segments
        if changed:
            self.store.release_segments(changed)
        self.store.release_unprotected_segments()

    def start_compaction(
        self,
        segment_names: Optional[Sequence[str]] = None,
        *,
        gate: Optional[MergeGate] = None,
        io_hook: Optional[Any] = None,
        crash_point: Optional[str] = None,
    ) -> Tuple[threading.Thread, MergeGate]:
        """Start a background merge and retarget branch baselines afterwards.

        The merge itself runs without the device lock, so branch reads and
        writes continue while its disk I/O is paused.  The remap at the end
        briefly takes the lock, exactly as a foreground merge does.  A
        branch's own ``compact`` merges only its private store and never
        touches main-library baseline files, so it needs no remap.
        """
        gate = gate or MergeGate()
        worker = threading.Thread(
            target=self._background_merge,
            args=(segment_names,),
            kwargs={
                "gate": gate,
                "io_hook": io_hook,
                "crash_point": crash_point,
            },
            name="tape-lsm-merge",
            daemon=True,
        )
        worker.start()
        return worker, gate

    def _background_merge(
        self,
        segment_names: Optional[Sequence[str]],
        *,
        gate: MergeGate,
        io_hook: Optional[Any],
        crash_point: Optional[str],
    ) -> Optional[str]:
        merged = self.store.merge_segments(
            segment_names,
            gate=gate,
            io_hook=io_hook,
            crash_point=crash_point,
        )
        if merged is not None:
            with self._device_lock:
                self._remap_branch_baselines_locked(merged)
        return merged

    def exclusive_device_transaction(self) -> threading.RLock:
        """Return the lock that makes a multi-write device update atomic.

        ``with db.exclusive_device_transaction(): db.db_set(...); db.db_set(...)``
        prevents branch creation, branch reads, and other exclusive writers
        from observing the middle of the update.
        """
        return self._device_lock

    # ------------------------------------------------------------------
    # Proof groups: prefix-scoped transcript acknowledgement
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_proof_prefix(prefix: Any) -> str:
        if not isinstance(prefix, str) or not prefix.startswith(PROOF_PREFIX):
            raise InvalidProofGroupError(
                f"proof group prefixes must start with {PROOF_PREFIX!r}",
                details={"prefix": prefix},
            )
        return prefix

    @staticmethod
    def _validate_proof_name(name: Any) -> str:
        if name is None or isinstance(name, bool):
            raise InvalidProofGroupError("proof group name is required")
        text = name if isinstance(name, str) else str(name)
        if not text:
            raise InvalidProofGroupError("proof group name must be non-empty")
        return text

    def register_proof_group(
        self, name: Union[str, int], prefix: str
    ) -> ProofGroup:
        """Register one uniquely named group over a ``proof/`` key prefix.

        Prefixes may overlap.  At the registration commit every currently
        committed matching key/value becomes the group's initial signed
        baseline; matching ordinary writes committed afterwards enter the
        group's pending queue in one process-wide commit order.  Writes from
        before registration are never delivered.
        """
        group_name = self._validate_proof_name(name)
        prefix = self._validate_proof_prefix(prefix)
        with self._lock:
            self._ensure_open()
            if self.store.has_group(group_name):
                raise DuplicateProofGroupError(
                    f"proof group {group_name!r} already exists",
                    details={"group": group_name},
                )
            self.store.register_group(group_name, prefix)
        return ProofGroup(self, group_name)

    # Aliases matching the domain language ("sign-up"/"subscription").
    create_proof_group = register_proof_group
    register_group = register_proof_group
    create_group = register_proof_group
    subscribe_proof_group = register_proof_group
    proof_group = register_proof_group

    def get_proof_group(self, name: Union[str, int]) -> ProofGroup:
        group_name = self._validate_proof_name(name)
        with self._lock:
            self._ensure_open()
            if not self.store.has_group(group_name):
                raise ProofGroupNotFoundError(
                    f"proof group {group_name!r} does not exist",
                    details={"group": group_name},
                )
        return ProofGroup(self, group_name)

    def list_proof_groups(self) -> List[str]:
        with self._lock:
            self._ensure_open()
            return self.store.list_groups()

    list_groups = list_proof_groups

    def proof_group_prefix(self, name: Union[str, int]) -> str:
        group_name = self._validate_proof_name(name)
        with self._lock:
            self._ensure_open()
            snapshot = self.store.group_snapshot(group_name)
        return snapshot["prefix"]

    def begin_proof_read_transaction(
        self, name: Union[str, int]
    ) -> ProofReadTransaction:
        """Open an immutable read transaction for one proof group.

        The transaction captures the group baseline and the pending queue at
        one committed point, so later submissions and acknowledgements cannot
        change its answers.  Read transactions are in-process only and need no
        recovery after a restart.
        """
        group_name = self._validate_proof_name(name)
        with self._lock:
            self._ensure_open()
            snapshot = self.store.group_snapshot(group_name)
        pending = tuple(
            ProofSubmission(
                key=entry["key"],
                value=entry["value"],
                commit_id=entry["seq"],
            )
            for entry in snapshot["pending"]
        )
        return ProofReadTransaction(
            ProofSnapshot(
                name=snapshot["name"],
                prefix=snapshot["prefix"],
                registered_commit_id=snapshot["registered_seq"],
                baseline=dict(snapshot["baseline"]),
                pending=pending,
                commit_seq=snapshot["commit_seq"],
            )
        )

    def claim_proof_submissions(
        self, name: Union[str, int], limit: int
    ) -> List[ProofSubmission]:
        """Return the earliest ``limit`` pending submissions without progress."""
        number = _positive_int(limit, "claim limit")
        with self.begin_proof_read_transaction(name) as tx:
            return tx.claim(number)

    @staticmethod
    def _normalize_proof_entries(
        entries: Sequence[Any],
    ) -> List[Tuple[str, int, str]]:
        if entries is None:
            raise InvalidProofGroupError("an acknowledgement batch is required")
        normalized: List[Tuple[str, int, str]] = []
        for item in entries:
            if isinstance(item, ProofSubmission):
                normalized.append((item.key, item.commit_id, item.value))
            elif isinstance(item, Mapping):
                try:
                    key = str(item["key"])
                    value = str(item["value"])
                    commit_id = item.get("commit_id", item.get("seq"))
                except (KeyError, TypeError) as exc:
                    raise InvalidProofGroupError(
                        "batch mapping needs key, value and commit_id"
                    ) from exc
                normalized.append((key, _integer_slot(commit_id), value))
            elif isinstance(item, (list, tuple)) and len(item) == 3:
                key, commit_id, value = item
                normalized.append(
                    (str(key), _integer_slot(commit_id), str(value))
                )
            else:
                raise InvalidProofGroupError(
                    "each batch entry must be a ProofSubmission, a mapping, or "
                    "a (key, commit_id, value) triple"
                )
        if not normalized:
            raise InvalidProofGroupError("an acknowledgement batch cannot be empty")
        return normalized

    def acknowledge_proof_batch(
        self,
        name: Union[str, int],
        entries: Sequence[Any],
    ) -> ProofAckResult:
        """Sign one claimed batch if it is still the group's queue head.

        A batch from the wrong group, a duplicate or reordered batch, or one
        made stale by a concurrent acknowledgement never advances progress.
        Only one of two concurrently signed batches starting at the same head
        can take effect.
        """
        group_name = self._validate_proof_name(name)
        normalized = self._normalize_proof_entries(entries)
        with self._lock:
            self._ensure_open()
            if not self.store.has_group(group_name):
                raise ProofGroupNotFoundError(
                    f"proof group {group_name!r} does not exist",
                    details={"group": group_name},
                )
            try:
                outcome = self.store.ack_batch(group_name, normalized)
            except KeyError as exc:
                raise InvalidProofGroupError(
                    str(exc), details={"group": group_name}
                ) from exc
        if outcome["accepted"]:
            code = "ACCEPTED"
            message = (
                f"acknowledged {outcome['advanced']} submission(s) for group "
                f"{group_name!r}"
            )
        else:
            code = "STALE_BATCH"
            message = (
                f"batch is no longer the pending head of group {group_name!r}; "
                "no progress changed"
            )
        return ProofAckResult(
            accepted=outcome["accepted"],
            code=code,
            group=group_name,
            commit_id=outcome["seq"],
            advanced=outcome["advanced"],
            remaining_commit_ids=tuple(outcome["remaining"]),
            message=message,
        )

    acknowledge_batch = acknowledge_proof_batch
    sign_proof_batch = acknowledge_proof_batch
    ack_proof = acknowledge_proof_batch

    def acknowledge_proof_batch_strict(
        self, name: Union[str, int], entries: Sequence[Any]
    ) -> ProofAckResult:
        result = self.acknowledge_proof_batch(name, entries)
        if not result.accepted:
            raise StaleProofBatchError(
                result.message,
                details={
                    "group": result.group,
                    "remaining_commit_ids": list(result.remaining_commit_ids),
                },
            )
        return result

    # ------------------------------------------------------------------
    # Online backup / offline restore
    # ------------------------------------------------------------------
    def register_backup(
        self,
        name: Union[str, int],
        backup_directory: Union[str, Path],
        *,
        fault_point: Optional[str] = None,
        stall_hook: Optional[Any] = None,
        wait: bool = False,
        timeout: Optional[float] = None,
    ) -> BackupJob:
        """Register one whole-library backup without taking the library down.

        The call captures a single committed point (config, active and
        cancelled reservations, ordinary key/values, and every named branch's
        view) and returns as soon as that point is registered.  Copying to the
        backup disk continues on a background thread; the result is polled
        through :class:`BackupJob` or :meth:`backup_status`.  Writes committed
        after this call returns are never included.

        A completed backup name can never be overwritten.  An interrupted
        attempt leaves no completion marker, so the same name can be retried.
        """
        backup_name = validate_backup_name(name)
        target_root = Path(backup_directory)
        self._validate_backup_location(target_root)

        manager = BackupManager(target_root)
        if manager.is_complete(backup_name):
            raise DuplicateBackupError(
                f"completed backup {backup_name!r} already exists on this backup disk",
                details={"backup": backup_name, "backup_root": str(target_root)},
            )

        # Capture the consistent point using only local library I/O.  No byte
        # is written to the backup disk while these locks are held.
        snapshot = capture_library_snapshot(self)

        job = manager.start_backup(
            backup_name,
            snapshot,
            fault_point=fault_point,
            stall_hook=stall_hook,
        )
        with self._backup_lock:
            self._backup_jobs[(str(target_root), backup_name)] = job
        if wait:
            job.wait(timeout)
        return job

    create_backup = register_backup
    backup = register_backup

    def get_backup_job(
        self, name: Union[str, int], backup_directory: Union[str, Path]
    ) -> Optional[BackupJob]:
        backup_name = validate_backup_name(name)
        with self._backup_lock:
            return self._backup_jobs.get((str(Path(backup_directory)), backup_name))

    def backup_status(
        self, name: Union[str, int], backup_directory: Union[str, Path]
    ) -> Dict[str, Any]:
        """Return the registration state, including backups from prior runs."""
        backup_name = validate_backup_name(name)
        target_root = Path(backup_directory)
        with self._backup_lock:
            job = self._backup_jobs.get((str(target_root), backup_name))
        if job is not None and job.is_set():
            return job.to_dict()
        state = BackupManager(target_root).backup_state(backup_name)
        if state is not None:
            return state
        if job is not None:
            return job.to_dict()
        raise BackupNotFoundError(
            f"backup {backup_name!r} is not registered on this backup disk",
            details={"backup": backup_name, "backup_root": str(target_root)},
        )

    def list_backups(self, backup_directory: Union[str, Path]) -> List[Dict[str, Any]]:
        """Enumerate completed recovery points on one backup disk."""
        return BackupManager(Path(backup_directory)).list_backups()

    def wait_for_backup(
        self,
        name: Union[str, int],
        backup_directory: Union[str, Path],
        timeout: Optional[float] = None,
    ) -> BackupJob:
        job = self.get_backup_job(name, backup_directory)
        if job is None:
            # The registration may belong to a previous process; verify the
            # committed recovery point instead of waiting on a live thread.
            manager = BackupManager(Path(backup_directory))
            state = manager.backup_state(validate_backup_name(name))
            if state is not None and state.get("status") == "complete":
                raise BackupError(f"backup {name!r} is already complete on disk")
            raise BackupNotFoundError(
                f"no in-process registration for backup {name!r}",
            )
        return job.wait(timeout)

    def _validate_backup_location(self, target_root: Path) -> None:
        library = self.directory.resolve()
        try:
            root = target_root.resolve()
        except OSError:
            root = target_root
        if root == library or library in root.parents or root in library.parents:
            raise BackupError(
                "the backup directory must be outside the live library directory",
                details={"library": str(library), "backup_root": str(target_root)},
            )

    @classmethod
    def restore_backup(
        cls,
        name: Union[str, int],
        backup_directory: Union[str, Path],
        target_directory: Union[str, Path],
    ) -> "TapeScheduler":
        """Restore one completed backup into an empty directory and open it.

        The handover machine needs no access to the original library: the
        backup directory alone is enough to reconstruct a fully usable
        scheduler, including its named rehearsal branches.
        """
        manager = BackupManager(Path(backup_directory))
        target = manager.restore(validate_backup_name(name), target_directory)
        return cls(target)

    @classmethod
    def restore(
        cls,
        name: Union[str, int],
        backup_directory: Union[str, Path],
        target_directory: Union[str, Path],
    ) -> "TapeScheduler":
        return cls.restore_backup(name, backup_directory, target_directory)

    def _ensure_open(self) -> None:
        if self._closed:
            raise TapeSchedulerError("scheduler is closed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            with self._device_lock:
                for branch in self._branches.values():
                    branch.close()
            # Give in-flight copies a bounded chance to finish using the
            # already-captured, protected segment files.  A backup thread is
            # daemonized, so a genuinely stalled backup disk cannot block
            # shutdown; the pending backup stays restorable neither way and
            # its name can be retried after reopening.
            with self._backup_lock:
                jobs = list(self._backup_jobs.values())
            for job in jobs:
                job._event.wait(30)
            self.store.close()
            self._closed = True

    def __enter__(self) -> "TapeScheduler":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


# Convenience aliases for callers that prefer a domain-specific class name.
ReservationScheduler = TapeScheduler
TapeReservationDatabase = TapeScheduler
ArchiveScheduler = TapeScheduler


# ----------------------------------------------------------------------
# Argument normalization helpers
# ----------------------------------------------------------------------
def _branch_name(value: Union[str, int, None]) -> str:
    if value is None:
        raise InvalidBranchError("branch name is required")
    if isinstance(value, bool):
        raise InvalidBranchError("branch name must be a string or integer")
    if isinstance(value, int):
        text = str(value)
    else:
        text = str(value)
    if not text:
        raise InvalidBranchError("branch name must be non-empty")
    if text in {".", ".."} or "/" in text or "\\" in text or "\x00" in text:
        raise InvalidBranchError(
            "branch name may not contain path separators", details={"branch": text}
        )
    return text


def _identifier(value: Union[str, int, None], name: str = "identifier") -> str:
    if value is None:
        raise InvalidReservationError(f"{name} is required")
    if isinstance(value, bool):
        raise InvalidReservationError(f"{name} must be a string or integer")
    if isinstance(value, int):
        return str(value)
    text = str(value).strip()
    if not text:
        raise InvalidReservationError(f"{name} must be non-empty")
    return text


def _positive_int(value: Union[int, str], name: str) -> int:
    if isinstance(value, bool):
        raise InvalidReservationError(f"{name} must be a positive integer")
    if isinstance(value, int):
        number = value
    else:
        try:
            # Reject "250.5" and accept numeric strings such as "250".
            text = str(value).strip()
            if not text.lstrip("+-").isdigit():
                raise ValueError
            number = int(text)
        except (ValueError, TypeError):
            raise InvalidReservationError(f"{name} must be a positive integer, got {value!r}")
    if number <= 0:
        raise InvalidReservationError(f"{name} must be positive, got {number}")
    return number


def _integer_slot(value: Union[int, str]) -> int:
    if isinstance(value, bool):
        raise InvalidReservationError("slot must be an integer")
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        raise InvalidReservationError(f"slot must be an integer, got {value!r}")


def _normalize_id_list(
    values: Optional[Union[Sequence[Union[str, int]], str, int]],
) -> List[str]:
    if values is None:
        return []
    if isinstance(values, (str, int)):
        return [_identifier(values)]
    if isinstance(values, Sequence):
        return [_identifier(value) for value in values]
    # Generators/sets are accepted as iterables.
    try:
        return [_identifier(value) for value in values]  # type: ignore[union-attr]
    except TypeError:
        raise InvalidReservationError("id list must be an iterable of identifiers")


def _normalize_slots(value: Union[int, Sequence[int], str]) -> Tuple[int, ...]:
    if isinstance(value, bool):
        raise InvalidReservationError("slots must contain integers")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, str):
        text = value.strip()
        if "-" in text and "," not in text:
            left, right = text.split("-", 1)
            start = _integer_slot(left)
            end = _integer_slot(right)
            if start > end:
                raise InvalidReservationError("slot range start is after end")
            return tuple(range(start, end + 1))
        parts = [part.strip() for part in text.split(",") if part.strip()]
        raw_values: Any = parts
    else:
        raw_values = list(value)

    slots = tuple(_integer_slot(item) for item in raw_values)
    if not slots:
        raise InvalidReservationError("slots must not be empty")
    ordered = tuple(sorted(slots))
    if ordered != tuple(range(ordered[0], ordered[-1] + 1)):
        raise InvalidReservationError(
            f"slots must be one contiguous integer range, got {list(slots)}"
        )
    return ordered
