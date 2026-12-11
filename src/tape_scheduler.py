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

Rejection outcomes are represented by :class:`ReservationResult` codes and by
matching exception types for callers that prefer exceptions.
"""

from __future__ import annotations

import copy
import json
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .lsm_store import LSMStore, MergeGate

CONFIG_KEY = "tape:config:v1"
RESERVATION_PREFIX = "tape:reservation:"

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

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "ReadTransaction":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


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
        with self._lock:
            snapshot = ScheduleSnapshot(
                version=self._version,
                config=copy.deepcopy(self.config),
                reservations=dict(self.reservations),
                drive_slots=dict(self.drive_slots),
                controller_usage=dict(self.controller_usage),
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
    # Same LSM library also exposes ordinary single-key operations.
    # ------------------------------------------------------------------
    def db_set(self, key: str, value: str) -> None:
        self.store.put(key, value)

    def db_get(self, key: str) -> Optional[str]:
        return self.store.get(key)

    def put_kv(self, key: str, value: str) -> None:
        self.store.put(key, value)

    def get_kv(self, key: str) -> Optional[str]:
        return self.store.get(key)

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
        return self.store.merge_segments(
            segment_names,
            gate=gate,
            io_hook=io_hook,
            crash_point=crash_point,
        )

    merge = compact

    def start_compaction(
        self,
        segment_names: Optional[Sequence[str]] = None,
        *,
        gate: Optional[MergeGate] = None,
        io_hook: Optional[Any] = None,
        crash_point: Optional[str] = None,
    ) -> Tuple[threading.Thread, MergeGate]:
        return self.store.start_merge(
            segment_names,
            gate=gate,
            io_hook=io_hook,
            crash_point=crash_point,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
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
