from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import struct
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast

from bleak.backends.scanner import AdvertisementData
from bleak.exc import BleakDBusError, BleakError
from bleak_retry_connector import (
    BLEAK_RETRY_EXCEPTIONS,
    MAX_CONNECT_ATTEMPTS,
    BleakNotFoundError,
    BLEDevice,
    get_device,
)
from lru import LRU  # pylint: disable=no-name-in-module

from . import activity_capture
from .activity_log import GetLogError, LogRecord, parse_log_event_packet
from .const import (
    APPLE_MFR_ID,
    HAP_ENCRYPTED_FIRST_BYTE,
    HAP_FIRST_BYTE,
    MANUAL_INTERVENTION_STATUSES,
    SETUP_CONDITION_STATUSES,
    YALE_MFR_IDS,
    AuthState,
    BatteryState,
    Brand,
    ConnectionInfo,
    DoorStatus,
    LockInfo,
    LockState,
    LockStateValue,
    LockStatus,
    RtcWrite,
    StatusReply,
)
from .lock import (
    Lock,
    validate_keycode_slot,
    validate_parameter_id,
    validate_parameter_value,
    validate_rtc_offset,
    validate_rtc_timestamp,
    validate_status_type,
    validate_timezone_info,
    validate_unity_parameter_value,
)
from .session import (
    AuthError,
    BluetoothError,
    DisconnectedError,
    NoAdvertisementError,
    NotRunningError,
    OperationFailedError,
    OperationIncompleteError,
    ResponseError,
    ResultUnknownError,
    YaleXSBLEError,
)
from .util import (
    _exc_cause,
    asyncio_timeout,
    encode_keycode_pin,
    is_disconnected_error,
    local_name_is_unique,
)

_LOGGER = logging.getLogger(__name__)

# Advertisement debugger (this one is quite noisy so it has its only logger)
_ADV_LOGGER = logging.getLogger("yalexs_ble_adv")

WrapFuncType = TypeVar("WrapFuncType", bound=Callable[..., Any])
_T = TypeVar("_T")

# A monotonic timestamp ~one day in the past, used as a "never happened /
# no deadline" sentinel. Makes no assumption about the clock's epoch.
NEVER_TIME = time.monotonic() - 86400.0

DEFAULT_ATTEMPTS = 4

# How long to wait to disconnect after an operation
DISCONNECT_DELAY = 5.1

# How long to wait to disconnect after an operation if there is a pending update
DISCONNECT_DELAY_PENDING_UPDATE = 12.5

# The lock drops an idle link after this long.
IDLE_DISCONNECT_TIME = 30.0
KEEP_ALIVE_TIME = 25.0

# Reconnect delay while updates keep failing; doubles per failure up to the
# cap. A state-changing advertisement still pulls an update earlier.
RECONNECT_BACKOFF_TIME = 2.0
MAX_RECONNECT_BACKOFF_TIME = 60.0

# Number of seconds to wait after the first connection
# to disconnect to free up the bluetooth adapter.
FIRST_CONNECTION_DISCONNECT_TIME = 2.1

# After a lock operation we need to wait for the lock to
# update its state or it will return a stale state.
LOCK_STALE_STATE_DEBOUNCE_DELAY = 6.1

# How long to wait before processing an advertisement change
ADV_UPDATE_COALESCE_SECONDS = 0.05

# How long to wait before processing the first update
FIRST_UPDATE_COALESCE_SECONDS = 0.01

# How long to wait before processing a HomeKit advertisement change
HK_UPDATE_COALESCE_SECONDS = 0.025

# How long to wait before processing a manual update request
MANUAL_UPDATE_COALESCE_SECONDS = 0.05

# BLE connection parameters for always-connected mode (battery saving)
# After the initial sync, we switch to a low duty cycle to conserve battery.
# Values are in BLE units: intervals in 1.25ms, timeout in 10ms.
#
# The idle duty cycle is set by peripheral latency, not by the interval: the
# lock may skip up to SLOW_LATENCY connection events, so it wakes about every
# (1 + SLOW_LATENCY) * interval = 510ms. Keeping the interval short means the
# lock drops latency and drains its notifications at the base interval as soon
# as it has something to send. Pinning min == max at a long interval instead
# (1000ms) makes notification delivery, which is acknowledgement gated at one
# frame per two connection events, take ~2s per frame; a lock operation's
# three-frame reply then needs >6s to drain and the next command is issued
# while the previous operation's frames are still arriving.
SLOW_MIN_INTERVAL = 24  # 30ms
SLOW_MAX_INTERVAL = 24  # 30ms
SLOW_LATENCY = 16  # up to 16 skipped connection events (510ms)
SLOW_TIMEOUT = 600  # 6000ms (spec minimum here is (1 + 16) * 30ms * 2 = 1020ms)

# How long to wait to query the lock after an operation to make sure its not jammed
POST_OPERATION_SYNC_TIME = 10.00

# How long after the lock last reported a jam or setup condition the report
# takes precedence over a command of ours.
JAMMED_PRECEDENCE_TIME = 5.0

# How long a reported jam or setup condition stays on display; a poll soon
# after a jam may report a position the mechanism is not in.
JAMMED_HOLD_TIME = 30.0

# How long to wait before re-checking while an operation holds the lock.
OPERATION_IN_PROGRESS_DEFER_SECONDS = 1.0

# How long to wait if we get an update storm from the lock
UPDATE_IN_PROGRESS_DEFER_SECONDS = DISCONNECT_DELAY - 1

# Statuses that report a position the lock is holding; the attention statuses
# qualify because they end only by hand, and UNLATCHED because the lock holds
# it for the dwell. Any other status must stay out of _seen_this_session so the
# follow-up lock_status() poll runs.
POSITION_READINGS = MANUAL_INTERVENTION_STATUSES | {
    LockStatus.LOCKED,
    LockStatus.UNLOCKED,
    LockStatus.UNLATCHED,
    LockStatus.SECUREMODE,
}

# Statuses the lock reports while the motor runs.
TRANSITIONAL_READINGS = frozenset(
    {LockStatus.LOCKING, LockStatus.UNLOCKING, LockStatus.UNLATCHING}
)

RETRY_BACKOFF_EXCEPTIONS = (BleakDBusError, DisconnectedError)

RETRY_EXCEPTIONS = (ResponseError, *BLEAK_RETRY_EXCEPTIONS)

RETRYABLE_EXCEPTIONS = (*RETRY_BACKOFF_EXCEPTIONS, *RETRY_EXCEPTIONS)

# 255 seems to be broadcast randomly when
# there is no update from the lock.
VALID_ADV_VALUES = {0, 1}

AUTH_FAILURE_TO_START_REAUTH = 5

# How long to wait before retrying battery after a timeout (5 minutes)
BATTERY_TIMEOUT_COOLDOWN = 300

# How long to wait before requesting door status again after a timeout (5 minutes).
DOOR_STATUS_TIMEOUT_COOLDOWN = 300

# How often to re-poll battery state in always_connected mode (10 minutes)
BATTERY_REFRESH_INTERVAL = 600

# How long the status poll asks for the lock status alone once the combined
# poll stands down (24 hours).
COMBINED_STATUS_POLL_FAILURE_BACKOFF = 86400

# Unanswered combined polls in a row that stand the combined poll down; more
# than one, so that one lost notification does not.
COMBINED_STATUS_POLL_FAILURE_THRESHOLD = 3

# How often to poll the activity log's unread count (15 minutes). The count is
# a level that moves at the pace of lock use, and fifteen minutes is the
# interval the field series was sampled at. Not conditioned on
# always_connected: in on-demand mode the cycle it rides is whatever update the
# consumer asks for, so the interval is a floor on the spacing rather than a
# schedule.
ACTIVITY_LOG_POLL_INTERVAL = 900

# How many count polls in a row may time out or have their reply frame rejected
# before the poll stands down (3). Each failure below the threshold puts the
# next poll a full interval away. One answer of either kind is not enough to say
# the lock will not serve the subtype: a timeout may be a lost notification, and
# a rejected reply frame may be a damaged one. A poll that returns a count
# resets the failures, so a lock that answers intermittently is never stood down
# and pays a session wait on each silent poll.
ACTIVITY_LOG_POLL_FAILURE_THRESHOLD = 3

# How long the count poll is left off once the threshold is reached (24 hours).
# After it one poll is sent: if that times out or its reply frame is rejected
# the backoff is set again; if it returns a count the failures reset.
ACTIVITY_LOG_POLL_FAILURE_BACKOFF = 86400

# Failed drains in a row before the drain backs off for FAILURE_BACKOFF seconds.
ACTIVITY_DRAIN_FAILURE_THRESHOLD = 3
ACTIVITY_DRAIN_FAILURE_BACKOFF = 3600
# GetLog reads allowed without a clean GetLogError, counted from the last one;
# a backlog drain also gets its unread count.
ACTIVITY_DRAIN_MARGIN = 128
# Twice the 512 records the activity log was seen to hold.
UNREAD_COUNT_LIMIT = 1024
# Seconds we allow the lock to write its first record of a settled change of the
# displayed lock status.
ACTIVITY_DRAIN_WINDOW = 2.0
# Seconds after which the drain warns that a log record callback has not returned.
LOG_RECORD_CALLBACK_WARNING_TIME = 2.0

# Receives each decoded activity log record and its backlog flag.
LogRecordCallback = Callable[[LogRecord, bool], Awaitable[None]]


def _select_yale_payload(
    mfr_data: Mapping[int, bytes],
) -> tuple[int | None, bytes | None]:
    """Choose the payload to read, and its company ID, from the Yale IDs present.

    A 1-byte payload first, then any non-empty one, 465 first on a tie. Both
    None when no Yale ID is present.
    """
    present = [
        (mfr_id, mfr_data[mfr_id]) for mfr_id in YALE_MFR_IDS if mfr_id in mfr_data
    ]
    if not present:
        return None, None
    # The scanner merges manufacturer data per company ID, so the payload under
    # one ID may be a cached frame while the current value arrives under the other.
    return min(present, key=lambda item: (len(item[1]) != 1, not item[1]))


class _ActivityDrainReadError(Exception):
    """Raised by a drain read that failed, once the failure is logged."""


async def _get_log(lock: Lock) -> bytes:
    """Read the lock's oldest activity log record."""
    return await lock.get_log()


def _drainable_count(count: int) -> int:
    """Return count, or raise ResponseError for a count the drain does not read."""
    if count < 0 or count >= UNREAD_COUNT_LIMIT:
        raise ResponseError(f"Unread count {count} is not a depth")
    return count


# Option name to the attribute configure() sets and the type its value has
# besides None, which restores the attribute's default.
_OPTIONS: dict[str, tuple[str, type]] = {
    "activity_count": ("_activity_count", bool),
    "always_connected": ("_always_connected", bool),
    "battery_reporting": ("_battery_reporting", bool),
    "clock": ("_clock", bool),
    "door_sense": ("_door_sense_override", bool),
    "parameters": ("_parameters", bool),
    "secure_mode": ("_secure_mode", bool),
    "status": ("_status", bool),
    "unity_parameters": ("_unity_parameters", bool),
    "unlatch": ("_unlatch", bool),
}


@dataclass(frozen=True)
class ConfigureReport:
    """The result of configure().

    accepted holds the names passed that this version knows, ignored the names
    passed that it does not.
    """

    accepted: frozenset[str]
    ignored: frozenset[str]


def operation_lock(func: WrapFuncType) -> WrapFuncType:
    """Define a wrapper to only allow a single operation at a time."""

    async def _async_wrap_operation_lock(
        self: PushLock, *args: Any, **kwargs: Any
    ) -> None:
        _LOGGER.debug("%s: Acquiring lock", self.name)
        async with self._operation_lock:
            return await func(self, *args, **kwargs)

    return cast(WrapFuncType, _async_wrap_operation_lock)


class AuthFailureHistory:
    """Track the number of auth failures."""

    def __init__(self) -> None:
        """Init the history."""
        self._failures_by_mac: dict[str, int] = LRU(1024)

    def auth_failed(self, mac: str) -> None:
        """Increment the number of auth failures."""
        self._failures_by_mac[mac] = self._failures_by_mac.get(mac, 0) + 1

    def auth_success(self, mac: str) -> None:
        """Reset the number of auth failures."""
        self._failures_by_mac[mac] = 0

    def should_raise(self, mac: str) -> bool:
        """Return if we should raise an error."""
        return self._failures_by_mac.get(mac, 0) >= AUTH_FAILURE_TO_START_REAUTH


_AUTH_FAILURE_HISTORY = AuthFailureHistory()


class _PendingTasks:
    """Hold each address's running tasks of one kind until each ends."""

    def __init__(self) -> None:
        self._tasks: dict[str, set[asyncio.Task[None]]] = {}

    def pending(self, address: str) -> set[asyncio.Task[None]]:
        """Return the address's running tasks, whatever its letter case."""
        return set(self._tasks.get(address.upper(), ()))

    def record(self, address: str, task: asyncio.Task[None]) -> None:
        """Hold task among the address's tasks until it ends."""
        key = address.upper()
        self._tasks.setdefault(key, set()).add(task)
        task.add_done_callback(functools.partial(self._forget, key))

    def _forget(self, key: str, task: asyncio.Task[None]) -> None:
        """Remove task from the key's tasks."""
        self._tasks[key].discard(task)


_PENDING_TEARDOWNS = _PendingTasks()

# We allow this long for a close, its failed-write disconnects, and a stop's drain.
CLOSE_LIMIT = 50.0

_PENDING_CLOSES = _PendingTasks()


def retry_bluetooth_connection_error(func: WrapFuncType) -> WrapFuncType:
    """Retry a PushLock method on an AuthError or one of RETRYABLE_EXCEPTIONS.

    A BleakNotFoundError is raised without a retry.
    """
    return _retry_on_connection_error(func, None)


def _retry_lock_operation(func: WrapFuncType) -> WrapFuncType:
    """Retry a lock operation as retry_bluetooth_connection_error does.

    Before each retry it raises OperationIncompleteError while a jam or setup
    condition the lock reported takes precedence, whatever position the lock
    has reported since.
    """
    return _retry_on_connection_error(
        func, lambda lock, error: lock._end_a_retry_under_precedence(error)
    )


def _retry_on_connection_error(
    func: WrapFuncType,
    before_retry: Callable[[PushLock, Exception | None], None] | None,
) -> WrapFuncType:
    """Wrap func in a loop of up to DEFAULT_ATTEMPTS attempts."""

    async def _async_wrap_retry_bluetooth_connection_error(
        self: PushLock, *args: Any, **kwargs: Any
    ) -> Any:
        _LOGGER.debug("%s: Starting retry loop", self.name)
        max_attempts = DEFAULT_ATTEMPTS - 1
        last_error: Exception | None = None

        for attempt in range(DEFAULT_ATTEMPTS):
            try:
                return await func(self, *args, **kwargs)
            except AuthError as err:
                last_error = err
                _AUTH_FAILURE_HISTORY.auth_failed(self.address)
                if _AUTH_FAILURE_HISTORY.should_raise(self.address):
                    # If the bluetooth connection drops in the middle of authentication
                    # we may see it as a failed authentication. If we see 5 failed
                    # authentications in a row we can reasonably assume that the key has
                    # changed and we should re-authenticate.
                    self._update_any_state([AuthState(successful=False)])
                    raise
                backoff = 0.25
            except BleakNotFoundError:
                # The lock cannot be found so there is no
                # point in retrying.
                raise
            except RETRYABLE_EXCEPTIONS as err:
                last_error = err
                await self._async_handle_disconnected(err)
                if attempt >= max_attempts:
                    _LOGGER.debug(
                        "%s: %s error calling %s, reach max attempts (%s/%s)",
                        self.name,
                        type(err),
                        func,
                        attempt,
                        max_attempts,
                        exc_info=True,
                    )
                    if is_disconnected_error(err):
                        raise DisconnectedError(str(err)) from err
                    raise
                # Backoff-class errors (BleakDBusError, DisconnectedError) get
                # a brief pause so the BLE stack can settle before reconnecting.
                backoff = 0.25 if isinstance(err, RETRY_BACKOFF_EXCEPTIONS) else 0
            if attempt < max_attempts:
                if before_retry is not None:
                    before_retry(self, last_error)
                _LOGGER.debug(
                    "%s: %s error calling %s, retrying in %ss (%s/%s)...",
                    self.name,
                    type(last_error),
                    func,
                    backoff,
                    attempt,
                    max_attempts,
                    exc_info=last_error,
                )
                if backoff:
                    await asyncio.sleep(backoff)
        # Below the re-auth latch an auth failure is read as a link dropped
        # mid-authentication, so the exhausted attempts fail as a disconnect.
        raise DisconnectedError(str(last_error)) from last_error

    return cast(WrapFuncType, _async_wrap_retry_bluetooth_connection_error)


# The secure lock a reported status settles to; a status absent here applies
# to both locks.
_SECURE_FOR_STATUS = {
    LockStatus.SECUREMODE: LockStatus.LOCKED,
    LockStatus.LOCKING: LockStatus.UNLOCKED,
    LockStatus.LOCKED: LockStatus.UNLOCKED,
    LockStatus.UNLOCKED: LockStatus.UNLOCKED,
    LockStatus.UNLATCHED: LockStatus.UNLOCKED,
}


@dataclass(frozen=True)
class _Display:
    """The statuses shown on the main and secure locks."""

    lock: LockStatus
    secure: LockStatus

    @property
    def settled(self) -> bool:
        """Whether both locks show a position the lock holds."""
        return {self.lock, self.secure} <= POSITION_READINGS


def _project_lock_status(reported: LockStatus, state: LockState) -> _Display:
    """Project a reported status onto the display.

    The main lock keeps SECUREMODE for compatibility.
    """
    if reported in (LockStatus.UNLOCKING, LockStatus.UNLATCHING):
        # A secured lock's secure channel moves too; a retry's second stamp
        # keeps it moving.
        moving = state.secure in (LockStatus.LOCKED, LockStatus.UNLOCKING)
        secure = LockStatus.UNLOCKING if moving else LockStatus.UNLOCKED
        return _Display(reported, secure)
    return _Display(reported, _SECURE_FOR_STATUS.get(reported, reported))


def _securing_display(state: LockState) -> _Display:
    """Securing a lock that is already locked moves only the secure lock."""
    if state.lock in (LockStatus.LOCKED, LockStatus.SECUREMODE):
        return _Display(state.lock, LockStatus.LOCKING)
    return _Display(LockStatus.LOCKING, LockStatus.LOCKING)


def _session_write_failed(lock: Lock) -> bool:
    """Return whether a write on the lock's session has failed."""
    return lock.session is not None and lock.session.write_failed


@dataclass(frozen=True)
class _LockOperation:
    """A mechanical command with its transitional display and settled status."""

    op_attr: str
    pending: Callable[[LockState], _Display]
    complete: LockStatus


_LOCK_OPERATION = _LockOperation(
    "force_lock",
    functools.partial(_project_lock_status, LockStatus.LOCKING),
    LockStatus.LOCKED,
)
_UNLOCK_OPERATION = _LockOperation(
    "force_unlock",
    functools.partial(_project_lock_status, LockStatus.UNLOCKING),
    LockStatus.UNLOCKED,
)
_SECUREMODE_OPERATION = _LockOperation(
    "force_securemode", _securing_display, LockStatus.SECUREMODE
)
_UNLATCH_OPERATION = _LockOperation(
    "force_unlatch",
    functools.partial(_project_lock_status, LockStatus.UNLATCHING),
    LockStatus.UNLATCHED,
)


class PushLock:
    """A lock with push updates."""

    # Declared so mypy does not infer None from _init_operation_state.
    _operation_outcome: LockStatus | None
    _operation_failure: Exception | None

    def __init__(  # noqa: PLR0915
        self,
        local_name: str | None = None,
        address: str | None = None,
        ble_device: BLEDevice | None = None,
        key: str | None = None,
        key_index: int | None = None,
        advertisement_data: AdvertisementData | None = None,
        idle_disconnect_delay: float = DISCONNECT_DELAY,
        always_connected: bool = False,
        idle_disconnect_delay_pending_update: float = DISCONNECT_DELAY_PENDING_UPDATE,
        brand: Brand | str | None = None,
    ) -> None:
        """Init the lock watcher."""
        if local_name is None and address is None:
            raise ValueError("Must specify either local_name or address")
        if not address and not local_name_is_unique(local_name):
            raise ValueError("local_name must be unique when address is not provided")

        self._local_name = local_name
        self._local_name_is_unique = local_name_is_unique(local_name)
        self._address = address
        self._name: str | None = None
        self._lock_info: LockInfo | None = None
        # A str is a Brand value, as a stored discovery hands it back.
        self._brand = Brand(brand) if brand is not None else None
        self._lock_state: LockState | None = None
        self._last_adv_value = -1
        self._last_hk_state = -1
        self._lock_key = key
        self._lock_key_index = key_index
        self._advertisement_data = advertisement_data
        self._ble_device = ble_device
        self._operation_lock = asyncio.Lock()
        self._running = False
        self._callbacks: list[
            Callable[[LockState, LockInfo, ConnectionInfo], None]
        ] = []
        self._activity_callbacks: list[LogRecordCallback] = []
        # Records still to be flagged backlog; None until the next drain reads
        # the unread count.
        self._backlog_remaining: int | None = None
        self._activity_drain_pending = False
        self._last_settled_lock_change_time = NEVER_TIME
        # When the drain window ends: ACTIVITY_DRAIN_WINDOW after the last settled
        # lock change, and NEVER_TIME once a record, a GetLog reply other than a
        # GetLogError, is read after it.
        self._activity_drain_window_end = NEVER_TIME
        self._activity_drain_failures = 0
        self._earliest_activity_drain_time = NEVER_TIME
        self._activity_drain_task: asyncio.Task[None] | None = None
        self._activity_drain_read_holds_lock = False
        self._update_task: asyncio.Task[None] | None = None
        self.loop = asyncio.get_running_loop()
        self._cancel_deferred_update: asyncio.TimerHandle | None = None
        self._client: Lock | None = None
        self._connect_lock = asyncio.Lock()
        self._seen_this_session: set[type[LockStateValue | AuthState]] = set()
        self._disconnect_timer: asyncio.TimerHandle | None = None
        self._keep_alive_timer: asyncio.TimerHandle | None = None
        self._idle_disconnect_delay_pending_update = (
            idle_disconnect_delay_pending_update
        )
        self._idle_disconnect_delay = idle_disconnect_delay
        self._next_disconnect_delay = idle_disconnect_delay
        self._first_update_future: asyncio.Future[None] | None = None
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._init_operation_state()
        # The next cycle reads lock_status() even if _seen_this_session would
        # skip it, since that reading may be the one to replace.
        self._force_lock_status_poll = False
        self._init_jam_state()
        # Every scheduled cycle is held to this, so none reads the lock while
        # the reported state is still settling.
        self._earliest_update_time = NEVER_TIME
        self._last_operation_complete_time = NEVER_TIME
        self._reconnect_backoff = 0.0
        self._init_options(always_connected)
        self._configure_report: ConfigureReport | None = None
        self._slow_params_set = False
        # Earliest next battery poll attempt (cooldown)
        self._earliest_battery_attempt_time = NEVER_TIME
        # Earliest next door status request after a timeout (cooldown).
        self._earliest_door_status_attempt_time = NEVER_TIME
        # Scheduled battery refresh time (in always_connected mode)
        self._next_battery_refresh_time = NEVER_TIME
        # Earliest next combined lock and door status poll.
        self._earliest_combined_status_poll_time = NEVER_TIME
        # Unanswered combined polls in a row (see
        # COMBINED_STATUS_POLL_FAILURE_THRESHOLD).
        self._unanswered_combined_status_polls = 0
        # Whether a cycle has completed while the watcher was running. The count
        # poll waits for it, so the first running cycle of a PushLock, which a
        # consumer's first update resolves from, sends no count poll: a session
        # wait inside that budget can push the update past it, and a consumer that
        # treats a failed first update as a failed start rebuilds the watcher with
        # a fresh failure count. Neither a reconnect nor start() resets it, nor the
        # two fields below.
        self._first_running_cycle_complete = False
        # Next unread count poll; NEVER_TIME so the first cycle that may poll does.
        self._next_activity_log_poll_time = NEVER_TIME
        # Count polls in a row that timed out after a write that returned, or
        # whose reply frame the session rejected.
        self._activity_log_poll_failures = 0

    @property
    def local_name(self) -> str | None:
        """Get the local name."""
        return self._local_name

    @property
    def name(self) -> str:
        """Get the name of the lock."""
        if self._name:
            return self._name
        if self._local_name_is_unique and self._local_name:
            return self._local_name
        return self.address

    @property
    def address(self) -> str:
        """Get the address of the lock."""
        if self._ble_device:
            return self._ble_device.address
        assert self._address is not None  # nosec
        return self._address

    @property
    def door_status(self) -> DoorStatus:
        """Return the current door status."""
        return self._lock_state.door if self._lock_state else DoorStatus.UNKNOWN

    @property
    def door_sense(self) -> bool:
        """Return whether the lock is treated as having a door sensor.

        The library sends a door request only when this is True, and a door
        status the lock pushes is applied either way. The answer can change
        once the lock info is read; _door_sense_resolved() holds the rule.
        """
        return self._door_sense_resolved()

    @property
    def battery_reporting(self) -> bool:
        """Return whether the library polls the lock's battery.

        The battery_reporting option decides when set. With it unset,
        LockInfo.battery_reporting decides, so the answer is False until the
        lock info is read and can change then. A battery value the lock pushes
        is applied either way.
        """
        if self._battery_reporting is not None:
            return self._battery_reporting
        return bool(self._lock_info and self._lock_info.battery_reporting)

    @property
    def lock_status(self) -> LockStatus:
        """Return the current lock status."""
        return self._lock_state.lock if self._lock_state else LockStatus.UNKNOWN

    @property
    def secure_status(self) -> LockStatus:
        """Return the current status of the secure lock."""
        return self._lock_state.secure if self._lock_state else LockStatus.UNKNOWN

    @property
    def battery(self) -> BatteryState | None:
        """Return the current battery state."""
        return self._lock_state.battery if self._lock_state else None

    @property
    def auth(self) -> AuthState | None:
        """Return the current auth state."""
        return self._lock_state.auth if self._lock_state else None

    @property
    def unread_event_count(self) -> int | None:
        """Return the activity log's unread count, None until a count has been read."""
        return self._lock_state.unread_event_count if self._lock_state else None

    @property
    def lock_state(self) -> LockState | None:
        """Return the current lock state."""
        return self._lock_state

    @property
    def lock_info(self) -> LockInfo | None:
        """Return the current lock info."""
        return self._lock_info

    @property
    def brand(self) -> Brand:
        """The lock's brand: certain from its model, else as paired, else August."""
        if self._lock_info is not None and (known := self._lock_info.brand) is not None:
            return known
        return self._brand or Brand.AUGUST

    @property
    def configure_report(self) -> ConfigureReport | None:
        """Return the report of the last configure() call that returned, or None."""
        return self._configure_report

    @property
    def options(self) -> dict[str, Any]:
        """Return a new dict of each option name and the value it holds now."""
        return {
            name: getattr(self, field) for name, (field, _) in _OPTIONS.items()
        } | self._unknown_options

    @property
    def connection_info(self) -> ConnectionInfo | None:
        """Return the current connection info."""
        if self._advertisement_data:
            return ConnectionInfo(self._advertisement_data.rssi)
        return None

    @property
    def ble_device(self) -> BLEDevice | None:
        """Return the current BLEDevice."""
        return self._ble_device

    @property
    def is_connected(self) -> bool:
        """Return if the lock is connected."""
        return bool(self._client and self._client.is_connected)

    def set_name(self, name: str) -> None:
        """Set the name of the lock."""
        self._name = name

    def reset_advertisement_state(self) -> None:
        """Reset the advertisement state."""
        self._last_adv_value = -1
        self._last_hk_state = -1

    def register_callback(
        self, callback: Callable[[LockState, LockInfo, ConnectionInfo], None]
    ) -> Callable[[], None]:
        """Register a callback to be called when the lock state changes."""

        def unregister_callback() -> None:
            self._callbacks.remove(callback)

        self._callbacks.append(callback)
        return unregister_callback

    def register_log_record_callback(
        self, callback: LogRecordCallback
    ) -> Callable[[], None]:
        """Register an async callback for every log record and its backlog flag.

        Returns the remover.
        """
        arms_backlog = not self._activity_callbacks
        self._activity_callbacks.append(callback)
        if arms_backlog:
            self._backlog_remaining = None
            self._owe_activity_drain()

        def unregister_log_record_callback() -> None:
            self._activity_callbacks.remove(callback)

        return unregister_log_record_callback

    def set_lock_key(self, key: str, slot: int) -> None:
        """Set the lock key."""
        self._lock_key = key
        self._lock_key_index = slot

    def _init_options(self, always_connected: bool) -> None:
        """Set each option's field to its default and record the defaults."""
        self._always_connected = always_connected
        self._battery_reporting: bool | None = None
        self._door_sense_override: bool | None = None
        self._activity_count: bool | None = None
        # No library code acts on these: an accepted name tells a consumer that
        # this version has the calls the name stands for.
        self._clock: bool | None = None
        self._parameters: bool | None = None
        self._secure_mode: bool | None = None
        self._status: bool | None = None
        self._unity_parameters: bool | None = None
        self._unlatch: bool | None = None
        # The values configure() restores for an option given as None.
        self._option_defaults: dict[str, bool | None] = {
            field: getattr(self, field) for field, _ in _OPTIONS.values()
        }
        self._unknown_options: dict[str, Any] = {}

    @classmethod
    def supported_options(cls) -> frozenset[str]:
        """Return the option names this version of configure() accepts."""
        return frozenset(_OPTIONS)

    def configure(self, options: Mapping[str, Any]) -> ConfigureReport:
        """Set per-lock options before start() and return a ConfigureReport.

        None restores a known option's value from before the first call. Raises
        RuntimeError while the PushLock is running; validate() runs its cycle
        without starting the PushLock. An accepted name is one this version
        knows, not one whose value took effect. The options property returns the
        value each option holds, and the door_sense and battery_reporting
        properties return the answers the library acts on.
        """
        if self._running:
            raise RuntimeError(f"{self.name}: configure() must run before start()")
        accepted: dict[str, Any] = {}
        ignored: dict[str, Any] = {}
        for key, value in options.items():
            if not isinstance(key, str):
                # Checked before any write: the log line's join would raise
                # later, after the writes, with a message that names no option.
                raise TypeError(
                    f"{self.name}: option name must be str, got {type(key).__name__}"
                )
            if (option := _OPTIONS.get(key)) is None:
                # Unknown names are reported rather than refused, so a consumer
                # written for another version of the library still runs.
                ignored[key] = value
                continue
            if value is not None and not isinstance(value, option[1]):
                raise TypeError(
                    f"{self.name}: option {key!r} must be "
                    f"{option[1].__name__} or None, got {type(value).__name__}"
                )
            accepted[key] = value
        # Applied only after every value has passed, so a TypeError changes nothing.
        for key, value in accepted.items():
            field = _OPTIONS[key][0]
            setattr(
                self, field, self._option_defaults[field] if value is None else value
            )
        self._unknown_options.update(ignored)
        _LOGGER.info(
            "%s: Configured options: %s; ignored %s",
            self.name,
            ", ".join(f"{name}={value}" for name, value in sorted(accepted.items()))
            or "none",
            ", ".join(sorted(ignored)) or "none",
        )
        self._configure_report = ConfigureReport(
            frozenset(accepted), frozenset(ignored)
        )
        return self._configure_report

    def set_ble_device(self, ble_device: BLEDevice) -> None:
        """Set the ble device."""
        self._ble_device = ble_device
        self._address = ble_device.address

    def set_advertisement_data(self, advertisement_data: AdvertisementData) -> None:
        """Set the advertisement data."""
        self._advertisement_data = advertisement_data

    def _get_lock_instance(self) -> Lock:
        """Get the lock instance."""
        assert self._ble_device is not None  # nosec
        assert self._lock_key is not None  # nosec
        assert self._lock_key_index is not None  # nosec
        return Lock(
            lambda: self._ble_device,
            self._lock_key,
            self._lock_key_index,
            self.name,
            self._state_callback,
            self._lock_info,
            self._disconnected_callback,
            op_response_callback=self._hold_update,
        )

    def _disconnected_callback(self) -> None:
        """Handle a disconnect from the lock."""
        _LOGGER.debug("%s: Disconnected from lock callback", self.name)
        if self._update_in_flight():
            # The running update re-arms the reconnect when it ends.
            return
        self._schedule_reconnect()

    def _update_in_flight(self) -> bool:
        return self._update_task is not None and not self._update_task.done()

    def _schedule_reconnect(self) -> None:
        """Reconnect an always-connected lock, paced by the backoff."""
        if (
            self._running
            and self._always_connected
            and not _AUTH_FAILURE_HISTORY.should_raise(self.address)
        ):
            _LOGGER.debug("%s: Scheduling reconnect", self.name)
            self._schedule_future_update_with_debounce(self._reconnect_backoff)

    def _keep_alive(self) -> None:
        """Keep the lock connection alive."""
        if not self._always_connected:
            return
        _LOGGER.debug("%s: Executing keep alive", self.name)
        if not self._update_in_flight():
            if self.is_connected and self._floor_outlasts_the_link():
                # A read that returns no position keeps the link up when the
                # floor's end would come after the lock's idle cutoff.
                self.background_task(self._keep_link_alive())
            # Debounced so a backoff longer than KEEP_ALIVE_TIME is not pushed
            # out on every tick; a running update re-arms on its own exit.
            self._schedule_future_update_with_debounce(self._reconnect_backoff)
        self._schedule_next_keep_alive(KEEP_ALIVE_TIME)

    async def _keep_link_alive(self) -> None:
        """Send a read that returns no position: the battery, or else the door."""
        async with self._operation_lock:
            if (
                not self._running
                or not self.is_connected
                or not self._floor_outlasts_the_link()
            ):
                return
            # Connected, so this hands back the link without a connect.
            lock = await self._ensure_connected()
            if self._lock_info is None:
                return
            try:
                answered = await self._poll_battery(lock, force=True)
                if not answered:
                    answered = await self._poll_door_status(lock, force=True)
            except (TimeoutError, *RETRYABLE_EXCEPTIONS) as ex:
                # The cycle at the floor's end retries and reports the link.
                _LOGGER.debug(
                    "%s: Keep-alive status poll failed: %s", self.name, _exc_cause(ex)
                )
                return
            if answered:
                # Only an answer is known to have restarted the lock's idle window.
                self._last_operation_complete_time = time.monotonic()
                self._reschedule_next_keep_alive()

    def _floor_outlasts_the_link(self) -> bool:
        """Whether the cycle at the floor's end would come after the idle cutoff."""
        # A second of margin for the request to reach the lock.
        return (
            self._earliest_update_time - self._last_operation_complete_time
            > IDLE_DISCONNECT_TIME - 1.0
        )

    def _clear_reconnect_backoff(self) -> None:
        """A completed update or operation proves the link; drop the backoff."""
        self._reconnect_backoff = 0.0

    def _time_since_last_operation(self) -> float:
        """Return the time since the last operation."""
        return time.monotonic() - self._last_operation_complete_time

    def _reschedule_next_keep_alive(self) -> None:
        """Reschedule the next keep alive."""
        next_keep_alive_time = max(
            0, KEEP_ALIVE_TIME - self._time_since_last_operation()
        )
        self._schedule_next_keep_alive(next_keep_alive_time)

    def _schedule_next_keep_alive(self, delay: float) -> None:
        """Schedule the next keep alive."""
        self._cancel_keepalive_timer()
        if not self._always_connected or not self._running:
            return
        _LOGGER.debug(
            "%s: Scheduling next keep alive in %s seconds",
            self.name,
            delay,
        )
        self._keep_alive_timer = self.loop.call_later(
            delay,
            self._keep_alive,
        )

    def _reset_disconnect_timer(self) -> None:
        """Reset disconnect timer."""
        if self._always_connected or not self._running:
            return
        self._cancel_disconnect_timer()
        self._expected_disconnect = False
        timeout = self._next_disconnect_delay
        _LOGGER.debug(
            "%s: Resetting disconnect timer to %s seconds", self.name, timeout
        )
        self._disconnect_timer = self.loop.call_later(
            timeout, self._disconnect_with_timer, timeout
        )

    async def _execute_forced_disconnect(self, reason: str) -> None:
        """Execute forced disconnection, then wait up to CLOSE_LIMIT for the drain."""
        self._cancel_disconnect_timer()
        _LOGGER.debug("%s: Executing forced disconnect: %s", self.name, reason)
        if (update_task := self._update_task) and not update_task.done():
            self._update_task = None
            update_task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await update_task
        await self._execute_disconnect_logging_errors()
        if (drain := self._activity_drain_task) is not None:
            done, _ = await asyncio.wait((drain,), timeout=CLOSE_LIMIT)
            if not done:
                _LOGGER.error(
                    "%s: The canceled activity log drain did not end in %s seconds",
                    self.name,
                    CLOSE_LIMIT,
                )

    def _disconnect_with_timer(self, timeout: float) -> None:
        """
        Disconnect from device.

        This should only ever be called from _reset_disconnect_timer
        """
        if self._operation_lock.locked():
            _LOGGER.debug("%s: Disconnect timer reset due to operation lock", self.name)
            self._reset_disconnect_timer()
            return
        if self._cancel_deferred_update:
            _LOGGER.debug(
                "%s: Disconnect timer fired while we were waiting to update", self.name
            )
            self._reset_disconnect_timer()
            self._cancel_future_update()
            self._deferred_update()
            return
        self._cancel_disconnect_timer()
        self.background_task(self._execute_timed_disconnect(timeout))

    def _cancel_disconnect_timer(self) -> None:
        """Cancel disconnect timer."""
        if self._disconnect_timer:
            self._disconnect_timer.cancel()
            self._disconnect_timer = None

    def _cancel_keepalive_timer(self) -> None:
        """Cancel keep alive timer."""
        if self._keep_alive_timer:
            self._keep_alive_timer.cancel()
            self._keep_alive_timer = None

    async def _execute_timed_disconnect(self, timeout: float) -> None:
        """Execute timed disconnection."""
        _LOGGER.debug(
            "%s: Executing timed disconnect after timeout of %s",
            self.name,
            timeout,
        )
        await self._execute_disconnect()

    async def _async_handle_disconnected(self, exc: Exception) -> None:
        """Clean up after a disconnect."""
        _LOGGER.debug(
            "%s: Disconnected due to %s, cleaning up", self.name, _exc_cause(exc)
        )
        if self._connect_lock.locked():
            _LOGGER.error(
                "%s: Disconnected while connection was in progress, ignoring",
                self.name,
            )
            return
        self._cancel_disconnect_timer()
        await self._execute_disconnect()

    async def _execute_disconnect(self) -> None:
        """Execute disconnection."""
        async with self._connect_lock:
            if (
                self._running and self._disconnect_timer
            ):  # If the timer was reset, don't disconnect
                return
            await self._close_client()

    async def _close_client(self) -> None:
        """Close the link of the Lock held in _client, if one is held."""
        client = self._client
        self._client = None
        if client:
            _LOGGER.debug("%s: Disconnecting", self.name)
            await self._close(client)
            _LOGGER.debug("%s: Disconnect ended", self.name)

    async def _close(self, lock: Lock) -> None:
        """Disconnect lock on its own task, which a canceled caller leaves running."""
        close = self.loop.create_task(self._close_or_give_up(lock))
        _PENDING_CLOSES.record(self.address, close)
        caller = asyncio.current_task()
        assert caller is not None  # nosec
        if caller.cancelling():
            close.add_done_callback(self._log_close_error)
            raise asyncio.CancelledError
        try:
            await asyncio.wait((close,))
        except asyncio.CancelledError:
            close.add_done_callback(self._log_close_error)
            raise
        close.result()

    async def _close_or_give_up(self, lock: Lock) -> None:
        """Disconnect lock, giving up after CLOSE_LIMIT seconds."""
        try:
            async with asyncio_timeout(CLOSE_LIMIT) as limit:
                await lock.disconnect()
        except TimeoutError:
            if not limit.expired():
                raise
            _LOGGER.debug(
                "%s: Gave up on the close after %s seconds", self.name, CLOSE_LIMIT
            )
            # The answer to a failed write's disconnect still running can end the
            # next attempt's link to the address.
            if disconnects := lock._running_failed_write_disconnects():
                _, running = await asyncio.wait(disconnects, timeout=CLOSE_LIMIT)
                if running:
                    _LOGGER.debug(
                        "%s: Gave up on the failed-write disconnects"
                        " after a further %s seconds",
                        self.name,
                        CLOSE_LIMIT,
                    )

    def _log_close_error(self, close: asyncio.Task[None]) -> None:
        """Log the error of a close whose caller was canceled."""
        if not close.cancelled() and (exc := close.exception()) is not None:
            _LOGGER.error("%s: Disconnect raised", self.name, exc_info=exc)

    async def _wait_for_closes(self) -> None:
        """Wait for every running link close of the address."""
        if pending := _PENDING_CLOSES.pending(self.address):
            _LOGGER.debug(
                "%s: Waiting for the running link closes of the address", self.name
            )
            await asyncio.wait(pending)

    async def _execute_disconnect_logging_errors(self) -> None:
        """Execute disconnection, logging an error it raises instead of raising it."""
        try:
            await self._execute_disconnect()
        except Exception:
            _LOGGER.exception("%s: Disconnect raised", self.name)

    async def _ensure_connected(self) -> Lock:
        """Ensure connection to device is established."""
        if self._connect_lock.locked():
            self._reset_disconnect_timer()
            _LOGGER.debug(
                "%s: Connection already in progress, waiting for it to complete",
                self.name,
            )
        if self.is_connected:
            assert self._client is not None  # nosec
            self._reset_disconnect_timer()
            return self._client
        async with self._connect_lock:
            # Check again while holding the lock
            if self.is_connected:
                assert self._client is not None  # type: ignore[unreachable] # nosec
                self._reset_disconnect_timer()
                return self._client
            await self._close_client()
            await self._wait_for_closes()
            self._client = self._get_lock_instance()
            max_attempts = 1 if self._first_update_future else MAX_CONNECT_ATTEMPTS
            try:
                await self._client.connect(max_attempts)
            except BaseException as ex:  # Might be cancelled
                _LOGGER.debug(
                    "%s: Failed to connect due to %s, forcing disconnect",
                    self.name,
                    _exc_cause(ex),
                )
                try:
                    await self._close_client()
                except Exception:
                    _LOGGER.exception(
                        "%s: Failed to disconnect after failed connect", self.name
                    )
                raise
            self._next_disconnect_delay = self._idle_disconnect_delay
            self._reset_disconnect_timer()
            # The request cooldowns and the combined poll's stand-down survive
            # the reconnect, so a lock that does not answer is not asked again on
            # each new connection.
            self._seen_this_session.clear()
            self._slow_params_set = False
            self._owe_activity_drain()
            return self._client

    async def securemode(self) -> None:
        """Set securemode; raises OperationFailedError on a reported failure."""
        await self._run_lock_operation(_SECUREMODE_OPERATION)

    async def lock(self) -> None:
        """Lock the lock; raises OperationFailedError on a reported failure."""
        await self._run_lock_operation(_LOCK_OPERATION)

    async def unlock(self) -> None:
        """Unlock the lock; raises OperationFailedError on a reported failure."""
        await self._run_lock_operation(_UNLOCK_OPERATION)

    async def unlatch(self) -> None:
        """Unlatch (momentarily open) the lock.

        Completes as UNLATCHED; the state the lock settles to after the dwell
        arrives as a later status update. Raises OperationFailedError on a
        reported failure.
        """
        await self._run_lock_operation(_UNLATCH_OPERATION)

    def _init_operation_state(self) -> None:
        """Initialize the per-operation fields so they read before any operation."""
        self._operation_outcome = None
        self._operation_window_open = False
        self._operation_in_flight = False
        self._operation_issued_at = NEVER_TIME
        self._operation_answered = False
        self._operation_failure = None
        self._command_may_have_reached_lock = False

    @operation_lock
    async def _run_lock_operation(self, operation: _LockOperation) -> None:
        """Run a lock operation; _finalize_operation runs on every exit."""
        self._cancel_future_update()
        self._operation_outcome = None
        self._operation_answered = False
        self._operation_failure = None
        self._command_may_have_reached_lock = False
        self._operation_in_flight = True
        # Taken under the operation lock, so a command queued behind another
        # counts from when it runs.
        self._operation_issued_at = time.monotonic()
        try:
            await self._execute_lock_operation(operation)
        except Exception as err:
            self._operation_outcome = LockStatus.UNKNOWN
            if isinstance(err, DisconnectedError) and not self._running:
                raise self._stopped_error("Lock operation") from err
            raise
        finally:
            self._finalize_operation()

    def _jam_takes_precedence(self) -> bool:
        """Whether a reported jam or setup condition takes precedence over the command.

        True for a report within JAMMED_PRECEDENCE_TIME before the command was
        issued, or since.
        """
        return (
            self._last_jam_event_time
            >= self._operation_issued_at - JAMMED_PRECEDENCE_TIME
        )

    def _end_a_retry_under_precedence(self, failure: Exception | None) -> None:
        """Refuse to retry a failed attempt while a reported jam takes precedence."""
        if failure is not None and self._jam_takes_precedence():
            raise OperationIncompleteError(
                f"{self.name}: a jam or setup condition the lock reported "
                "takes precedence over the command, whose attempt ended with "
                f"{failure!r}; it was not retried"
            ) from failure

    def _attention_holds_display(self, state: LockStatus, window_live: bool) -> bool:
        """Whether an attention status on display keeps state off it while window_live.

        Logs the state it keeps off the display.
        """
        if not (window_live and self.lock_status in MANUAL_INTERVENTION_STATUSES):
            return False
        _LOGGER.debug(
            "%s: %s not applied; a status needing attention holds the display",
            self.name,
            state,
        )
        return True

    def _operation_result(self, operation: _LockOperation, succeeded: bool) -> None:
        """Close the operation window and display a successful op-response.

        A failure's JAMMED reached the display on the same frame.
        """
        self._operation_answered = True
        self._close_operation_window()
        if not self._running or not succeeded:
            return
        if self._attention_holds_display(
            operation.complete, self._jam_takes_precedence()
        ):
            return
        # The answer supersedes a held status.
        self._release_jam_hold()
        self._display(
            _project_lock_status(operation.complete, self._get_current_state())
        )

    def _operation_write_success(self, operation: _LockOperation) -> None:
        """Display the operation's transitional state, releasing any display hold.

        Skipped once the op-response has been handled, and while an attention
        status holds the display.
        """
        if self._operation_answered:
            return
        pending = operation.pending(self._get_current_state())
        if self._attention_holds_display(pending.lock, self._jam_takes_precedence()):
            return
        self._release_jam_hold()
        self._display(pending)

    def _close_operation_window(self) -> None:
        self._operation_window_open = False

    def _finalize_operation(self) -> None:
        """Close the operation window, display the outcome, schedule the next poll."""
        self._operation_in_flight = False
        # The op-response decided the display when it arrived; the exit
        # decides it only for an operation that ended without one.
        outcome = None if self._operation_answered else self._operation_outcome
        self._close_operation_window()
        # Set before the stop check so a restarted watcher inherits them.
        self._force_lock_status_poll = True
        self._hold_update()
        if not self._running:
            # Stopped mid-operation: a cycle armed now would outlive the stop.
            # A restarted watcher polls the lock afresh, so a report from before
            # the stop neither takes precedence over its commands nor holds its
            # display.
            self._reset_jam_state()
            return
        # A hold still live here means the command's write never succeeded.
        if outcome is not None and not self._attention_holds_display(
            outcome, self._jam_takes_precedence() or self._jam_hold_live()
        ):
            self._display(_project_lock_status(outcome, self._get_current_state()))
        # The exit owns the next poll; drop any cycle armed during the operation.
        self._cancel_future_update()
        if self._always_connected and not self.is_connected:
            # This cycle is the dropped link's reconnect, so a hold cannot skip it.
            self._schedule_future_update_with_debounce(LOCK_STALE_STATE_DEBOUNCE_DELAY)
        elif not self._jam_hold_live():
            # A live hold polls at its own end. Unsettled: poll once the motor
            # has stopped, not at the keep-alive.
            if _Display(self.lock_status, self.secure_status).settled:
                delay = KEEP_ALIVE_TIME
            else:
                delay = LOCK_STALE_STATE_DEBOUNCE_DELAY
            self._schedule_future_update_with_debounce(delay)

    def _init_jam_state(self) -> None:
        """Initialize the jam state."""
        self._jammed_hold_deadline = NEVER_TIME
        self._jam_hold_timer: asyncio.TimerHandle | None = None
        # When the lock last reported a jam or setup condition.
        self._last_jam_event_time = NEVER_TIME

    def _reset_jam_state(self) -> None:
        """Forget the reported jam: a restarted watcher polls the lock afresh."""
        self._last_jam_event_time = NEVER_TIME
        self._release_jam_hold()

    def _jam_hold_live(self) -> bool:
        """Whether a reported jam or setup condition is within its display hold."""
        return time.monotonic() < self._jammed_hold_deadline

    def _schedule_jam_hold_timer(self, delay: float) -> None:
        self._cancel_jam_hold_timer()
        self._jam_hold_timer = self.loop.call_later(delay, self._jam_hold_ended)

    def _cancel_jam_hold_timer(self) -> None:
        if self._jam_hold_timer:
            self._jam_hold_timer.cancel()
            self._jam_hold_timer = None

    def _release_jam_hold(self) -> None:
        if self._jammed_hold_deadline != NEVER_TIME:
            _LOGGER.debug("%s: Releasing the display hold", self.name)
        self._jammed_hold_deadline = NEVER_TIME
        self._cancel_jam_hold_timer()

    def _a_command_holds_the_lock(self) -> bool:
        """True while a holder other than a drain read has the operation lock.

        A lock operation's exit clears a cycle armed now, so the cycle retries;
        a drain read hands the lock back, so the cycle queues behind it.
        """
        return (
            self._operation_lock.locked() and not self._activity_drain_read_holds_lock
        )

    def _jam_hold_ended(self) -> None:
        """Poll the lock now that the display hold has ended."""
        self._jam_hold_timer = None
        if self._a_command_holds_the_lock():
            self._schedule_jam_hold_timer(OPERATION_IN_PROGRESS_DEFER_SECONDS)
            return
        # Forced: the held status already counts as this session's reading.
        self._force_lock_status_poll = True
        self._schedule_future_update_with_debounce(0)

    def _admit_lock_status(self, incoming: LockStatus) -> LockStatus | None:
        """Decide the displayed lock status for a value the lock reported.

        None refuses the value, so nothing from it is applied.
        """
        if incoming in TRANSITIONAL_READINGS:
            # A lock polled mid-motion answers with the position it is leaving.
            self._hold_update()
        if incoming in MANUAL_INTERVENTION_STATUSES:
            now = time.monotonic()
            self._last_jam_event_time = now
            if (
                self.lock_status not in MANUAL_INTERVENTION_STATUSES
                or self._operation_in_flight
            ):
                # Arm on the transition, or on any report during our command;
                # re-arming on repeats would poll a demand-connected lock forever.
                _LOGGER.debug(
                    "%s: Holding %s on display for %s seconds",
                    self.name,
                    incoming,
                    JAMMED_HOLD_TIME,
                )
                self._jammed_hold_deadline = now + JAMMED_HOLD_TIME
                self._schedule_jam_hold_timer(JAMMED_HOLD_TIME)
            return incoming
        if self._operation_window_open:
            # The operation applies its own outcome, so a reading inside its
            # window is not shown ahead of it.
            _LOGGER.debug(
                "%s: Operation window open, not accepting lock status %s",
                self.name,
                incoming,
            )
            return None
        if self._attention_holds_display(incoming, self._jam_hold_live()):
            return None
        return incoming

    # Only called from _run_lock_operation, which holds the operation lock.
    @_retry_lock_operation
    async def _execute_lock_operation(self, operation: _LockOperation) -> None:
        """Execute a lock operation."""
        self._raise_if_stopped("Lock operation")
        op_attr = operation.op_attr
        _LOGGER.debug("%s: Starting %s", self.name, op_attr)
        try:
            lock = await self._ensure_connected()
            self._raise_if_stopped("Lock operation")
            self._command_may_have_reached_lock = True
            self._end_a_retry_under_precedence(self._operation_failure)
            self._cancel_future_update()
            # Opened before the write: a status handled while the write is
            # awaited cannot be placed before or after the lock took the command.
            self._operation_window_open = True
            await getattr(lock, op_attr)(
                write_success_callback=functools.partial(
                    self._operation_write_success, operation
                ),
                result_callback=functools.partial(self._operation_result, operation),
            )
        except OperationFailedError:
            # The lock answered, so the exit moves the timers as a success does;
            # its JAMMED is already on display.
            self._complete_operation(time.monotonic())
            raise
        except Exception as ex:
            self._operation_failure = ex
            # Closed so a status the lock reports before the retry is admitted.
            self._close_operation_window()
            _LOGGER.debug(
                "%s: Failed to execute lock operation due to %s",
                self.name,
                _exc_cause(ex),
            )
            raise
        _LOGGER.debug("%s: Finished %s", self.name, op_attr)
        self._complete_operation(time.monotonic())

    async def get_keycode(self, slot: int) -> str | None:
        """Read the PIN in a keypad slot; None if the slot is empty."""
        validate_keycode_slot(slot)
        return await self._run_on_lock(
            "get_keycode", lambda lock: lock.get_keycode(slot)
        )

    async def set_keycode(self, slot: int, pin: str) -> None:
        """Program a PIN into a keypad slot.

        The slot is cleared first, so any failure after the Clear can leave it empty.
        """
        validate_keycode_slot(slot)
        encode_keycode_pin(pin)
        await self._run_on_lock("set_keycode", lambda lock: lock.set_keycode(slot, pin))

    async def clear_keycode(self, slot: int) -> None:
        """Clear a keypad slot."""
        validate_keycode_slot(slot)
        await self._run_on_lock("clear_keycode", lambda lock: lock.clear_keycode(slot))

    async def get_status(self, status_type: int) -> StatusReply:
        """Send a status poll for one status type and return its value and times."""
        validate_status_type(status_type)
        return await self._run_on_lock(
            f"get_status 0x{status_type:02X}",
            lambda lock: lock.get_status(status_type),
        )

    async def get_parameter(self, parameter: int) -> int:
        """Read one parameter from the lock and return the value it reports."""
        validate_parameter_id(parameter)
        return await self._run_on_lock(
            f"get_parameter 0x{parameter:02X}",
            lambda lock: lock.get_parameter(parameter),
        )

    async def set_parameter(self, parameter: int, value: int) -> int:
        """Write one parameter and return the value field of the lock's reply."""
        validate_parameter_id(parameter)
        validate_parameter_value(value)
        return await self._run_on_lock(
            f"set_parameter 0x{parameter:02X}",
            lambda lock: lock.set_parameter(parameter, value),
        )

    async def sync_rtc(self, *, offset: float = 0.0) -> RtcWrite:
        """Set the lock's clock to the host's time plus offset seconds."""
        validate_rtc_offset(offset)
        return await self._run_on_lock(
            "sync_rtc", lambda lock: lock.sync_rtc(offset=offset)
        )

    async def set_rtc(self, timestamp: int) -> RtcWrite:
        """Set the lock's clock to timestamp, in seconds since 1970 UTC, as given."""
        validate_rtc_timestamp(timestamp)
        return await self._run_on_lock("set_rtc", lambda lock: lock.set_rtc(timestamp))

    async def set_timezone_info(self, payload: bytes) -> bytes:
        """Send the lock's time zone and return the lock's reply.

        payload is bytes 4 to 15 of the TimeZone_Info frame, passed through.
        """
        validate_timezone_info(payload)
        return await self._run_on_lock(
            "set_timezone_info", lambda lock: lock.set_timezone_info(payload)
        )

    async def clear_log(self) -> None:
        """Discard every unread record in the lock's activity log."""
        await self._run_on_lock("clear_log", lambda lock: lock.clear_log())

    async def get_unity_parameter(self, parameter: int) -> int:
        """Read one Unity parameter from the lock and return the value it reports.

        Raises UnityParameterError when the lock reports an error for the parameter.
        """
        validate_parameter_id(parameter)
        return await self._run_on_lock(
            f"get_unity_parameter 0x{parameter:02X}",
            lambda lock: lock.get_unity_parameter(parameter),
        )

    async def set_unity_parameter(self, parameter: int, value: int) -> int:
        """Write one Unity parameter and return the value in the lock's reply.

        Raises UnityParameterError when the lock reports an error for the parameter.
        """
        validate_parameter_id(parameter)
        validate_unity_parameter_value(value)
        return await self._run_on_lock(
            f"set_unity_parameter 0x{parameter:02X}",
            lambda lock: lock.set_unity_parameter(parameter, value),
        )

    @operation_lock
    async def _run_on_lock(
        self, name: str, operation: Callable[[Lock], Awaitable[_T]]
    ) -> _T:
        """Run a command that moves no motor; a failure is logged once at debug."""
        self._command_may_have_reached_lock = False
        try:
            try:
                outcome = await self._attempt_on_lock(name, operation)
            except DisconnectedError as err:
                if self._running:
                    raise
                raise self._stopped_error(name) from err
            if isinstance(outcome, TimeoutError):
                raise TimeoutError(  # noqa: TRY301
                    f"{self.name}: lock did not answer {name}"
                ) from outcome
        except Exception as err:
            detail = f": {err}" if str(err) else ""
            _LOGGER.debug(
                "%s: %s failed: %s%s", self.name, name, type(err).__name__, detail
            )
            raise
        return outcome

    @retry_bluetooth_connection_error
    async def _attempt_on_lock(
        self, name: str, operation: Callable[[Lock], Awaitable[_T]]
    ) -> _T | TimeoutError:
        """Run one attempt; a TimeoutError from the command's wait is returned."""
        # Not reconnected to resend after a stop.
        self._raise_if_stopped(name)
        lock = await self._ensure_connected()
        self._raise_if_stopped(name)
        self._command_may_have_reached_lock = True
        try:
            result = await operation(lock)
        except TimeoutError as err:
            # Raised, it would make the retry decorator reconnect and resend.
            return err
        self._record_auth_success()
        self._complete_operation(time.monotonic())
        return result

    def _raise_if_stopped(self, name: str) -> None:
        """Raise the stopped error for name when the PushLock is not running."""
        if not self._running:
            raise self._stopped_error(name)

    def _stopped_error(self, name: str) -> NotRunningError | ResultUnknownError:
        """Return the error for a call stopped before or during name."""
        if not self._command_may_have_reached_lock:
            return NotRunningError(
                f"{self.name}: {name} not possible because not running"
            )
        return ResultUnknownError(
            f"{self.name}: stopped during {name}; its result is unknown"
        )

    def _complete_operation(self, now: float) -> None:
        """Mark an operation as complete and reset timers."""
        self._last_operation_complete_time = now
        self._clear_reconnect_backoff()
        self._reset_disconnect_timer()
        self._reschedule_next_keep_alive()

    def _state_callback(self, states: Iterable[LockStateValue]) -> None:
        """Handle state change."""
        self._reset_disconnect_timer()
        self._update_any_state(states)

    def _get_current_state(self) -> LockState:
        """Get the current state of the lock."""
        return self._lock_state or LockState(
            self.lock_status,
            self.door_status,
            self.battery,
            self.auth,
            self.secure_status,
        )

    def _stage_display(
        self, lock_state: LockState, display: _Display, changes: dict[str, Any]
    ) -> None:
        """Stage the lock pair of display into changes and record whether it settled."""
        if display.settled:
            self._seen_this_session.add(LockStatus)
        else:
            # An unsettled display must not suppress the follow-up poll.
            self._seen_this_session.discard(LockStatus)
        if lock_state.lock != display.lock:
            changes["lock"] = display.lock
            if display.settled:
                self._last_settled_lock_change_time = time.monotonic()
                self._activity_drain_window_end = (
                    self._last_settled_lock_change_time + ACTIVITY_DRAIN_WINDOW
                )
                self._owe_activity_drain()
        if lock_state.secure != display.secure:
            changes["secure"] = display.secure

    def _display(self, display: _Display) -> None:
        """Put an operation's display up; it is not a report, so no admission."""
        _LOGGER.debug("%s: Displaying %s", self.name, display)
        lock_state = self._get_current_state()
        changes: dict[str, Any] = {}
        self._stage_display(lock_state, display, changes)
        self._apply_changes(lock_state, changes)

    def _update_any_state(self, states: Iterable[LockStateValue | AuthState]) -> None:
        """Apply states the lock reported to the display."""
        _LOGGER.debug("%s: State changed: %s", self.name, states)
        lock_state = self._get_current_state()
        changes: dict[str, Any] = {}
        for state in states:
            if isinstance(state, BatteryState) and state.voltage <= 3.0:
                # A refused reading must not suppress the next battery poll,
                # which waits out the cooldown while battery_reporting is True.
                self._seen_this_session.discard(BatteryState)
                self._earliest_battery_attempt_time = (
                    time.monotonic() + BATTERY_TIMEOUT_COOLDOWN
                )
                _LOGGER.warning(
                    "%s: Battery voltage is impossible: %s",
                    self.name,
                    state.voltage,
                )
                continue
            self._seen_this_session.add(type(state))
            if isinstance(state, AuthState):
                if lock_state.auth != state:
                    changes["auth"] = state
            elif isinstance(state, LockStatus):
                # Every reported lock status, repeats included, is admitted here.
                admitted = self._admit_lock_status(state)
                if admitted is None:
                    # A refused reading must not suppress the follow-up poll.
                    self._seen_this_session.discard(LockStatus)
                    continue
                if admitted in SETUP_CONDITION_STATUSES and lock_state.lock != admitted:
                    _LOGGER.warning(
                        "%s: Lock reports %s, a setup condition that ends "
                        "at the lock by hand",
                        self.name,
                        admitted,
                    )
                self._stage_display(
                    lock_state, _project_lock_status(admitted, lock_state), changes
                )
            elif isinstance(state, DoorStatus):
                if lock_state.door != state:
                    changes["door"] = state
                    self._owe_activity_drain()
            elif isinstance(state, BatteryState):
                if lock_state.battery != state:
                    changes["battery"] = state
            else:
                raise ValueError(f"Unexpected state type: {state}")
        self._apply_changes(lock_state, changes)

    def _publish_unread_event_count(self, count: int) -> None:
        """Publish an unread count Lock.unread_event_count() returned, if it changed."""
        lock_state = self._get_current_state()
        if lock_state.unread_event_count != count:
            self._apply_changes(lock_state, {"unread_event_count": count})

    def _apply_changes(self, lock_state: LockState, changes: dict[str, Any]) -> None:
        """Publish lock_state with changes applied, if any."""
        if not changes:
            return
        self._callback_state(replace(lock_state, **changes))

    def _record_auth_success(self) -> None:
        """Clear the auth failure count and publish AuthState(successful=True)."""
        _AUTH_FAILURE_HISTORY.auth_success(self.address)
        self._update_any_state([AuthState(successful=True)])

    async def update(self) -> None:
        """Request that status be updated."""
        _LOGGER.debug("%s: Starting manual update", self.name)
        self._schedule_future_update_with_debounce(
            0 if self.is_connected else MANUAL_UPDATE_COALESCE_SECONDS
        )

    async def validate(self) -> None:
        """Validate the lock credentials by running an update."""
        _LOGGER.debug("%s: Starting validate", self.name)
        await self._wait_for_teardowns()
        try:
            await self._update()
        finally:
            if not self._running:
                self._cancel_disconnect_timer()
                await self._execute_disconnect_logging_errors()
        self._clear_reconnect_backoff()
        _LOGGER.debug("%s: Finished validate", self.name)

    async def _poll_battery(self, lock: Lock, *, force: bool = False) -> bool:
        """Poll battery if needed: periodic refresh, cooldown, errors.

        Battery state requires a poll of the lock to update. In always_connected mode
        _seen_this_session never clears, so once the refresh deadline passes
        BatteryState is evicted to force a re-poll -- but only after the cooldown gate.
        force asks even when the reading is current.

        Returns True only when the lock answered.
        """
        assert self._lock_info is not None  # nosec
        if not self.battery_reporting:
            if self._battery_reporting is None:
                _LOGGER.debug(
                    "%s: Needs battery workaround model %s",
                    self.name,
                    self._lock_info.model,
                )
            return False

        now = time.monotonic()
        # Skip while in cooldown, after a read the lock did not answer or a
        # reading that was thrown away.
        if now < self._earliest_battery_attempt_time:
            _LOGGER.debug(
                "%s: Skipping battery request; not asking again for %d seconds",
                self.name,
                self._earliest_battery_attempt_time - now,
            )
            return False

        # Periodic refresh: evict BatteryState once its deadline has passed.
        if (
            self._always_connected
            and BatteryState in self._seen_this_session
            and now > self._next_battery_refresh_time
        ):
            self._seen_this_session.discard(BatteryState)
        if not force and BatteryState in self._seen_this_session:
            return False

        try:
            await lock.battery()
            self._record_auth_success()
            self._next_battery_refresh_time = now + BATTERY_REFRESH_INTERVAL
        except TimeoutError:
            # The hold is for a request the lock received and did not answer, and a
            # write that did not return ends the link, so its timeout is raised.
            if _session_write_failed(lock):
                raise
            _LOGGER.info(
                "%s: Battery request timed out; not asking again for %d seconds",
                self.name,
                BATTERY_TIMEOUT_COOLDOWN,
            )
            self._earliest_battery_attempt_time = now + BATTERY_TIMEOUT_COOLDOWN
            return False
        except BleakError as err:
            _LOGGER.debug(
                "%s: Battery request failed (%s)",
                self.name,
                _exc_cause(err),
            )
            return False

        return True

    async def _probe_lock_info(self, lock: Lock) -> LockInfo:
        """Probe the lock for info, falling back to defaults on failure."""
        try:
            lock_info = await lock.lock_info()
        except (TimeoutError, BleakError) as err:
            _LOGGER.warning(
                "%s: Failed to probe lock info (%s), continuing with defaults",
                self.name,
                _exc_cause(err),
            )
            lock_info = LockInfo(
                manufacturer="Unknown",
                model="",
                serial=self.address,
                firmware="Unknown",
            )
        _LOGGER.debug("Obtained lock info: %s", lock_info)
        return lock_info

    def _door_sense_resolved(self) -> bool:
        """Return whether the lock is treated as having a door sensor.

        False for a model in NO_DOOR_SENSE_MODELS whatever the option says;
        otherwise the door_sense option when set, else LockInfo.door_sense, or
        False before the lock info is read.
        """
        info = self._lock_info
        # LockInfo.door_sense is False for a listed model and for an empty model
        # string; only a listed model wins over the option.
        if info is not None and info.model and not info.door_sense:
            return False
        if self._door_sense_override is not None:
            return self._door_sense_override
        return bool(info and info.door_sense)

    async def _poll_door_status(self, lock: Lock, *, force: bool = False) -> bool:
        """Request the door status if needed; return True only if the lock answered.

        force asks even when the reading is current or the combined poll is in use.
        """
        if not self._door_sense_resolved():
            return False
        if not force and (
            DoorStatus in self._seen_this_session or self._combined_status_poll_in_use()
        ):
            return False
        now = time.monotonic()
        if now < self._earliest_door_status_attempt_time:
            _LOGGER.debug(
                "%s: Skipping door status request; not asking again for %d seconds",
                self.name,
                self._earliest_door_status_attempt_time - now,
            )
            return False
        try:
            await lock.door_status()
        except TimeoutError:
            # The hold is for a request the lock received and did not answer, and a
            # write that did not return ends the link, so its timeout is raised.
            if _session_write_failed(lock):
                raise
            _LOGGER.info(
                "%s: Door status request timed out; not asking again for %d seconds",
                self.name,
                DOOR_STATUS_TIMEOUT_COOLDOWN,
            )
            self._earliest_door_status_attempt_time = now + DOOR_STATUS_TIMEOUT_COOLDOWN
            return False
        self._record_auth_success()
        return True

    def _activity_log_poll_failed(self, reason: str, now: float) -> None:
        """Count a failed unread count poll and set the time of the next one.

        Below the threshold the next poll is one interval away; at it the poll
        stands down for ACTIVITY_LOG_POLL_FAILURE_BACKOFF.
        """
        self._activity_log_poll_failures += 1
        if self._activity_log_poll_failures < ACTIVITY_LOG_POLL_FAILURE_THRESHOLD:
            _LOGGER.debug(
                "%s: Unread count request %s, %d in a row",
                self.name,
                reason,
                self._activity_log_poll_failures,
            )
            self._next_activity_log_poll_time = now + ACTIVITY_LOG_POLL_INTERVAL
            return
        _LOGGER.warning(
            "%s: Unread count request %s, %d in a row; not asking again for %d seconds",
            self.name,
            reason,
            self._activity_log_poll_failures,
            ACTIVITY_LOG_POLL_FAILURE_BACKOFF,
        )
        self._next_activity_log_poll_time = now + ACTIVITY_LOG_POLL_FAILURE_BACKOFF

    async def _poll_activity_log_depth(self, lock: Lock) -> bool:
        """Poll the unread count when activity_count is True and the interval passed.

        Returns True only when the lock answered with a count. A timeout after a
        write that returned counts a failure; a rejected reply frame counts one and
        is raised. Any other retryable error, and a timeout after a write that did
        not return, move the deadline and are raised uncounted. The poll waits for
        a cycle that completed while the watcher was running.
        """
        if (
            not self._activity_count
            or not self._running
            or not self._first_running_cycle_complete
        ):
            return False
        now = time.monotonic()
        if now < self._next_activity_log_poll_time:
            # No line here: it would print on every cycle between polls, and an
            # always-connected lock runs one at each keep-alive.
            return False
        try:
            count = await lock.unread_event_count()
        except RETRYABLE_EXCEPTIONS as err:
            if isinstance(err, ResponseError):
                # The session rejected the reply frame, which is no evidence that
                # the key works.
                self._activity_log_poll_failed(
                    f"had its reply frame rejected ({type(err).__name__})", now
                )
                raise
            if isinstance(err, TimeoutError) and not _session_write_failed(lock):
                self._activity_log_poll_failed("timed out", now)
                return False
            # Not counted, since activity_count is opt-in and a lock whose link fails on
            # this subtype is its consumer's to turn the option off for; the deadline
            # moves so that each such fault costs one reconnect per interval.
            self._next_activity_log_poll_time = now + ACTIVITY_LOG_POLL_INTERVAL
            _LOGGER.debug(
                "%s: Unread count request failed with %s",
                self.name,
                type(err).__name__,
            )
            raise
        self._record_auth_success()
        self._activity_log_poll_failures = 0
        self._next_activity_log_poll_time = now + ACTIVITY_LOG_POLL_INTERVAL
        self._publish_unread_event_count(count)
        return True

    def _combined_status_poll_in_use(self) -> bool:
        """Return whether the status poll asks for the door status as well."""
        return (
            self._running
            and self._door_sense_override is True
            and self._door_sense_resolved()
            and time.monotonic() >= self._earliest_combined_status_poll_time
        )

    def _count_unanswered_combined_status_poll(self) -> None:
        """Count an unanswered combined poll; at the threshold, stand it down."""
        self._unanswered_combined_status_polls += 1
        _LOGGER.debug(
            "%s: Combined status poll unanswered, %d in a row",
            self.name,
            self._unanswered_combined_status_polls,
        )
        if (
            self._unanswered_combined_status_polls
            < COMBINED_STATUS_POLL_FAILURE_THRESHOLD
        ):
            return
        # A door reading from before the stand-down must not hold the
        # standalone door request off for the rest of the connection.
        self._seen_this_session.discard(DoorStatus)
        self._earliest_combined_status_poll_time = (
            time.monotonic() + COMBINED_STATUS_POLL_FAILURE_BACKOFF
        )
        _LOGGER.warning(
            "%s: The lock has not answered the combined lock and door status "
            "poll %d times; polling the lock status alone for %d seconds and "
            "the door status on its own request",
            self.name,
            self._unanswered_combined_status_polls,
            COMBINED_STATUS_POLL_FAILURE_BACKOFF,
        )

    async def _poll_status(self, lock: Lock) -> None:
        """Poll the lock status, and the door too while the combined poll is in use."""
        if not self._combined_status_poll_in_use():
            await lock.lock_status()
            self._record_auth_success()
            return
        link_was_up = lock.is_connected and not _session_write_failed(lock)
        try:
            await lock.lock_and_door_status()
        except TimeoutError:
            if _session_write_failed(lock):
                # A write that does not return ends the link, so the poll counts as
                # a drop, with no lock-only poll.
                self._count_unanswered_combined_status_poll()
                raise
            # A lock that answers neither poll has shown nothing about the subtype,
            # so this combined poll is counted only after the lock-only poll answers.
            await lock.lock_status()
            self._record_auth_success()
            self._count_unanswered_combined_status_poll()
        except RETRYABLE_EXCEPTIONS as err:
            # TimeoutError is a member of RETRYABLE_EXCEPTIONS, so its clause
            # stays above this one or the fallback above is never reached.
            _LOGGER.debug(
                "%s: Combined status poll failed with %s",
                self.name,
                type(err).__name__,
            )
            # A poll on a link already down, or one the session refuses after a
            # failed write, says nothing about the combined subtype.
            if link_was_up and (
                isinstance(err, DisconnectedError) or is_disconnected_error(err)
            ):
                self._count_unanswered_combined_status_poll()
            raise
        else:
            self._unanswered_combined_status_polls = 0
            self._record_auth_success()

    @operation_lock
    async def _update(self) -> None:
        """Run one update cycle under the operation lock."""
        await self._locked_update()

    @retry_bluetooth_connection_error
    async def _locked_update(self) -> None:
        """Update the lock state.

        Returns nothing. Every value this cycle asks for is applied as the
        lock's answering frame arrives, so a returned state would be a second
        reading, taken later than the one the callback already delivered. A
        caller takes the state from the callback or from the properties.
        """
        has_lock_info = self._lock_info is not None

        _LOGGER.debug(
            "%s: Starting update (has_lock_info: %s)", self.name, has_lock_info
        )
        lock = await self._ensure_connected()
        # A drain that failed while the link stayed up is still owed; this is its retry.
        self._start_activity_drain()
        if not self._lock_info:
            self._lock_info = await self._probe_lock_info(lock)

        # The reads below are issued here, and _update_any_state processes each
        # answer, so the returned values are not used.
        # Asking for battery first seems to reduce the chance of the lock
        # getting into a bad state.
        made_request = await self._poll_battery(lock)

        if await self._poll_door_status(lock):
            made_request = True

        # Only ask for the lock status if we haven't seen
        # it this session since notify callbacks will happen
        # if it changes and the extra polling can cause the lock
        # to get into a bad state.
        #
        # However, we always want to poll lock
        # state to keep the connection alive if we are always connected.
        #
        # A post-operation poll asks regardless; the seen reading may be stale.
        #
        # While the combined subtype is in use the poll fetches the door status
        # as well, so a door status not seen this session is a reason to send it
        # too (see _poll_status).
        if (
            self._force_lock_status_poll
            or LockStatus not in self._seen_this_session
            or (
                DoorStatus not in self._seen_this_session
                and self._combined_status_poll_in_use()
            )
            or (not made_request and self._always_connected)
        ):
            made_request = True
            await self._poll_status(lock)
            # Cleared only once a poll answered, so a failed poll retries.
            self._force_lock_status_poll = False

        _LOGGER.debug("%s: Finished update", self.name)

        current = self._get_current_state()
        # Notify consumers that the update is complete, even if nothing changed.
        self._callback_state(current)

        if not has_lock_info:
            # On first update free up the connection once it is idle
            # so we can bring other locks online if
            # the bluetooth adapter is out of connections
            # slots. We reset the timer to a low number
            # so that if another update request is pending
            # we do not disconnect until it completes.
            self._next_disconnect_delay = FIRST_CONNECTION_DISCONNECT_TIME
            self._reset_disconnect_timer()

        if self._always_connected and made_request:
            await self._set_slow_connection_params(lock)

        if made_request:
            self._last_operation_complete_time = time.monotonic()
            self._reschedule_next_keep_alive()

        # After the cycle is published and stamped, so only a count the lock
        # answered moves the stamp and a silent wait cannot push the keep-alive
        # past the lock's idle window.
        if await self._poll_activity_log_depth(lock):
            self._last_operation_complete_time = time.monotonic()
            self._reschedule_next_keep_alive()

        if self._running:
            self._first_running_cycle_complete = True

    def _activity_drain_due(self) -> bool:
        """True when a registered consumer is owed a drain and no backoff holds it."""
        return bool(
            self._activity_callbacks
            and self._activity_drain_pending
            and time.monotonic() >= self._earliest_activity_drain_time
        )

    def _activity_drain_window_open(self, started: float) -> bool:
        """True for a read started before the drain window's end."""
        return started < self._activity_drain_window_end

    def _owe_activity_drain(self) -> None:
        """Mark the activity log for a drain and start the drain task if one is due."""
        self._activity_drain_pending = True
        self._start_activity_drain()

    def _start_activity_drain(self) -> None:
        """Start the drain task when a drain is due on a link that is up."""
        task = self._activity_drain_task
        if (
            not self._running
            or not self.is_connected
            or not self._activity_drain_due()
            or (task is not None and not task.done())
        ):
            return
        self._activity_drain_task = self._logged_task(self._drain_activity_while_due())

    async def _drain_activity_while_due(self) -> None:
        """Run drains while one is due; a failed drain ends the task."""
        while self._activity_drain_due():
            if not await self._drain_activity():
                return

    async def _read_for_activity_drain(
        self, read: Callable[[Lock], Awaitable[_T]]
    ) -> tuple[_T, float] | None:
        """Run read on the link under the operation lock, never connecting."""
        # This yield lets a task created in the loop turn in which the last reply
        # arrived ask for the operation lock before the drain does.
        await asyncio.sleep(0)
        async with self._operation_lock:
            if not self._activity_callbacks:
                return None
            try:
                if (lock := self._client) is None:
                    raise DisconnectedError("Lock is not connected")  # noqa: TRY301
                started = time.monotonic()
                self._activity_drain_read_holds_lock = True
                result = await read(lock)
            except DisconnectedError as err:
                # A dropped link is no drain failure; the next connection drains.
                _LOGGER.debug("%s: Activity log drain ended: %s", self.name, err)
                raise _ActivityDrainReadError from err
            except (TimeoutError, *RETRYABLE_EXCEPTIONS) as err:
                self._note_activity_drain_failure(err)
                raise _ActivityDrainReadError from err
            finally:
                self._activity_drain_read_holds_lock = False
            self._complete_operation(time.monotonic())
        return result, started

    async def _drain_activity(self) -> bool:
        """Read the activity log to its end and deliver every record to every callback.

        Returns False when a read fails or the log does not end within the read budget.
        """

        async def clear_pending_and_read(lock: Lock) -> int | bytes:
            # Under the lock: a change staged while another task held it is
            # covered, and a backlog armed while this drain waited is counted.
            self._activity_drain_pending = False
            if self._backlog_remaining is not None:
                return await lock.get_log()
            first = await lock.unread_event_count()
            if self._activity_count:
                self._publish_unread_event_count(first)
            if first < UNREAD_COUNT_LIMIT:
                return _drainable_count(first)
            await lock.clear_log()
            count = await lock.unread_event_count()
            if self._activity_count:
                self._publish_unread_event_count(count)
            _drainable_count(count)
            _LOGGER.warning(
                "%s: Activity log unread count %d is too large to read, so those"
                " records are not read; the lock answered ClearLog and reports %d",
                self.name,
                first,
                count,
            )
            return count

        ended = False
        try:
            read = await self._read_for_activity_drain(clear_pending_and_read)
            if read is None:
                ended = True
                return True
            first, started = read
            if isinstance(first, int):
                _LOGGER.info("%s: Activity log unread count: %d", self.name, first)
                self._backlog_remaining = first
                ended = await self._deliver_activity_log(
                    await self._read_for_activity_drain(_get_log),
                    first + ACTIVITY_DRAIN_MARGIN,
                )
            else:
                ended = await self._deliver_activity_log(
                    (first, started), ACTIVITY_DRAIN_MARGIN
                )
        except _ActivityDrainReadError:
            return False
        finally:
            if not ended:
                self._activity_drain_pending = True
        if ended:
            self._activity_drain_failures = 0
        return ended

    async def _deliver_activity_log(
        self, read: tuple[bytes, float] | None, budget: int
    ) -> bool:
        """Decode and deliver read and each GetLog reply after it until the drain ends.

        A GetLogError whose dirty bit is clear ends the drain when its read started
        after the drain window's end, and otherwise resets budget to
        ACTIVITY_DRAIN_MARGIN. Returns False, after a backoff and a warning, when
        budget replies in a row hold no GetLogError whose dirty bit is clear.
        """
        replies = 0
        while read is not None:
            reply, started = read
            replies += 1
            record = parse_log_event_packet(reply, self.brand)
            end = False
            if isinstance(record, GetLogError):
                # A set dirty bit means a record write raced this read: read on.
                end = not record.dirty_bit
                backlog = False
                if end:
                    self._backlog_remaining = 0
            else:
                self._activity_drain_window_end = NEVER_TIME
                # None means a backlog was armed mid-read; this record is in it.
                backlog = self._backlog_remaining != 0
                if self._backlog_remaining:
                    self._backlog_remaining -= 1
            self._log_activity_capture(record, backlog)
            # The drain holds the operation lock only for each read, so a callback that
            # does not return blocks this drain and every later one but no command or
            # update cycle.
            for callback in tuple(self._activity_callbacks):
                if callback not in self._activity_callbacks:
                    continue
                warning = self.loop.call_later(
                    LOG_RECORD_CALLBACK_WARNING_TIME,
                    _LOGGER.warning,
                    "%s: A log record callback %s has not returned within %s seconds"
                    " (log_type 0x%02X)",
                    self.name,
                    getattr(callback, "__qualname__", None) or repr(callback),
                    LOG_RECORD_CALLBACK_WARNING_TIME,
                    record.log_type,
                )
                try:
                    await callback(record, backlog)
                except Exception:  # pylint: disable=broad-except
                    _LOGGER.warning(
                        "%s: Unexpected error in a log record callback"
                        " (log_type 0x%02X)",
                        self.name,
                        record.log_type,
                        exc_info=True,
                    )
                finally:
                    warning.cancel()
            if end:
                if not self._activity_drain_window_open(started):
                    return True
                budget, replies = ACTIVITY_DRAIN_MARGIN, 0
            elif replies == budget:
                self._back_off_activity_drain()
                _LOGGER.warning(
                    "%s: Activity log end not reached within %d reads; "
                    "not trying again for %d seconds",
                    self.name,
                    budget,
                    ACTIVITY_DRAIN_FAILURE_BACKOFF,
                )
                return False
            # The next drain reads a new backlog's unread count before any GetLog.
            if self._backlog_remaining is None:
                return True
            # The session's cooldown paces each GetLog, so the drain adds no wait of
            # its own.
            read = await self._read_for_activity_drain(_get_log)
        return True

    def _note_activity_drain_failure(self, err: Exception) -> None:
        """Count a failed drain; after enough in a row, leave the log alone a while."""
        self._activity_drain_failures += 1
        if self._activity_drain_failures < ACTIVITY_DRAIN_FAILURE_THRESHOLD:
            _LOGGER.debug(
                "%s: Reading lock activity failed (%s), will retry.",
                self.name,
                _exc_cause(err),
            )
            return
        self._back_off_activity_drain()
        _LOGGER.warning(
            "%s: Reading lock activity keeps failing (%s); "
            "not trying again for %d seconds",
            self.name,
            _exc_cause(err),
            ACTIVITY_DRAIN_FAILURE_BACKOFF,
            exc_info=err,
        )

    def _back_off_activity_drain(self) -> None:
        """Leave the activity log alone for ACTIVITY_DRAIN_FAILURE_BACKOFF seconds."""
        self._activity_drain_failures = 0
        self._earliest_activity_drain_time = (
            time.monotonic() + ACTIVITY_DRAIN_FAILURE_BACKOFF
        )

    def _log_activity_capture(self, record: LogRecord, backlog: bool) -> None:
        """Pass record to activity_capture.log_record with the lock's status."""
        since_change = None
        if self._last_settled_lock_change_time != NEVER_TIME:
            since_change = time.monotonic() - self._last_settled_lock_change_time
        activity_capture.log_record(
            self.address,
            self.name,
            record.raw,
            backlog,
            since_change,
            self.lock_status,
            self.door_status,
        )

    async def _set_slow_connection_params(self, lock: Lock) -> None:
        """Set slow BLE connection parameters to conserve battery."""
        if self._slow_params_set:
            return
        client = lock.client
        if client is None:
            return
        try:
            await client.set_connection_params(
                SLOW_MIN_INTERVAL, SLOW_MAX_INTERVAL, SLOW_LATENCY, SLOW_TIMEOUT
            )
        except Exception:  # pylint: disable=broad-except
            _LOGGER.debug(
                "%s: Failed to set connection parameters", self.name, exc_info=True
            )
        else:
            self._slow_params_set = True
            _LOGGER.debug("%s: Requested slow connection parameters", self.name)

    def _callback_state(self, lock_state: LockState) -> None:
        """Call the callbacks."""
        self._lock_state = lock_state
        _LOGGER.debug(
            "%s: New state: %s %s %s",
            self.name,
            self._lock_state,
            self._lock_info,
            self.connection_info,
        )
        if not self._callbacks:
            return
        connection_info = self.connection_info
        if self._lock_info is None or connection_info is None:
            # Kept until both are known; the debug line above shows which is not.
            return
        for callback in self._callbacks:
            try:
                callback(lock_state, self._lock_info, connection_info)
            except Exception:  # pylint: disable=broad-except
                _LOGGER.exception("%s: Error calling callback", self.name)

    def update_advertisement(
        self, ble_device: BLEDevice, ad: AdvertisementData
    ) -> None:
        """Update the advertisement."""
        adv_debug_enabled = _ADV_LOGGER.isEnabledFor(logging.DEBUG)
        if self._local_name_is_unique and self._local_name == ad.local_name:
            if adv_debug_enabled:
                _ADV_LOGGER.debug(
                    "%s: Accepting new advertisement since local_name %s matches: %s",
                    self.name,
                    ad.local_name,
                    ad,
                )
        elif self.address and self.address == ble_device.address:
            if adv_debug_enabled:
                _ADV_LOGGER.debug(
                    "%s: Accepting new advertisement since address %s matches: %s",
                    self.name,
                    self.address,
                    ad,
                )
        else:
            return
        self.set_ble_device(ble_device)
        self.set_advertisement_data(ad)
        next_update = 0.0
        mfr_data = ad.manufacturer_data
        # An empty payload is skipped rather than indexed: the advertisement is
        # radio input and its length is not ours to assume. Each refusal is
        # logged at debug — not INFO like the notify gate — because
        # advertisements repeat every few seconds, so a chronic condition
        # would flood any stronger level; debug keeps it diagnosable.
        if apple_data := mfr_data.get(APPLE_MFR_ID):
            first_byte = apple_data[0]
            if first_byte == HAP_FIRST_BYTE:
                if (hk_state := get_homekit_state_num(apple_data)) is None:
                    _LOGGER.debug(
                        "%s: %d-byte HomeKit advertisement ends before its"
                        " state record; skipped",
                        self.name,
                        len(apple_data),
                    )
                else:
                    # Sometimes the yale data is glued on to the end of the
                    # HomeKit data but in that case it seems wrong so we
                    # don't process it
                    #
                    # if len(mfr_data[APPLE_MFR_ID]) > 20
                    #     and YALE_MFR_ID not in mfr_data:
                    # mfr_data[YALE_MFR_ID] = mfr_data[APPLE_MFR_ID][20:]
                    if self._last_hk_state == -1:
                        # We haven't seen a HomeKit state yet so we schedule
                        # an update
                        next_update = FIRST_UPDATE_COALESCE_SECONDS
                    elif hk_state != self._last_hk_state:
                        next_update = HK_UPDATE_COALESCE_SECONDS
                    self._last_hk_state = hk_state
            elif first_byte == HAP_ENCRYPTED_FIRST_BYTE:
                # Encrypted data, we don't know how to decrypt it
                # but we know its a state change so we schedule an update
                next_update = HK_UPDATE_COALESCE_SECONDS
        elif APPLE_MFR_ID in mfr_data:
            _LOGGER.debug("%s: Empty HomeKit advertisement payload; skipped", self.name)
        # YALE_MFR_ID advertisements come in two formats, and a payload under
        # ASSA_ABLOY_MFR_ID is read the same way:
        # - 1-byte: lock state toggle (0/1), used for change detection
        # - 18-byte: 2 header bytes + the lock's 16-byte cloud ID (the
        #   identifier used by the Yale/ASSA ABLOY cloud API), e.g.
        #   b'\x00\x00\x80\x15\xd0\x11\xf7\xa5\x43\x1f\x85\xd7\xff\x23\x5f\x1e\x75\x46'
        # Only track byte[0] from the 1-byte format. The two formats
        # alternate every few seconds; without the length check, the
        # static 0x00 header of the 18-byte format causes repeated
        # connections if it differs from the 1-byte value.
        is_first_advertisement = self._last_adv_value == -1
        yale_mfr_id, yale_data = _select_yale_payload(mfr_data)
        # As above, an empty payload is skipped rather than indexed.
        if yale_data and (len(yale_data) == 1 or is_first_advertisement):
            current_value = yale_data[0]
            if not next_update:
                if is_first_advertisement:
                    # We haven't seen a valid value yet so we schedule an update
                    next_update = FIRST_UPDATE_COALESCE_SECONDS
                elif (
                    current_value in VALID_ADV_VALUES
                    and current_value != self._last_adv_value
                ):
                    next_update = ADV_UPDATE_COALESCE_SECONDS
            self._last_adv_value = current_value
        elif yale_data is not None and not yale_data:
            _LOGGER.debug(
                "%s: Empty Yale advertisement payload under company ID %s; skipped",
                self.name,
                yale_mfr_id,
            )
        if adv_debug_enabled:
            scheduled_update = None
            if self._cancel_deferred_update:
                scheduled_update = (
                    self._cancel_deferred_update.when() - self.loop.time()
                )
            _ADV_LOGGER.debug(
                "%s: State: (current_state: %s) (hk_state: %s) "
                "(adv_value: %s) (next_update: %s) (scheduled_update: %s)",
                self.name,
                self._lock_state,
                self._last_hk_state,
                self._last_adv_value,
                next_update,
                scheduled_update,
            )
        if not next_update:
            return
        if (
            self.is_connected
            and self._next_disconnect_delay != FIRST_CONNECTION_DISCONNECT_TIME
            and (
                self._time_since_last_operation()
                + self._idle_disconnect_delay_pending_update
            )
            < KEEP_ALIVE_TIME
        ):
            # Already connected, state will be pushed, but stay
            # connected a bit longer to make sure we get it unless
            # this is the first connection or deferring the update
            # would keep the connection idle for too long and
            # get us disconnected anyways.
            self._next_disconnect_delay = self._idle_disconnect_delay_pending_update
            self._reset_disconnect_timer()
            return
        self._schedule_future_update_with_debounce(next_update)

    async def start(self) -> Callable[[], None]:
        """Start watching for updates once the address's running teardowns end."""
        await self._wait_for_teardowns()
        _LOGGER.debug("Waiting for advertisement callbacks for %s", self.name)
        if self._running:
            raise RuntimeError("Already running")
        self._running = True
        self._clear_reconnect_backoff()
        self._first_update_future = asyncio.get_running_loop().create_future()
        if device := await get_device(self.address):
            self.set_ble_device(device)
            self._schedule_future_update_with_debounce(ADV_UPDATE_COALESCE_SECONDS)

        return self._cancel

    async def _wait_for_teardowns(self) -> None:
        """Wait for every running teardown of the address to end."""
        if teardowns := _PENDING_TEARDOWNS.pending(self.address):
            _LOGGER.debug(
                "%s: Waiting for the running teardowns of the address", self.name
            )
            await asyncio.wait(teardowns)

    def _cancel(self) -> None:
        self._running = False
        if self._client:
            self._client.mark_stopped()
        if (future := self._first_update_future) is not None and not future.done():
            future.set_exception(
                NotRunningError(f"{self.name}: stopped before the first update")
            )
            # Retrieved so asyncio does not log it as never retrieved when no wait
            # awaits the future.
            future.exception()
        self._cancel_future_update()
        self._cancel_keepalive_timer()
        if self._activity_drain_task is not None:
            self._activity_drain_task.cancel()
        if not self._operation_in_flight:
            # Kept while a command is in flight so a jam reported during it
            # still ends its attempts; the stopped exit resets it instead.
            self._reset_jam_state()
        _PENDING_TEARDOWNS.record(
            self.address,
            self.background_task(self._execute_forced_disconnect("stopping")),
        )

    def background_task(self, fut: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Run fut as a logged background task and return the task."""
        task = self._logged_task(fut)
        self._background_tasks.add(task)
        return task

    def _logged_task(self, coro: Coroutine[Any, Any, _T]) -> asyncio.Task[_T]:
        """Run coro as a task whose unexpected exception is logged."""
        task = asyncio.create_task(coro)
        task.add_done_callback(self._on_background_task_done)
        return task

    def _on_background_task_done(self, task: asyncio.Task[Any]) -> None:
        """Remove finished task and log unexpected exceptions."""
        self._background_tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            _LOGGER.error(
                "%s: Background task failed: %s",
                self.name,
                _exc_cause(exc),
                exc_info=exc,
            )

    async def wait_for_first_update(self, timeout: float) -> None:
        """Wait for the first update."""
        if not self._running:
            raise NotRunningError(
                f"{self.name}: wait_for_first_update not possible because not running"
            )
        if (future := self._first_update_future) is None:
            raise RuntimeError("Already waited for first update")
        try:
            async with asyncio_timeout(timeout) as deadline:
                await future
        except TimeoutError as ex:
            if not deadline.expired():
                raise
            raise NoAdvertisementError(
                "No advertisement received before timeout"
            ) from ex
        finally:
            self._first_update_future = None

    def _hold_update(self) -> None:
        """Hold update cycles off for the stale-state debounce from now."""
        self._earliest_update_time = time.monotonic() + LOCK_STALE_STATE_DEBOUNCE_DELAY

    def _cancel_future_update(self) -> None:
        """Cancel an update."""
        if self._cancel_deferred_update:
            self._cancel_deferred_update.cancel()
            self._cancel_deferred_update = None

    def _schedule_future_update_with_debounce(self, seconds: float) -> None:
        """Schedule an update with a potential debounce."""
        future_update_time = seconds
        if self._cancel_deferred_update:
            time_till_update = self._cancel_deferred_update.when() - self.loop.time()
            if time_till_update < HK_UPDATE_COALESCE_SECONDS:
                future_update_time = HK_UPDATE_COALESCE_SECONDS
                _LOGGER.debug(
                    "%s: Existing update too soon %s, "
                    "rescheduling update for in %s seconds",
                    self.name,
                    time_till_update,
                    future_update_time,
                )
            elif time_till_update < seconds:
                _LOGGER.debug(
                    "%s: Existing update in %s seconds will happen sooner than now",
                    self.name,
                    time_till_update,
                )
                return
            _LOGGER.debug(
                "%s: Rescheduling update for %s", self.name, future_update_time
            )
        self._schedule_future_update(future_update_time)

    def _schedule_future_update(self, future_update_time: float) -> None:
        """Schedule an update in future seconds, never before _earliest_update_time."""
        future_update_time = max(
            future_update_time, self._earliest_update_time - time.monotonic()
        )
        _LOGGER.debug(
            "%s: Scheduling update to happen in %s seconds",
            self.name,
            future_update_time,
        )
        self._cancel_future_update()
        self._cancel_deferred_update = self.loop.call_later(
            future_update_time, self._deferred_update
        )

    def _wait_for_the_floor(self, now: float) -> bool:
        """Return True while the update floor holds; re-arm unless a timer stands."""
        if now >= self._earliest_update_time:
            return False
        if self._cancel_deferred_update is None:
            _LOGGER.debug("%s: Rescheduling update to avoid stale state", self.name)
            self._schedule_future_update(self._earliest_update_time - now)
        return True

    def _deferred_update(self) -> None:
        """Update the lock state."""
        self._cancel_future_update()
        now = time.monotonic()
        if self._update_task and not self._update_task.done():
            _LOGGER.debug(
                "%s: Rescheduling update since one already in progress", self.name
            )
            self._schedule_future_update_with_debounce(UPDATE_IN_PROGRESS_DEFER_SECONDS)
            return
        if self._wait_for_the_floor(now):
            return
        if self._a_command_holds_the_lock():
            _LOGGER.debug(
                "%s: Rescheduling update until the operation lock is released",
                self.name,
            )
            self._schedule_future_update_with_debounce(
                OPERATION_IN_PROGRESS_DEFER_SECONDS
            )
            return
        self._update_task = asyncio.create_task(self._execute_deferred_update())

    def _set_update_state(self, exception: Exception | None) -> None:
        """Resolve _first_update_future with the outcome while it is pending."""
        future = self._first_update_future
        if future is None or future.done():
            return
        if exception:
            future.set_exception(exception)
        else:
            future.set_result(None)

    async def _execute_deferred_update(self) -> None:  # noqa: PLR0915
        """Execute deferred update."""
        _LOGGER.debug("%s: Deferred update starting", self.name)
        if not self._running:
            _LOGGER.debug("%s: Deferred updated ignored because not running", self.name)
            return
        _LOGGER.debug("%s: Starting deferred update", self.name)
        failed = True
        cancelled = False
        yielded = False
        try:
            async with self._operation_lock:
                # Re-check: an operation may have run since the timer fired.
                if self._wait_for_the_floor(time.monotonic()):
                    yielded = True  # No update ran, so there is no outcome to record.
                    return
                await self._locked_update()
            failed = False
            self._set_update_state(None)
        except AuthError as ex:
            self._set_update_state(ex)
            _LOGGER.exception(
                "%s: Auth error: key or slot (key index) is incorrect",
                self.name,
            )
        except asyncio.CancelledError:
            cancelled = True  # this library giving up, not the lock failing
            self._set_update_state(RuntimeError("Update was canceled"))
            _LOGGER.debug("%s: In-progress update canceled", self.name)
            raise
        except TimeoutError as ex:
            self._set_update_state(ex)
            _LOGGER.exception("%s: Timed out updating", self.name)
        except BleakNotFoundError as ex:
            wrapped_bleak_exc = BluetoothError(str(ex))
            wrapped_bleak_exc.__cause__ = ex
            self._set_update_state(wrapped_bleak_exc)
            _LOGGER.debug("%s: not found error updating", self.name, exc_info=True)
        except BleakError as ex:
            wrapped_bleak_exc = BluetoothError(str(ex))
            wrapped_bleak_exc.__cause__ = ex
            self._set_update_state(wrapped_bleak_exc)
            _LOGGER.exception("%s: Bluetooth error updating", self.name)
        except DisconnectedError as ex:
            wrapped_bleak_exc = BluetoothError(str(ex))
            wrapped_bleak_exc.__cause__ = ex
            self._set_update_state(wrapped_bleak_exc)
            _LOGGER.exception("%s: Disconnected while updating", self.name)
        except Exception as ex:  # pylint: disable=broad-except
            wrapped_exc = YaleXSBLEError(str(ex))
            wrapped_exc.__cause__ = ex
            self._set_update_state(wrapped_exc)
            _LOGGER.exception("%s: Unknown error updating", self.name)
        finally:
            if not cancelled and not yielded:
                self._record_update_outcome(failed)
            if not self.is_connected:
                # The disconnect callback stood down while this update ran.
                self._schedule_reconnect()

    def _record_update_outcome(self, failed: bool) -> None:
        """Double the reconnect backoff on a failed update; clear it on success."""
        if not failed:
            self._clear_reconnect_backoff()
            return
        self._reconnect_backoff = min(
            MAX_RECONNECT_BACKOFF_TIME,
            self._reconnect_backoff * 2 or RECONNECT_BACKOFF_TIME,
        )


# The HomeKit state record inside the advertisement payload: acid, the global
# state number, cn, cv, starting at byte 9.
_HAP_STATE_RECORD = struct.Struct("<HHBB")
_HAP_STATE_RECORD_OFFSET = 9


def get_homekit_state_num(data: bytes) -> int | None:
    """Get the homekit state number from the manufacturer data.

    Returns None when the payload ends before the record does: the
    advertisement is radio input and its length is not ours to assume.
    """
    if len(data) < _HAP_STATE_RECORD_OFFSET + _HAP_STATE_RECORD.size:
        return None
    _acid, gsn, _cn, _cv = _HAP_STATE_RECORD.unpack_from(data, _HAP_STATE_RECORD_OFFSET)
    return gsn
