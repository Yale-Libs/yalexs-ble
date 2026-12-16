"""Frames and helpers shared by the lock, push and session tests."""

import asyncio
import gc
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bleak.backends.scanner import AdvertisementData

from yalexs_ble.activity_log import LogRecord
from yalexs_ble.const import (
    RESPONSE_FRAME_LEN,
    BatteryState,
    Commands,
    DoorStatus,
    LockInfo,
    LockState,
    LockStatus,
    StatusType,
)
from yalexs_ble.lock import Lock
from yalexs_ble.push import LogRecordCallback, PushLock
from yalexs_ble.session import Session
from yalexs_ble.util import _simple_checksum


def bb_frame(opcode: int, byte_4: int, value: int) -> bytes:
    """Build a 0xBB frame with the opcode, byte 4, and the value at bytes 8 to 11."""
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04] = byte_4
    frame[0x08:0x0C] = value.to_bytes(4, "little")
    return checksummed(frame)


def checksummed(frame: bytes | bytearray) -> bytes:
    """Return frame with a valid simple checksum in byte 3."""
    frame = bytearray(frame)
    frame[0x03] = 0
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


def unity_frame(opcode: int, parameter: int, value: int, error: int = 0) -> bytes:
    """Build a 0xBB Unity reply with entry 0 set and entries 1 to 3 zero."""
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04:0x07] = bytes((parameter, value, error))
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


def keycode_reply(command: bytes | bytearray, error: int | None = None) -> bytes:
    """Build a 0xBB reply holding a keycode command's bytes 4 to 15.

    A given error replaces byte 15.
    """
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = command[0x01]
    frame[0x04:0x10] = command[0x04:0x10]
    if error is not None:
        frame[0x0F] = error
    return checksummed(frame)


# get_parameter and set_parameter arguments that are not an int the frame can hold,
# refused by Lock and PushLock.
PARAMETER_BAD_ARGUMENTS = [
    pytest.param(
        "get_parameter",
        (-1,),
        ValueError,
        "not an unsigned one-byte value",
        id="get-an-id-below-zero",
    ),
    pytest.param(
        "get_parameter",
        (0x100,),
        ValueError,
        "not an unsigned one-byte value",
        id="get-an-id-past-one-byte",
    ),
    pytest.param(
        "set_parameter",
        (0x100, 30),
        ValueError,
        "not an unsigned one-byte value",
        id="set-an-id-past-one-byte",
    ),
    pytest.param(
        "set_parameter",
        (0xB2, -1),
        ValueError,
        "not an unsigned four-byte value",
        id="set-a-value-below-zero",
    ),
    pytest.param(
        "set_parameter",
        (0xB2, 0x100000000),
        ValueError,
        "not an unsigned four-byte value",
        id="set-a-value-past-four-bytes",
    ),
    pytest.param(
        "get_parameter",
        (float(0xB2),),
        TypeError,
        "Parameter id has type float, not int",
        id="get-an-id-that-is-a-float",
    ),
    pytest.param(
        "get_parameter",
        (True,),
        TypeError,
        "Parameter id has type bool, not int",
        id="get-an-id-that-is-a-bool",
    ),
    pytest.param(
        "set_parameter",
        (float(0xB2), 30),
        TypeError,
        "Parameter id has type float, not int",
        id="set-an-id-that-is-a-float",
    ),
    pytest.param(
        "set_parameter",
        (True, 30),
        TypeError,
        "Parameter id has type bool, not int",
        id="set-an-id-that-is-a-bool",
    ),
    pytest.param(
        "set_parameter",
        (0xB2, 30.0),
        TypeError,
        "Parameter value has type float, not int",
        id="set-a-value-that-is-a-float",
    ),
    pytest.param(
        "set_parameter",
        (0xB2, True),
        TypeError,
        "Parameter value has type bool, not int",
        id="set-a-value-that-is-a-bool",
    ),
    pytest.param(
        "get_parameter",
        (float(0x100),),
        TypeError,
        "Parameter id has type float, not int",
        id="get-a-float-id-past-one-byte",
    ),
    pytest.param(
        "set_parameter",
        (0xB2, float(0x100000000)),
        TypeError,
        "Parameter value has type float, not int",
        id="set-a-float-value-past-four-bytes",
    ),
]


# get_unity_parameter and set_unity_parameter arguments that are not an int the frame
# can hold, refused by Lock and PushLock.
UNITY_PARAMETER_BAD_ARGUMENTS = [
    pytest.param(
        "get_unity_parameter",
        (-1,),
        ValueError,
        "Parameter id is not an unsigned one-byte",
        id="unity-get-an-id-below-zero",
    ),
    pytest.param(
        "get_unity_parameter",
        (0x100,),
        ValueError,
        "Parameter id is not an unsigned one-byte",
        id="unity-get-an-id-past-one-byte",
    ),
    pytest.param(
        "set_unity_parameter",
        (-1, 2),
        ValueError,
        "Parameter id is not an unsigned one-byte",
        id="unity-set-an-id-below-zero",
    ),
    pytest.param(
        "set_unity_parameter",
        (0x100, 2),
        ValueError,
        "Parameter id is not an unsigned one-byte",
        id="unity-set-an-id-past-one-byte",
    ),
    pytest.param(
        "set_unity_parameter",
        (0x01, -1),
        ValueError,
        "value is not an unsigned one-byte",
        id="unity-set-a-value-below-zero",
    ),
    pytest.param(
        "set_unity_parameter",
        (0x01, 0x100),
        ValueError,
        "value is not an unsigned one-byte",
        id="unity-set-a-value-past-one-byte",
    ),
    pytest.param(
        "get_unity_parameter",
        (float(0x01),),
        TypeError,
        "Parameter id has type float, not int",
        id="unity-get-an-id-that-is-a-float",
    ),
    pytest.param(
        "get_unity_parameter",
        (True,),
        TypeError,
        "Parameter id has type bool, not int",
        id="unity-get-an-id-that-is-a-bool",
    ),
    pytest.param(
        "set_unity_parameter",
        (float(0x01), 2),
        TypeError,
        "Parameter id has type float, not int",
        id="unity-set-an-id-that-is-a-float",
    ),
    pytest.param(
        "set_unity_parameter",
        (True, 2),
        TypeError,
        "Parameter id has type bool, not int",
        id="unity-set-an-id-that-is-a-bool",
    ),
    pytest.param(
        "set_unity_parameter",
        (0x01, 2.0),
        TypeError,
        "Unity parameter value has type float, not int",
        id="unity-set-a-value-that-is-a-float",
    ),
    pytest.param(
        "set_unity_parameter",
        (0x01, True),
        TypeError,
        "Unity parameter value has type bool, not int",
        id="unity-set-a-value-that-is-a-bool",
    ),
    pytest.param(
        "set_unity_parameter",
        (0x01, float(0x100)),
        TypeError,
        "Unity parameter value has type float, not int",
        id="unity-set-a-float-value-past-one-byte",
    ),
]


def with_bad_checksum(frame: bytes) -> bytes:
    """Return frame with the low bit of its checksum, byte 3, flipped."""
    return bytes([*frame[:0x03], frame[0x03] ^ 0x01, *frame[0x04:]])


def connected_client(**attributes: object) -> MagicMock:
    """Return a connected mock client whose disconnect can be awaited."""
    return MagicMock(is_connected=True, disconnect=AsyncMock(), **attributes)


def no_message_and_message(
    error_type: type[Exception], message: str
) -> pytest.MarkDecorator:
    """Parametrize error and cause: error_type without a message, then with one."""
    return pytest.mark.parametrize(
        ("error", "cause"),
        [(error_type(), error_type.__name__), (error_type(message), message)],
        ids=["no-message", "message"],
    )


# Built: an RTC answer holding 2026-10-31 12:00 UTC, 1793448000 s, at byte[8:12].
RTC_FRAME = bb_frame(Commands.GETSTATUS.value, StatusType.RTC.value, 1793448000)


def with_checksum(hex_str: str) -> bytes:
    """Build a frame from hex with a valid simple checksum in byte 3."""
    return checksummed(bytes.fromhex(hex_str))


async def spin_until(predicate: Callable[[], object]) -> None:
    """Yield to the event loop until predicate() holds, a thousand times at most."""
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("the condition was never reached")


def call_method(
    target: object, method: str, args: tuple[Any, ...] | dict[str, Any]
) -> Any:
    """Call a method with a tuple as positional or a dict as keyword arguments."""
    if isinstance(args, dict):
        return getattr(target, method)(**args)
    return getattr(target, method)(*args)


# The Nop as the session builds it, before encryption.
NOP_FRAME = bytes.fromhex("ee2200ee0000000000000000000000000200")
# A SetRTC acknowledgment captured on 2026-11-04 from a Yale lock.
CLOCK_WRITE_ACK = bytes.fromhex("aa1000c7b376ea6a00000000000000000200")
# The time CLOCK_WRITE_ACK answers.
CLOCK_WRITE_TIME = 1793750707
# Constructed TimeZone_Info frames. Every payload byte is distinct, so a payload
# written at the wrong offset fails, and the reply holds 0x01 at byte 7 where the
# payload and the acknowledgment hold 0xF7, so a return taken from the acknowledgment
# fails.
ZONE_PAYLOAD = bytes(range(0xF4, 0x100))
ZONE_ACK = with_checksum(f"aa300000{ZONE_PAYLOAD.hex()}0200")
ZONE_REPLY = with_checksum(
    f"bb300000{ZONE_PAYLOAD[:3].hex()}01{ZONE_PAYLOAD[4:].hex()}0000"
)

# sync_rtc offsets that are not a finite int or float, refused by Lock and PushLock.
CLOCK_OFFSET_BAD_ARGUMENTS = [
    pytest.param(
        "sync_rtc",
        {"offset": "0.5"},
        TypeError,
        "Clock offset has type str, not int or float: '0.5'",
        id="an-offset-that-is-a-str",
    ),
    pytest.param(
        "sync_rtc",
        {"offset": None},
        TypeError,
        "Clock offset has type NoneType, not int or float: None",
        id="an-offset-that-is-none",
    ),
    pytest.param(
        "sync_rtc",
        {"offset": True},
        TypeError,
        "Clock offset has type bool, not int or float: True",
        id="an-offset-that-is-a-bool",
    ),
    pytest.param(
        "sync_rtc",
        {"offset": math.inf},
        ValueError,
        "Clock offset is not finite: inf",
        id="an-infinite-offset",
    ),
    pytest.param(
        "sync_rtc",
        {"offset": -math.inf},
        ValueError,
        "Clock offset is not finite: -inf",
        id="a-negative-infinite-offset",
    ),
    pytest.param(
        "sync_rtc",
        {"offset": math.nan},
        ValueError,
        "Clock offset is not finite: nan",
        id="a-nan-offset",
    ),
]
# set_timezone_info payloads that are not 12 bytes of bytes or bytearray, refused by
# Lock and PushLock.
ZONE_PAYLOAD_BAD_ARGUMENTS = [
    pytest.param(
        "set_timezone_info",
        (bytes(11),),
        ValueError,
        "Time zone payload is not 12 bytes: 11",
        id="an-11-byte-payload",
    ),
    pytest.param(
        "set_timezone_info",
        (bytes(13),),
        ValueError,
        "Time zone payload is not 12 bytes: 13",
        id="a-13-byte-payload",
    ),
    pytest.param(
        "set_timezone_info",
        ("abcdefghijkl",),
        TypeError,
        "Time zone payload has type str, not bytes or bytearray: 'abcdefghijkl'",
        id="a-payload-that-is-a-str",
    ),
]
# get_status status types that are not an int from 0 to 0xFF, refused by Lock and
# PushLock.
STATUS_TYPE_BAD_ARGUMENTS = [
    pytest.param(
        "get_status",
        (-1,),
        ValueError,
        "Status type is not an unsigned one-byte value",
        id="a-status-type-below-zero",
    ),
    pytest.param(
        "get_status",
        (0x100,),
        ValueError,
        "Status type is not an unsigned one-byte value",
        id="a-status-type-past-one-byte",
    ),
    pytest.param(
        "get_status",
        (2.0,),
        TypeError,
        "Status type has type float, not int",
        id="a-status-type-that-is-a-float",
    ),
    pytest.param(
        "get_status",
        (True,),
        TypeError,
        "Status type has type bool, not int",
        id="a-status-type-that-is-a-bool",
    ),
    pytest.param(
        "get_status",
        (float(0x100),),
        TypeError,
        "Status type has type float, not int",
        id="a-float-status-type-past-one-byte",
    ),
]
# sync_rtc and set_rtc calls whose arguments their signatures do not take, refused by
# Lock and PushLock.
CLOCK_CALL_BAD_ARGUMENTS = [
    pytest.param("sync_rtc", (0.5,), TypeError, None, id="an-offset-by-position"),
    pytest.param(
        "sync_rtc",
        {"timestamp": CLOCK_WRITE_TIME},
        TypeError,
        None,
        id="a-timestamp-to-sync-rtc",
    ),
    pytest.param("set_rtc", (), TypeError, None, id="no-timestamp"),
    pytest.param(
        "set_rtc",
        {"timestamp": CLOCK_WRITE_TIME, "offset": 0.5},
        TypeError,
        None,
        id="an-offset-to-set-rtc",
    ),
]
# set_rtc timestamps that are not an int from 0 to 0xFFFFFFFF, refused by Lock and
# PushLock.
CLOCK_TIMESTAMP_BAD_ARGUMENTS = [
    pytest.param(
        "set_rtc",
        (float(CLOCK_WRITE_TIME),),
        TypeError,
        f"Clock timestamp has type float, not int: {float(CLOCK_WRITE_TIME)}",
        id="a-float",
    ),
    pytest.param(
        "set_rtc",
        (datetime.fromtimestamp(CLOCK_WRITE_TIME, UTC),),
        TypeError,
        "Clock timestamp has type datetime, not int",
        id="a-datetime",
    ),
    pytest.param(
        "set_rtc",
        {"timestamp": True},
        TypeError,
        "Clock timestamp has type bool, not int: True",
        id="a-bool",
    ),
    pytest.param(
        "set_rtc",
        {"timestamp": -1},
        ValueError,
        r"Clock timestamp is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): -1$",
        id="a-timestamp-below-zero",
    ),
    pytest.param(
        "set_rtc",
        (0x100000000,),
        ValueError,
        r"Clock timestamp is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): "
        r"4294967296$",
        id="a-timestamp-past-four-bytes",
    ),
]
# Shared battery-supporting lock used across tests. model is not in
# NO_BATTERY_SUPPORT_MODELS, so the battery-workaround path is not taken.
TEST_LOCK_INFO = LockInfo(
    manufacturer="August",
    model="ASL-03",
    serial="12345",
    firmware="2.0.0",
)


def _cancel_timers(push_lock: PushLock) -> None:
    """Cancel the timers a test left armed, so none fires after it."""
    push_lock._cancel_future_update()
    push_lock._cancel_disconnect_timer()
    push_lock._cancel_keepalive_timer()
    push_lock._cancel_jam_hold_timer()


def _named_push_lock(
    address: str, *, always_connected: bool, key: str = "0800200c9a66", **kwargs: Any
) -> PushLock:
    """A named PushLock with the canonical test slot and the given or canonical key."""
    push_lock = PushLock(
        address=address,
        key=key,
        key_index=1,
        always_connected=always_connected,
        **kwargs,
    )
    push_lock._name = "Test Lock"
    return push_lock


def _advertisement(manufacturer_data: dict[int, bytes]) -> AdvertisementData:
    """An advertisement carrying the given manufacturer payloads."""
    return AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data=manufacturer_data,
        platform_data=(),
        tx_power=0,
    )


def _failure_lines(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """The level and message of each record at WARNING or above or naming a failure."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.levelno >= logging.WARNING or " failed: " in r.getMessage()
    ]


def _mocked_lock_push_lock() -> tuple[PushLock, MagicMock]:
    """A running PushLock whose connected Lock is a mock."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:30", always_connected=False)
    push_lock._running = True
    lock = MagicMock()
    lock.get_status = AsyncMock()
    return push_lock, _idle_link(lock)


# The GetLogError (0x80) reply captured from a Yale lock, which ends the log.
_GET_LOG_ERROR = bytes.fromhex("bb2d00de800200009aa176a3a8a176a30200")


def _recorder(received: list[tuple[bytes, bool]]) -> LogRecordCallback:
    """A log record callback that keeps each record with its backlog flag."""

    async def keep(record: LogRecord, backlog: bool) -> None:
        received.append((record.raw, backlog))

    return keep


def _ready_to_drain(push_lock: PushLock) -> None:
    """Add the polled types to _seen_this_session, so a cycle reads only the log."""
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True
    push_lock._advertisement_data = _advertisement({})
    push_lock._seen_this_session.update({LockStatus, DoorStatus, BatteryState})


def _activity_push_lock(
    drains: list[list[Any]], *, count: int | None = None
) -> tuple[PushLock, MagicMock, list[tuple[bytes, bool]]]:
    """A PushLock whose only reads in _update are the unread count and the drain.

    Each entry of drains is one drain: the replies it yields, and an exception
    in the list is raised at that point. With count, the backlog the
    registration armed stays armed and the count read answers count; without,
    no backlog is left and a lock status change has marked the log for a drain.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:ff", always_connected=False)
    received: list[tuple[bytes, bool]] = []
    # Registered before the lock is up, so no update is scheduled here.
    push_lock.register_log_record_callback(_recorder(received))
    _ready_to_drain(push_lock)
    outcomes = iter(drains)

    async def drain_lock_activity() -> Any:
        for item in next(outcomes):
            if isinstance(item, BaseException):
                raise item
            yield item

    mock_lock = MagicMock()
    mock_lock.drain_lock_activity = MagicMock(side_effect=drain_lock_activity)
    mock_lock.unread_event_count = AsyncMock(return_value=count or 0)
    if count is None:
        push_lock._backlog_remaining = 0
        push_lock._update_any_state([LockStatus.UNLOCKED])
    return push_lock, mock_lock, received


async def _run_update(push_lock: PushLock, mock_lock: Lock | MagicMock) -> None:
    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()


async def _loop_clock_moves_on(seconds: float) -> None:
    """Run every event loop timer due within seconds from now, with no real wait."""
    loop = asyncio.get_running_loop()
    passed = asyncio.Event()
    loop.call_later(seconds, passed.set)
    real_time = loop.time
    with patch.object(loop, "time", lambda: real_time() + seconds):
        await asyncio.wait_for(passed.wait(), 1)


def _operational_push_lock(
    address: str = "aa:bb:cc:dd:ee:50", *, always_connected: bool = False
) -> PushLock:
    """A running lock with lock_info and advertisement data, ready to operate."""
    push_lock = _named_push_lock(address, always_connected=always_connected)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True
    push_lock._advertisement_data = _advertisement({})
    return push_lock


def _known_state(
    lock: LockStatus,
    door: DoorStatus = DoorStatus.CLOSED,
    secure: LockStatus = LockStatus.UNLOCKED,
) -> LockState:
    """A LockState holding the given lock, door, and secure statuses only."""
    return LockState(
        lock=lock,
        door=door,
        battery=None,
        auth=None,
        secure=secure,
    )


@contextmanager
def _patched_host_clock(start: float) -> Iterator[list[float]]:
    """Patch the lock's and session's clocks to one cell, which a wait moves on."""
    clock = [start]
    real_sleep = asyncio.sleep

    async def sleep(delay: float) -> None:
        clock[0] += max(delay, 0.0)
        await real_sleep(0)

    with (
        patch("yalexs_ble.lock.time", lambda: clock[0]),
        patch("yalexs_ble.session.time", lambda: clock[0]),
        patch("yalexs_ble.session.monotonic", lambda: clock[0]),
        patch("yalexs_ble.session.asyncio.sleep", sleep),
    ):
        yield clock


@contextmanager
def _loop_errors() -> Iterator[list[dict[str, Any]]]:
    """Yield the contexts the running loop's exception handler gets in the block.

    Garbage is collected at the block's end, so a task whose error was never
    retrieved is reported.
    """
    loop = asyncio.get_running_loop()
    contexts: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))
    try:
        yield contexts
    finally:
        gc.collect()
        loop.set_exception_handler(None)


def _write_delivering(
    session: Session,
    frames: Sequence[bytes | bytearray],
    error: BaseException | None = None,
) -> Callable[..., None]:
    """Build a write that delivers frames and then returns or fails."""

    def _write(*_: object) -> None:
        for frame in frames:
            session._notify(0, bytearray(frame))
        if error is not None:
            raise error

    return _write


def _write_returning_first(
    session: Session, frames: Sequence[bytes | bytearray]
) -> Callable[..., None]:
    """Build a write whose frames are handled on the loop turn after it returns."""

    def _write(*_: object) -> None:
        loop = asyncio.get_running_loop()
        for frame in frames:
            loop.call_soon(session._notify, 0, bytearray(frame))

    return _write


def _idle_link(lock: MagicMock) -> MagicMock:
    """Give a mock link a session whose latest frame was just written."""
    lock.session.time_since_last_write.return_value = 0.0
    return lock


_BAD_KEYCODE_SLOTS = [
    (
        -1,
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): -1$",
        "a-slot-below-zero",
    ),
    (
        0x10000,
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): 65536$",
        "a-slot-past-two-bytes",
    ),
    (1.0, TypeError, "Keycode slot has type float, not int", "a-float-slot"),
    (True, TypeError, "Keycode slot has type bool, not int", "a-bool-slot"),
]
_BAD_KEYCODE_PINS = [
    (pin, ValueError, "PIN must be", name)
    for pin, name in (
        ("", "an-empty-pin"),
        ("12a4", "a-pin-with-a-letter"),
        ("1" * 15, "a-pin-past-14-digits"),
        ("12 4", "a-pin-with-a-space"),
        ("١٢٣٤", "a-pin-of-arabic-digits"),
    )
]
_BAD_CREDENTIAL_TYPES = [
    (
        -1,
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): -1$",
        "a-credential-type-below-zero",
    ),
    (
        0x100,
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        "a-credential-type-past-one-byte",
    ),
    (
        1.0,
        TypeError,
        "Credential type has type float, not int",
        "a-float-credential-type",
    ),
    (
        True,
        TypeError,
        "Credential type has type bool, not int",
        "a-bool-credential-type",
    ),
]
_BAD_KEYCODE_SCHEDULES = [
    (
        {"access_type": -1},
        ValueError,
        r"access_type is not an unsigned one-byte value \(0 to 0xFF\): -1$",
        "an-access-type-below-zero",
    ),
    (
        {"access_type": 0x100},
        ValueError,
        r"access_type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        "an-access-type-past-one-byte",
    ),
    (
        {"access_type": True},
        TypeError,
        "access_type has type bool, not int: True",
        "a-bool-access-type",
    ),
    (
        {"start_time": -1},
        ValueError,
        r"start_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): -1$",
        "a-start-time-below-zero",
    ),
    (
        {"start_time": 0x1_0000_0000},
        ValueError,
        r"start_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): "
        r"4294967296$",
        "a-start-time-past-four-bytes",
    ),
    (
        {"end_time": 0x1_0000_0000},
        ValueError,
        r"end_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): "
        r"4294967296$",
        "an-end-time-past-four-bytes",
    ),
    (
        {"start_time": False},
        TypeError,
        "start_time has type bool, not int: False",
        "a-bool-start-time",
    ),
    (
        {"end_time": "100"},
        TypeError,
        "end_time has type str, not int: '100'",
        "a-str-end-time",
    ),
]


def _keycode_rows(
    calls: dict[str, Callable[[Any], tuple[object, ...] | dict[str, object]]],
    bad_values: Iterable[tuple[Any, type[Exception], str, str]],
) -> list[Any]:
    """Return a row for each call and each bad value."""
    return [
        pytest.param(
            method, args(value), error, match, id=f"{method.replace('_', '-')}-{name}"
        )
        for method, args in calls.items()
        for value, error, match, name in bad_values
    ]


# Keycode calls whose slot, PIN, credential type or schedule the frame cannot hold,
# refused by Lock and PushLock.
KEYCODE_BAD_ARGUMENTS = [
    *_keycode_rows(
        {
            "get_keycode": lambda slot: (slot,),
            "clear_keycode": lambda slot: (slot,),
            "set_keycode": lambda slot: (slot, "135790"),
            "set_keycode_schedule": lambda slot: (slot,),
        },
        _BAD_KEYCODE_SLOTS,
    ),
    *_keycode_rows(
        {"set_keycode": lambda pin: (1, pin), "clear_keycode": lambda pin: (1, pin)},
        _BAD_KEYCODE_PINS,
    ),
    *_keycode_rows(
        {
            "set_keycode_schedule": lambda kind: (1, kind),
            "set_keycode": lambda kind: {
                "slot": 1,
                "pin": "135790",
                "credential_type": kind,
            },
            "clear_keycode": lambda kind: {"slot": 1, "credential_type": kind},
        },
        _BAD_CREDENTIAL_TYPES,
    ),
    *_keycode_rows(
        {
            "set_keycode": lambda schedule: {"slot": 1, "pin": "135790", **schedule},
            "set_keycode_schedule": lambda schedule: {"slot": 1, **schedule},
        },
        _BAD_KEYCODE_SCHEDULES,
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "12a4", "credential_type": 0x100},
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        id="set-keycode-a-bad-credential-type-and-a-bad-pin",
    ),
    pytest.param(
        "clear_keycode",
        {"slot": 1, "pin": "12a4", "credential_type": 0x100},
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        id="clear-keycode-a-bad-credential-type-and-a-bad-pin",
    ),
]
