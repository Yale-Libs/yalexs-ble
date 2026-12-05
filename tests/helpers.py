"""Frames and helpers shared by the lease, lock, push and session tests."""

import asyncio
import logging
import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bleak.backends.scanner import AdvertisementData

from yalexs_ble.activity_log import LogRecord
from yalexs_ble.const import (
    RESPONSE_FRAME_LEN,
    BatteryState,
    DoorStatus,
    LockInfo,
    LockState,
    LockStatus,
)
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
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


def with_checksum(hex_str: str) -> bytes:
    """Build a frame from hex with a valid simple checksum in byte 3."""
    frame = bytearray.fromhex(hex_str)
    frame[0x03] = 0
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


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
# A set_timezone_info payload that is not bytes, refused by Lock and PushLock.
ZONE_PAYLOAD_BAD_ARGUMENTS = [
    pytest.param(
        "set_timezone_info",
        ("abcdefghijkl",),
        TypeError,
        "Time zone payload has type str, not bytes or bytearray: 'abcdefghijkl'",
        id="a-payload-that-is-a-str",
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
    """Cancel the timers and the drain task a test left running, so none outlives it."""
    push_lock._cancel_future_update()
    push_lock._cancel_disconnect_timer()
    push_lock._cancel_keepalive_timer()
    push_lock._cancel_jam_hold_timer()
    if push_lock._activity_drain_task is not None:
        push_lock._activity_drain_task.cancel()


def _named_push_lock(
    address: str, *, always_connected: bool, key: str = "0800200c9a66", **kwargs: Any
) -> PushLock:
    """A named PushLock with the canonical test slot and, by default, key."""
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


def _keycode_push_lock() -> tuple[PushLock, MagicMock]:
    """A running PushLock whose connected Lock is a mock."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:30", always_connected=False)
    push_lock._running = True
    lock = MagicMock()
    lock.get_keycode = AsyncMock(return_value="135790")
    lock.set_keycode = AsyncMock()
    lock.clear_keycode = AsyncMock()
    lock.set_keycode_schedule = AsyncMock()
    return push_lock, _idle_link(lock)


# The GetLogError (0x80) reply captured from a Yale lock, which ends the log.
_GET_LOG_ERROR = bytes.fromhex("bb2d00de800200009aa176a3a8a176a30200")


def _recorder(received: list[tuple[bytes, bool]]) -> LogRecordCallback:
    """A log record callback that keeps each record with its backlog flag."""

    async def keep(record: LogRecord, backlog: bool) -> None:
        received.append((record.raw, backlog))

    return keep


def _ready_to_drain(push_lock: PushLock) -> None:
    """Set push_lock running so a cycle sends only the always-connected status poll."""
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True
    push_lock._advertisement_data = _advertisement({})
    push_lock._seen_this_session.update({LockStatus, DoorStatus, BatteryState})
    push_lock._next_battery_refresh_time = time.monotonic() + 100_000


def _mock_link(
    push_lock: PushLock, replies: list[Any], count: int | None = None
) -> MagicMock:
    """Connect push_lock to a mock Lock whose GetLog answers replies; return it."""
    mock_lock = MagicMock(is_connected=True)
    mock_lock.get_log = AsyncMock(side_effect=replies)
    mock_lock.unread_event_count = AsyncMock(return_value=count or 0)
    mock_lock.disconnect = AsyncMock()
    if count is None:
        push_lock._backlog_remaining = 0
    push_lock._client = mock_lock
    return mock_lock


def _activity_push_lock(
    replies: list[Any],
    *,
    count: int | None = None,
    always_connected: bool = False,
) -> tuple[PushLock, MagicMock, list[tuple[bytes, bool]]]:
    """A running PushLock on a connected mock Lock, with one log record callback.

    Each GetLog answers the next item of replies, and an exception there is
    raised. With count, the backlog the registration armed stays armed and the
    count read answers count; without, no backlog is left and the count is 0.
    No drain has started.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:ff", always_connected=always_connected)
    received: list[tuple[bytes, bool]] = []
    # Registered before the lock is up, so no drain starts here.
    push_lock.register_log_record_callback(_recorder(received))
    _ready_to_drain(push_lock)
    return push_lock, _mock_link(push_lock, replies, count), received


async def _drained(push_lock: PushLock) -> None:
    """Wait for the drain task, if one has started, to end."""
    if (task := push_lock._activity_drain_task) is not None:
        await asyncio.wait({task})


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
