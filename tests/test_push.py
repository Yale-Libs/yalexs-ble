import asyncio
import functools
import gc
import itertools
import logging
import math
import re
import struct
import sys
import time
from collections.abc import (
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Sequence,
)
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, TypeVar, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from bleak.backends.device import BLEDevice
from bleak.backends.scanner import AdvertisementData
from bleak.exc import BleakDBusError, BleakError
from bleak_retry_connector import BleakNotFoundError
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

import yalexs_ble
from tests.esp_proxy import EspClient, EspProxy, esp_backend, esp_connections
from tests.helpers import (
    CLOCK_OFFSET_BAD_ARGUMENTS,
    CLOCK_WRITE_ACK,
    CLOCK_WRITE_TIME,
    NOP_FRAME,
    ZONE_ACK,
    ZONE_PAYLOAD,
    ZONE_PAYLOAD_BAD_ARGUMENTS,
    ZONE_REPLY,
    bb_frame,
    call_method,
    spin_until,
    with_checksum,
)
from yalexs_ble.activity_log import LogRecord, parse_log_event_packet
from yalexs_ble.const import (
    ASSA_ABLOY_MFR_ID,
    RESPONSE_FRAME_LEN,
    SECURE_WRITE_CHARACTERISTIC,
    WRITE_CHARACTERISTIC,
    YALE_MFR_ID,
    AuthState,
    BatteryState,
    Brand,
    Commands,
    DoorStatus,
    ExchangeTimes,
    LockInfo,
    LockState,
    LockStateValue,
    LockStatus,
    OperationError,
    RtcWrite,
    StatusReply,
    StatusType,
)
from yalexs_ble.lock import RTC_SEND_LEAD, Lock, response_matcher
from yalexs_ble.push import (
    _AUTH_FAILURE_HISTORY,
    _LOCK_OPERATION,
    _PENDING_TEARDOWNS,
    _SECUREMODE_OPERATION,
    _UNLOCK_OPERATION,
    ACTIVITY_DRAIN_FAILURE_BACKOFF,
    ACTIVITY_DRAIN_FAILURE_THRESHOLD,
    ACTIVITY_DRAIN_MARGIN,
    ACTIVITY_DRAIN_WINDOW,
    ADV_UPDATE_COALESCE_SECONDS,
    APPLE_MFR_ID,
    AUTH_FAILURE_TO_START_REAUTH,
    BATTERY_REFRESH_INTERVAL,
    BATTERY_TIMEOUT_COOLDOWN,
    DEFAULT_ATTEMPTS,
    DISCONNECT_DELAY,
    HAP_FIRST_BYTE,
    JAMMED_HOLD_TIME,
    KEEP_ALIVE_TIME,
    LOCK_STALE_STATE_DEBOUNCE_DELAY,
    LOG_RECORD_CALLBACK_WARNING_TIME,
    NEVER_TIME,
    OPERATION_IN_PROGRESS_DEFER_SECONDS,
    RECONNECT_BACKOFF_TIME,
    SLOW_LATENCY,
    SLOW_MAX_INTERVAL,
    SLOW_MIN_INTERVAL,
    SLOW_TIMEOUT,
    UNREAD_COUNT_LIMIT,
    ConfigureReport,
    LeasedLock,
    LogRecordCallback,
    PushLock,
    operation_lock,
    retry_bluetooth_connection_error,
)
from yalexs_ble.session import (
    COOLDOWN_TIME,
    AuthError,
    DisconnectedError,
    KeycodeError,
    LeaseEndedError,
    NoAdvertisementError,
    NotRunningError,
    OperationFailedError,
    OperationIncompleteError,
    ResponseError,
    ResultUnknownError,
    Session,
    UnityParameterError,
    YaleXSBLEError,
)
from yalexs_ble.util import _simple_checksum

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


@pytest.fixture(autouse=True)
def _timers_cancelled_after_the_test() -> Iterator[None]:
    """Cancel the timers of every push lock the test built, so none outlives it."""
    locks: list[PushLock] = []
    init = PushLock.__init__

    def recording_init(self: PushLock, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        locks.append(self)

    with patch.object(PushLock, "__init__", recording_init):
        yield
    for push_lock in locks:
        _cancel_timers(push_lock)


class _RecordList(logging.Handler):
    """A logging handler that keeps every record it is given."""

    def __init__(self, level: int) -> None:
        super().__init__(level)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def background_task_failure_expected() -> None:
    """Exempt the test from the check that no background task failed."""


@pytest.fixture(autouse=True)
def _no_background_task_failed(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail a test in which a background task failed, unless the test expects it.

    The tasks the event loop cancels as it closes are checked too.
    """
    handler = _RecordList(logging.ERROR)
    logger = logging.getLogger("yalexs_ble.push")
    logger.addHandler(handler)
    yield
    logger.removeHandler(handler)
    if "background_task_failure_expected" not in request.fixturenames:
        failed = [
            record.getMessage()
            for record in handler.records
            if "Background task failed" in record.getMessage()
        ]
        assert not failed


def publishing_read(push_lock: PushLock, *states: Any) -> AsyncMock:
    """Mock a Lock read that answers the way a real one does.

    Session._notify hands every frame to _state_callback before it resolves
    the waiter the read is blocked on, so a real read's answer is applied. A
    mock that only sets a return value reproduces the call but not the answer,
    so reads are stubbed with this.
    """

    async def _read(*args: Any, **kwargs: Any) -> None:
        push_lock._state_callback(list(states))

    return AsyncMock(side_effect=_read)


@pytest.mark.asyncio
async def test_operation_lock():
    """Test the operation_lock function."""

    counter = 0

    class MockPushLock:
        def __init__(self):
            self._operation_lock = asyncio.Lock()

        @property
        def name(self):
            return "lock"

        @operation_lock
        async def do_something(self):
            nonlocal counter
            counter += 1
            await asyncio.sleep(1)
            counter -= 1

    lock = MockPushLock()
    tasks = []
    for _ in range(10):
        tasks.append(asyncio.create_task(lock.do_something()))

    await asyncio.sleep(0)

    for _ in range(10):
        await asyncio.sleep(0)
        assert counter == 1

    for task in tasks:
        task.cancel()
    await asyncio.sleep(0)


async def _run_serialized_retry_calls(
    decorate: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> list[list[int]]:
    """Drive concurrent always-failing calls through a decorated method.

    Asserts the behavior shared by both decorator orders, every call runs its
    full attempt count under the lock one at a time and surfaces the final
    error, then returns the call order chunked into DEFAULT_ATTEMPTS sized
    blocks so each test can assert its own attempt grouping.
    """
    CALLS = 10
    real_sleep = asyncio.sleep
    active = 0
    max_active = 0
    calls: list[int] = []

    class MockPushLock:
        def __init__(self):
            self._operation_lock = asyncio.Lock()

        @property
        def name(self):
            return "lock"

        async def _async_handle_disconnected(self, exc: Exception) -> None:
            """The retry wrapper awaits this hook on every retryable failure."""

        @decorate
        async def do_something(self, idx: int) -> None:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            calls.append(idx)
            try:
                # Yield while inside the lock so an exclusion failure would
                # let a second call enter and be recorded in max_active. The
                # binding taken before the patch keeps this a real yield.
                await real_sleep(0)
                raise TimeoutError
            finally:
                active -= 1

    lock = MockPushLock()
    # Patch out the retry backoff sleep so the test stays event driven even
    # if the backoff policy widens to cover TimeoutError.
    with patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()):
        tasks = [asyncio.create_task(lock.do_something(idx)) for idx in range(CALLS)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    # Every call ran its full attempt count and surfaced the final error.
    assert [type(result) for result in results] == [TimeoutError] * CALLS
    assert len(calls) == CALLS * DEFAULT_ATTEMPTS
    assert all(calls.count(idx) == DEFAULT_ATTEMPTS for idx in range(CALLS))
    # The lock serialized the attempts: no two calls were ever inside at once.
    assert max_active == 1
    assert active == 0
    return [
        calls[i : i + DEFAULT_ATTEMPTS] for i in range(0, len(calls), DEFAULT_ATTEMPTS)
    ]


@pytest.mark.asyncio
async def test_operation_lock_with_retry_bluetooth_connection_error():
    """Retry outside the operation lock: every attempt of every call runs
    under the lock, exactly one at a time, the lock is released between
    attempts, and the final error reaches the caller once the attempts are
    exhausted."""
    blocks = await _run_serialized_retry_calls(
        lambda func: retry_bluetooth_connection_error(operation_lock(func))
    )
    # Retrying outside the lock releases it between attempts, so a call's
    # attempts are not contiguous: another call gets in before the retry.
    assert not any(len(set(block)) == 1 for block in blocks)


@pytest.mark.asyncio
async def test_retry_bluetooth_connection_error_with_operation_lock():
    """The operation lock outside the retry wrapper: a call holds the lock
    across its whole retry loop, so its attempts run back to back before the
    next call starts, and the final error reaches the caller."""
    blocks = await _run_serialized_retry_calls(
        lambda func: operation_lock(retry_bluetooth_connection_error(func))
    )
    # Holding the lock across the retry loop keeps a call's attempts
    # contiguous: each consecutive block of DEFAULT_ATTEMPTS entries in the
    # call order belongs to a single call.
    assert all(len(set(block)) == 1 for block in blocks)


def _lock_info(model: str) -> LockInfo:
    return LockInfo(manufacturer="yale", model=model, serial="x", firmware="1.0")


@pytest.mark.parametrize(
    ("model", "reporting"),
    [
        ("SL-103", False),
        ("CERES", False),
        ("Yale Linus L2", False),
        # Regional/firmware suffixes must still match the family.
        ("SL-103-EU", False),
        ("Yale Linus L2 X", False),
        # A longer model number is a different model, not a variant.
        ("SL-1030", True),
        ("ASL-03", True),
        ("MD-04I", True),
        ("", True),
    ],
)
def test_battery_reporting(model: str, reporting: bool) -> None:
    assert _lock_info(model).battery_reporting is reporting


@pytest.mark.parametrize(
    ("model", "door_sense"),
    [
        ("ASL-02", False),
        ("ASL-01", False),
        ("ASL-01-XX", False),
        ("ASL-010", True),
        ("ASL-03", True),
        # An unknown model is assumed to have no door sense.
        ("", False),
    ],
)
def test_door_sense(model: str, door_sense: bool) -> None:
    assert _lock_info(model).door_sense is door_sense


@pytest.mark.parametrize(
    ("model", "brand"),
    [
        ("ASL-03", Brand.AUGUST),
        ("ASL-05", Brand.AUGUST),
        ("SL-103-EU", Brand.YALE),
        ("Yale Linus L2", Brand.YALE),
        ("CERES", Brand.YALE),
        ("MD-04I", Brand.YALE),
        ("YUR/DEL/1/SIL", Brand.YALE),
        # Seen under both brands: the Assure locks, their module, the smart safe.
        ("MD-01", None),
        ("YRSM-1", None),
        ("AUGUST_MODEL_NUMBER_HERE", None),
        ("", None),
    ],
)
def test_lock_info_brand_is_certain_for_single_brand_models(
    model: str, brand: Brand | None
) -> None:
    assert _lock_info(model).brand is brand


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("paired", "model", "brand"),
    [
        # Most locks in the field are August's.
        (None, "YRD-256", Brand.AUGUST),
        (Brand.YALE, "YRD-256", Brand.YALE),
        (Brand.AUGUST, "YRD-256", Brand.AUGUST),
        # A model sold under one brand outranks the pairing: an August lock
        # moved into the Yale app still writes August's records.
        (Brand.YALE, "ASL-03", Brand.AUGUST),
        (Brand.AUGUST, "SL-103", Brand.YALE),
        (None, None, Brand.AUGUST),
        # A stored discovery hands the brand back as its value.
        ("yale", "YRD-256", Brand.YALE),
    ],
)
async def test_push_lock_brand_is_the_models_else_the_paired_else_august(
    paired: Brand | str | None, model: str | None, brand: Brand
) -> None:
    push_lock = _named_push_lock(
        "aa:bb:cc:dd:ee:60", always_connected=False, brand=paired
    )
    if model is not None:
        push_lock._lock_info = _lock_info(model)
    assert push_lock.brand is brand


@pytest.mark.asyncio
@pytest.mark.usefixtures("background_task_failure_expected")
@pytest.mark.parametrize(
    ("error", "cause"),
    [
        (BleakError("simulated background failure"), "simulated background failure"),
        (AssertionError(), "AssertionError"),
    ],
    ids=["message", "no-message"],
)
async def test_background_task_logs_exception(
    error: Exception, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Background task failures should be logged with the lock name."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    async def boom():
        raise error

    with caplog.at_level("ERROR", logger="yalexs_ble.push"):
        push_lock.background_task(boom())
        (task,) = push_lock._background_tasks
        await asyncio.wait([task])
        await asyncio.sleep(0)  # let the done-callback run

    assert not push_lock._background_tasks
    assert (
        "yalexs_ble.push",
        logging.ERROR,
        f"Test Lock: Background task failed: {cause}",
    ) in caplog.record_tuples


@pytest.mark.asyncio
async def test_background_task_cancellation_not_logged(caplog):
    """Cancelled background tasks should not emit an error log."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    async def long_running():
        await asyncio.sleep(60)

    with caplog.at_level("ERROR", logger="yalexs_ble.push"):
        push_lock.background_task(long_running())
        (task,) = push_lock._background_tasks
        task.cancel()
        await asyncio.wait([task])
        await asyncio.sleep(0)  # let the done-callback run

    assert not push_lock._background_tasks
    assert not any(
        "Background task failed" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_background_task_success_not_logged(caplog):
    """Successful background tasks should not emit an error log."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    async def ok():
        return None

    with caplog.at_level("ERROR", logger="yalexs_ble.push"):
        push_lock.background_task(ok())
        (task,) = push_lock._background_tasks
        await asyncio.wait([task])
        await asyncio.sleep(0)  # let the done-callback run

    assert not push_lock._background_tasks
    assert not any(
        "Background task failed" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_background_task_done_callback_is_idempotent():
    """_on_background_task_done should tolerate being called for an absent task."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    async def ok():
        return None

    push_lock.background_task(ok())
    (task,) = push_lock._background_tasks
    await asyncio.wait([task])
    assert task.done()  # exception() below requires a finished task

    push_lock._on_background_task_done(task)
    push_lock._on_background_task_done(task)
    assert task not in push_lock._background_tasks


@pytest.mark.asyncio
async def test_update_continues_after_battery_timeout():
    """_update polls the door and lock status after a battery poll timeout."""

    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    # Mock lock that times out on battery()
    mock_lock = MagicMock()
    mock_lock.lock_info = AsyncMock(return_value=TEST_LOCK_INFO)

    # Battery times out
    mock_lock.battery = AsyncMock(side_effect=TimeoutError("Battery timeout"))

    # But other calls succeed
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)

    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True

    # Mock advertisement_data for connection_info
    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        # Should NOT raise exception
        await push_lock._update()

        # Battery call was attempted
        mock_lock.battery.assert_called_once()

        # Other status calls still happened
        mock_lock.door_status.assert_called_once()
        mock_lock.lock_status.assert_called_once()

        # The display has valid lock/door (from the successful calls)
        assert push_lock.lock_status == LockStatus.LOCKED
        assert push_lock.door_status == DoorStatus.CLOSED

        # Battery should be None since it timed out
        assert push_lock.battery is None


@pytest.mark.asyncio
async def test_poll_battery_skipped_on_non_reporting_model() -> None:
    """A model that never answers battery requests is not polled at all."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    # Suffixed variant: prefix matching must still recognise it.
    push_lock._lock_info = _lock_info("SL-103-EU")
    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()

    assert await push_lock._poll_battery(mock_lock) is False
    mock_lock.battery.assert_not_called()


@pytest.mark.asyncio
async def test_poll_battery_cooldown_skip(caplog: pytest.LogCaptureFixture) -> None:
    """Test that _poll_battery skips when on cooldown."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._lock_info = TEST_LOCK_INFO

    # Set cooldown to 5 seconds in the future
    push_lock._earliest_battery_attempt_time = time.monotonic() + 5.0

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()

    # Call _poll_battery
    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        made_request = await push_lock._poll_battery(mock_lock)

    # Should skip the request
    assert made_request is False
    mock_lock.battery.assert_not_called()
    # The message names only the cooldown; the gate cannot know what armed it.
    # Asserted up to the fixed prefix, since the remaining seconds vary.
    assert "Skipping battery request; not asking again for" in caplog.text
    # Nothing was published
    assert push_lock.battery is None


@pytest.mark.asyncio
async def test_poll_battery_success():
    """Test that _poll_battery fetches battery and arms no cooldown."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._lock_info = TEST_LOCK_INFO

    # A cooldown from an earlier failure, already lapsed, so the gate lets
    # this poll through.
    lapsed_cooldown = time.monotonic() - 1.0
    push_lock._earliest_battery_attempt_time = lapsed_cooldown

    mock_lock = MagicMock()
    battery_state = BatteryState(voltage=6.0, percentage=80)
    mock_lock.battery = publishing_read(push_lock, battery_state)

    made_request = await push_lock._poll_battery(mock_lock)

    # Should make the request
    assert made_request is True
    mock_lock.battery.assert_called_once()

    # The lock's answering frame put the reading on display.
    assert push_lock.battery == battery_state
    assert push_lock.auth is not None
    assert push_lock.auth.successful is True

    # A reading the lock answered with leaves the lapsed deadline untouched,
    # so nothing here can wipe a cooldown armed while the read was in flight.
    assert push_lock._earliest_battery_attempt_time == lapsed_cooldown


@pytest.mark.asyncio
async def test_poll_battery_bleak_error():
    """Test that _poll_battery handles BleakError gracefully."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._lock_info = TEST_LOCK_INFO

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock(side_effect=BleakError("Connection failed"))

    # Call _poll_battery
    made_request = await push_lock._poll_battery(mock_lock)

    # Should make the request
    assert made_request is True
    mock_lock.battery.assert_called_once()

    # Nothing was published (error was logged but not raised)
    assert push_lock.battery is None

    # Cooldown should NOT be set (only TimeoutError sets cooldown)
    assert push_lock._earliest_battery_attempt_time == NEVER_TIME


@pytest.mark.asyncio
async def test_poll_battery_bleak_dbus_error():
    """Test that _poll_battery handles BleakDBusError gracefully."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._lock_info = TEST_LOCK_INFO

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock(
        side_effect=BleakDBusError("DBus error", "error body")
    )

    # Call _poll_battery
    made_request = await push_lock._poll_battery(mock_lock)

    # Should make the request
    assert made_request is True
    mock_lock.battery.assert_called_once()

    # Nothing was published (error was logged but not raised)
    assert push_lock.battery is None

    # Cooldown should NOT be set (only TimeoutError sets cooldown)
    assert push_lock._earliest_battery_attempt_time == NEVER_TIME


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "delivered", "expected"),
    [
        (
            (LockStatus.UNKNOWN, DoorStatus.UNKNOWN),
            [[LockStatus.LOCKED, DoorStatus.CLOSED]],
            (LockStatus.LOCKED, DoorStatus.CLOSED, None),
        ),
        (
            (LockStatus.LOCKED, DoorStatus.CLOSED),
            [
                [LockStatus.UNLOCKED, DoorStatus.OPENED],
                [BatteryState(voltage=6.0, percentage=80)],
            ],
            (
                LockStatus.UNLOCKED,
                DoorStatus.OPENED,
                BatteryState(voltage=6.0, percentage=80),
            ),
        ),
    ],
    ids=["from_unknown", "from_a_real_value"],
)
async def test_a_value_delivered_mid_cycle_survives_the_cycle(
    start: tuple[LockStatus, DoorStatus],
    delivered: list[list[LockStateValue]],
    expected: tuple[LockStatus, DoorStatus, BatteryState | None],
) -> None:
    """A value the notify path delivers mid-cycle is the one the cycle ends with."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:ff")
    push_lock._lock_state = _known_state(*start)
    mock_lock = MagicMock()

    # _seen_this_session holds all three types, so the cycle polls nothing of its own.
    push_lock._seen_this_session.update({LockStatus, DoorStatus, BatteryState})

    # Gate the connect step so the change can be delivered mid-cycle.
    connect_in_progress = asyncio.Event()
    allow_the_cycle_to_continue = asyncio.Event()

    async def ensure_connected() -> MagicMock:
        connect_in_progress.set()
        await allow_the_cycle_to_continue.wait()
        return mock_lock

    with patch.object(push_lock, "_ensure_connected", ensure_connected):
        update_task = asyncio.create_task(push_lock._update())

        await connect_in_progress.wait()
        for states in delivered:
            push_lock._update_any_state(states)
        allow_the_cycle_to_continue.set()

        await update_task

    assert (push_lock.lock_status, push_lock.door_status, push_lock.battery) == expected


@pytest.mark.asyncio
async def test_update_continues_when_lock_info_probe_fails() -> None:
    """Test that _update() proceeds with defaults when lock_info() raises."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._running = True

    mock_lock = MagicMock()
    mock_lock.lock_info = AsyncMock(side_effect=TimeoutError("probe timed out"))
    mock_lock.battery = publishing_read(
        push_lock, BatteryState(voltage=6.0, percentage=80)
    )
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)

    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()

    # lock_info was attempted
    mock_lock.lock_info.assert_called_once()

    # Update still completed with real data
    assert push_lock.lock_status == LockStatus.LOCKED

    # door_status not called because model="" makes door_sense=False
    mock_lock.door_status.assert_not_called()
    assert push_lock.door_status == DoorStatus.UNKNOWN

    # Defaults were used for lock_info, serial falls back to MAC address
    assert push_lock._lock_info is not None
    assert push_lock._lock_info.model == ""
    assert push_lock._lock_info.serial == "aa:bb:cc:dd:ee:ff"
    assert push_lock._lock_info.door_sense is False


@pytest.mark.asyncio
async def test_update_continues_when_lock_info_probe_bleak_error() -> None:
    """Test that _update() proceeds with defaults when lock_info() raises BleakError."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._running = True

    mock_lock = MagicMock()
    mock_lock.lock_info = AsyncMock(
        side_effect=BleakError("connection dropped during probe")
    )
    mock_lock.battery = publishing_read(
        push_lock, BatteryState(voltage=6.0, percentage=80)
    )
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)

    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()

    assert push_lock.lock_status == LockStatus.LOCKED
    assert push_lock._lock_info is not None
    assert push_lock._lock_info.manufacturer == "Unknown"
    assert push_lock._lock_info.serial == "aa:bb:cc:dd:ee:ff"
    assert push_lock._lock_info.door_sense is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(TimeoutError(), "TimeoutError"), (TimeoutError("no answer"), "no answer")],
    ids=["no-message", "message"],
)
async def test_a_lock_info_probe_that_fails_names_its_cause(
    error: TimeoutError, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A lock info probe that fails logs its cause at WARNING."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:ff", always_connected=False)
    mock_lock = MagicMock(lock_info=AsyncMock(side_effect=error))

    await push_lock._probe_lock_info(mock_lock)

    assert (
        "yalexs_ble.push",
        logging.WARNING,
        f"Test Lock: Failed to probe lock info ({cause}), continuing with defaults",
    ) in caplog.record_tuples


@pytest.mark.asyncio
async def test_update_sets_slow_connection_params_when_always_connected():
    """Test _update() sets slow BLE connection params when always connected."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"
    push_lock._running = True

    mock_client = MagicMock()
    mock_client.set_connection_params = AsyncMock()

    mock_lock = MagicMock()
    mock_lock.client = mock_client
    mock_lock.battery = publishing_read(
        push_lock, BatteryState(voltage=5.5, percentage=95)
    )
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)

    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()

    mock_client.set_connection_params.assert_called_once_with(
        SLOW_MIN_INTERVAL, SLOW_MAX_INTERVAL, SLOW_LATENCY, SLOW_TIMEOUT
    )


def test_slow_connection_params_are_latency_based():
    """Slow mode must idle via peripheral latency, not a long interval.

    A long min == max interval throttles notification delivery (one frame per
    two connection events), so an operation's reply cannot drain before the
    next command is written. The idle duty cycle has to come from latency
    while the base interval stays short.
    """
    # Short base interval so notifications drain quickly once latency drops.
    assert SLOW_MAX_INTERVAL * 1.25 <= 50  # ms
    assert SLOW_MIN_INTERVAL == SLOW_MAX_INTERVAL
    # Idle wake-up is ~500ms, which is where the battery saving comes from.
    assert 400 <= (1 + SLOW_LATENCY) * SLOW_MAX_INTERVAL * 1.25 <= 600  # ms
    # Core spec: supervision timeout > (1 + latency) * max_interval * 2.
    assert SLOW_TIMEOUT * 10 > (1 + SLOW_LATENCY) * SLOW_MAX_INTERVAL * 1.25 * 2


@pytest.mark.asyncio
async def test_update_does_not_set_connection_params_when_not_always_connected():
    """Test _update() skips connection params when not always connected."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._running = True

    mock_client = MagicMock()
    mock_client.set_connection_params = AsyncMock()

    mock_lock = MagicMock()
    mock_lock.client = mock_client
    mock_lock.battery = publishing_read(
        push_lock, BatteryState(voltage=5.5, percentage=95)
    )
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)

    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()

    mock_client.set_connection_params.assert_not_called()


@pytest.mark.asyncio
async def test_update_handles_connection_params_failure():
    """Test that _update() continues even if set_connection_params fails."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"
    push_lock._running = True

    mock_client = MagicMock()
    mock_client.set_connection_params = AsyncMock(
        side_effect=BleakError("Failed to set params")
    )

    mock_lock = MagicMock()
    mock_lock.client = mock_client
    mock_lock.battery = publishing_read(
        push_lock, BatteryState(voltage=5.5, percentage=95)
    )
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)

    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        # Should NOT raise even though set_connection_params failed
        await push_lock._update()

    assert push_lock.lock_status == LockStatus.LOCKED
    mock_client.set_connection_params.assert_called_once()


@pytest.mark.asyncio
async def test_battery_refresh_clears_seen_and_repoll_when_due():
    """In always_connected mode, _update() should evict BatteryState from
    _seen_this_session and re-poll battery once BATTERY_REFRESH_INTERVAL
    has elapsed since the last refresh."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"

    battery_state = BatteryState(voltage=4.0, percentage=90)
    mock_lock = MagicMock()
    mock_lock.battery = publishing_read(push_lock, battery_state)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.client = MagicMock()
    mock_lock.client.set_connection_params = AsyncMock()

    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )
    push_lock._running = True

    # Simulate battery already polled this session
    push_lock._seen_this_session.add(BatteryState)

    # Set the refresh deadline in the past so a refresh is due
    push_lock._next_battery_refresh_time = time.monotonic() - 1.0
    before_update = time.monotonic()

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()

    # Battery should have been re-polled
    mock_lock.battery.assert_called_once()
    assert push_lock.battery == battery_state
    # Deadline should have been pushed out a full interval from the poll
    assert (
        push_lock._next_battery_refresh_time >= before_update + BATTERY_REFRESH_INTERVAL
    )


@pytest.mark.asyncio
async def test_battery_refresh_not_due_skips_repoll():
    """In always_connected mode, _update() should NOT re-poll battery when
    BATTERY_REFRESH_INTERVAL has not yet elapsed."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.client = MagicMock()
    mock_lock.client.set_connection_params = AsyncMock()

    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )
    push_lock._running = True

    # Simulate battery already polled this session
    push_lock._seen_this_session.add(BatteryState)

    # Set the refresh deadline in the future — not yet due
    push_lock._next_battery_refresh_time = time.monotonic() + BATTERY_REFRESH_INTERVAL

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()

    # Battery should NOT have been re-polled
    mock_lock.battery.assert_not_called()


@pytest.mark.asyncio
async def test_battery_refresh_does_not_fire_when_not_always_connected():
    """The periodic battery refresh must not affect non-always-connected locks.
    In normal mode _seen_this_session clears on each new connection, so battery
    is polled naturally and the interval guard must stay dormant."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.client = MagicMock()
    mock_lock.client.set_connection_params = AsyncMock()

    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = AdvertisementData(
        local_name="Test Lock",
        service_data={},
        service_uuids=[],
        rssi=-50,
        manufacturer_data={},
        platform_data=(),
        tx_power=0,
    )
    push_lock._running = True

    # Simulate battery already seen and a refresh deadline in the past
    push_lock._seen_this_session.add(BatteryState)
    refresh_deadline = time.monotonic() - 1.0
    push_lock._next_battery_refresh_time = refresh_deadline

    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()

    # Refresh block should not have fired — battery skipped because it is
    # in _seen_this_session and always_connected is False
    mock_lock.battery.assert_not_called()
    # Deadline must not have been touched
    assert push_lock._next_battery_refresh_time == refresh_deadline


@pytest.mark.asyncio
async def test_battery_refresh_due_but_on_cooldown_does_not_evict():
    """A refresh that comes due while the battery cooldown is active must not
    evict BatteryState or poll early. The cooldown gate precedes eviction, so
    BatteryState stays in _seen_this_session and the deadline is untouched until
    a later cycle (after cooldown) can actually re-poll — never an early poll."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:ff",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"
    push_lock._lock_info = TEST_LOCK_INFO

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()

    # Battery already polled this session and the refresh is due...
    push_lock._seen_this_session.add(BatteryState)
    refresh_deadline = time.monotonic() - 1.0
    push_lock._next_battery_refresh_time = refresh_deadline
    # ...but a prior timeout left the battery cooldown active.
    push_lock._earliest_battery_attempt_time = time.monotonic() + 100.0

    made_request = await push_lock._poll_battery(mock_lock)

    # Cooldown gate wins: no poll, no eviction, deadline untouched.
    assert made_request is False
    mock_lock.battery.assert_not_called()
    assert BatteryState in push_lock._seen_this_session
    assert push_lock._next_battery_refresh_time == refresh_deadline
    assert push_lock.battery is None


@pytest.mark.asyncio
async def test_disconnected_callback_schedules_reconnect_when_always_connected() -> (
    None
):
    """Disconnect callback schedules keep-alive when always_connected and auth ok."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:01",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"
    push_lock._running = True
    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)

    with patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule:
        push_lock._disconnected_callback()

    schedule.assert_called_once_with(0.0)


@pytest.mark.asyncio
async def test_disconnected_callback_skips_reconnect_after_auth_failures() -> None:
    """Disconnect callback skips keep-alive when auth has failed enough times."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:02",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"
    for _ in range(AUTH_FAILURE_TO_START_REAUTH):
        _AUTH_FAILURE_HISTORY.auth_failed(push_lock.address)

    try:
        with patch.object(
            push_lock, "_schedule_future_update_with_debounce"
        ) as schedule:
            push_lock._disconnected_callback()
        schedule.assert_not_called()
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)


@pytest.mark.asyncio
async def test_disconnected_callback_noop_when_not_always_connected() -> None:
    """Disconnect callback does nothing in non-always-connected mode."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:03",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    with patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule:
        push_lock._disconnected_callback()

    schedule.assert_not_called()


@pytest.mark.asyncio
async def test_keep_alive_only_rearms_when_not_always_connected() -> None:
    """Keep-alive only schedules its next tick when not always_connected."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:04",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    with (
        patch.object(push_lock, "_schedule_future_update") as mock_schedule_update,
        patch.object(push_lock, "_schedule_next_keep_alive") as mock_next_keep_alive,
    ):
        push_lock._keep_alive()

    mock_schedule_update.assert_not_called()
    mock_next_keep_alive.assert_called_once_with(KEEP_ALIVE_TIME)


@pytest.mark.asyncio
async def test_keep_alive_schedules_update_and_next_when_always_connected() -> None:
    """Keep-alive schedules update and next keep-alive when always_connected."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:05",
        key="0800200c9a66",
        key_index=1,
        always_connected=True,
    )
    push_lock._name = "Test Lock"

    with (
        patch.object(push_lock, "_schedule_future_update") as mock_schedule_update,
        patch.object(push_lock, "_schedule_next_keep_alive") as mock_next_keep_alive,
    ):
        push_lock._keep_alive()

    mock_schedule_update.assert_called_once_with(0)
    mock_next_keep_alive.assert_called_once()


def _connected_always_on_lock(
    address: str, model: str = "ASL-03", options: dict[str, bool | None] | None = None
) -> PushLock:
    """A connected always-connected lock, last asked 24 s ago, with lock info."""
    push_lock = _named_push_lock(address, always_connected=True)
    if options is not None:
        push_lock.configure(options)
    push_lock._running = True
    push_lock._lock_info = LockInfo("August", model, "12345", "1.0")
    push_lock._client = MagicMock(is_connected=True)
    push_lock._last_operation_complete_time = time.monotonic() - 24.0
    return push_lock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "battery_cooldown", "options", "reads"),
    [
        ("ASL-03", False, None, (1, 0, 0)),
        ("SL-103", False, None, (0, 1, 0)),
        ("ASL-03", True, None, (0, 1, 0)),
        ("ASL-02", True, None, (0, 0, 0)),
        ("ASL-03", True, {"door_sense": False}, (0, 0, 0)),
        ("ASL-02", True, {"door_sense": True}, (0, 0, 0)),
        ("", True, {"door_sense": True}, (0, 1, 0)),
        ("ASL-03", False, {"battery_reporting": False}, (0, 1, 0)),
    ],
    ids=[
        "battery",
        "door-on-a-model-without-a-battery-read",
        "door-while-the-battery-cools-down",
        "nothing-without-a-door-sense-in-the-cooldown",
        "nothing-with-door-sense-off-in-the-cooldown",
        "nothing-with-door-sense-on-for-a-listed-model",
        "door-with-door-sense-on-for-an-empty-model",
        "door-with-battery-reporting-off",
    ],
)
async def test_keep_alive_under_the_floor_sends_a_read_the_floor_allows(
    model: str,
    battery_cooldown: bool,
    options: dict[str, bool | None] | None,
    reads: tuple[int, int, int],
) -> None:
    """A keep-alive the floor would starve reads the battery or door, not the status."""
    push_lock = _connected_always_on_lock("aa:bb:cc:dd:ee:07", model, options)
    if battery_cooldown:
        push_lock._earliest_battery_attempt_time = time.monotonic() + 100.0
    mock_lock = MagicMock(
        battery=AsyncMock(), door_status=AsyncMock(), lock_status=AsyncMock()
    )
    push_lock._hold_update()

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        push_lock._keep_alive()
        await asyncio.gather(*push_lock._background_tasks)

    assert (
        mock_lock.battery.await_count,
        mock_lock.door_status.await_count,
        mock_lock.lock_status.await_count,
    ) == reads
    # A read sent counts as the last request; none sent leaves it where it was.
    since_last_request = time.monotonic() - push_lock._last_operation_complete_time
    assert (since_last_request < 1.0) is any(reads)
    # The status poll itself waits for the floor.
    handle = push_lock._cancel_deferred_update
    assert handle is not None
    assert handle.when() - push_lock.loop.time() == pytest.approx(
        LOCK_STALE_STATE_DEBOUNCE_DELAY, abs=0.5
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last_request_ago", [None, 10.0], ids=["no-floor", "floor-ends-inside-the-cutoff"]
)
async def test_keep_alive_sends_no_extra_read_when_the_cycle_makes_the_cutoff(
    last_request_ago: float | None,
) -> None:
    """The keep-alive leaves every read to its cycle unless the floor outlasts it."""
    push_lock = _connected_always_on_lock("aa:bb:cc:dd:ee:08")
    if last_request_ago is not None:
        push_lock._last_operation_complete_time = time.monotonic() - last_request_ago
        push_lock._hold_update()
    with patch.object(push_lock, "_ensure_connected", AsyncMock()) as ensure:
        push_lock._keep_alive()
        await asyncio.gather(*push_lock._background_tasks)
    ensure.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("background_task_failure_expected")
async def test_a_bug_in_the_keep_alive_read_is_not_hidden(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only link and protocol failures are contained; a bug reaches the task handler."""
    push_lock = _connected_always_on_lock("aa:bb:cc:dd:ee:0c")
    push_lock._hold_update()
    mock_lock = MagicMock(battery=AsyncMock(side_effect=TypeError("bug")))
    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        caplog.at_level("ERROR", logger="yalexs_ble.push"),
    ):
        push_lock._keep_alive()
        await asyncio.gather(*push_lock._background_tasks, return_exceptions=True)
    assert "Background task failed" in caplog.text


@pytest.mark.asyncio
async def test_keep_alive_read_waits_for_the_lock_info() -> None:
    """Without lock info nothing says which read is safe, so none is sent."""
    push_lock = _connected_always_on_lock("aa:bb:cc:dd:ee:0b")
    push_lock._lock_info = None
    push_lock._hold_update()
    mock_lock = MagicMock(battery=AsyncMock(), door_status=AsyncMock())
    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        push_lock._keep_alive()
        await asyncio.gather(*push_lock._background_tasks)
    mock_lock.battery.assert_not_awaited()
    mock_lock.door_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_keep_alive_read_stands_down_once_a_request_proved_the_link() -> None:
    """A read queued behind an operation is dropped once the exit refreshed the link."""
    push_lock = _connected_always_on_lock("aa:bb:cc:dd:ee:0a")
    push_lock._hold_update()
    with patch.object(push_lock, "_ensure_connected", AsyncMock()) as ensure:
        async with push_lock._operation_lock:
            push_lock._keep_alive()
            # As the operation's exit records its last request.
            push_lock._last_operation_complete_time = time.monotonic()
        await asyncio.gather(*push_lock._background_tasks)
    ensure.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "read", "error", "cause"),
    [
        ("ASL-03", "battery", DisconnectedError("link dropped"), "link dropped"),
        ("SL-103", "door_status", BleakError("gone"), "gone"),
        ("ASL-03", "battery", EOFError(), "EOFError"),
    ],
    ids=["battery", "door", "no-message"],
)
async def test_keep_alive_read_yields_to_a_disconnect_and_contains_a_failure(
    model: str,
    read: str,
    error: Exception,
    cause: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The read is skipped once the link dropped, and a failing read only logs."""
    push_lock = _connected_always_on_lock("aa:bb:cc:dd:ee:09", model)
    client = cast(MagicMock, push_lock._client)
    mock_lock = MagicMock(**{read: AsyncMock(side_effect=error)})
    push_lock._hold_update()

    connected = patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    )
    with connected:
        async with push_lock._operation_lock:
            push_lock._keep_alive()
            client.is_connected = False
        await asyncio.gather(*push_lock._background_tasks)
        getattr(mock_lock, read).assert_not_awaited()

        client.is_connected = True
        with caplog.at_level("DEBUG", logger="yalexs_ble.push"):
            push_lock._keep_alive()
            await asyncio.gather(*push_lock._background_tasks)

    getattr(mock_lock, read).assert_awaited_once()
    assert (
        "yalexs_ble.push",
        logging.DEBUG,
        f"Test Lock: Keep-alive status poll failed: {cause}",
    ) in caplog.record_tuples
    assert "Background task failed" not in caplog.text


@pytest.mark.asyncio
async def test_disconnect_with_timer_skips_when_operation_lock_held() -> None:
    """Disconnect timer reschedules itself when an operation is in progress."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:06",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    async with push_lock._operation_lock:
        with (
            patch.object(push_lock, "_reset_disconnect_timer") as mock_reset,
            patch.object(push_lock, "background_task") as mock_bg,
        ):
            push_lock._disconnect_with_timer(5.0)

    mock_reset.assert_called_once()
    mock_bg.assert_not_called()


@pytest.mark.asyncio
async def test_disconnect_with_timer_runs_deferred_update_when_pending() -> None:
    """Disconnect timer cancels future update and runs it when one is pending."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:07",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    # Simulate a pending deferred update without actually scheduling on the loop
    push_lock._cancel_deferred_update = MagicMock()

    with (
        patch.object(push_lock, "_reset_disconnect_timer") as mock_reset,
        patch.object(push_lock, "_cancel_future_update") as mock_cancel_future,
        patch.object(push_lock, "_deferred_update") as mock_deferred,
        patch.object(push_lock, "background_task") as mock_bg,
    ):
        push_lock._disconnect_with_timer(5.0)

    mock_reset.assert_called_once()
    mock_cancel_future.assert_called_once()
    mock_deferred.assert_called_once()
    mock_bg.assert_not_called()


@pytest.mark.asyncio
async def test_disconnect_with_timer_triggers_disconnect_when_idle() -> None:
    """Disconnect timer schedules a forced disconnect when idle."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:08",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    with (
        patch.object(push_lock, "_cancel_disconnect_timer") as mock_cancel,
        patch.object(push_lock, "background_task") as mock_bg,
    ):
        push_lock._disconnect_with_timer(5.0)
        # Close the coroutine that would have been scheduled, to avoid
        # an unawaited-coroutine warning at GC time.
        (coro,), _ = mock_bg.call_args
        coro.close()

    mock_cancel.assert_called_once()
    mock_bg.assert_called_once()


@pytest.mark.asyncio
async def test_async_handle_disconnected_skips_when_connect_in_progress() -> None:
    """Handle-disconnected returns early when a connect is in progress."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:09",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    async with push_lock._connect_lock:
        with (
            patch.object(push_lock, "_cancel_disconnect_timer") as mock_cancel,
            patch.object(
                push_lock, "_execute_disconnect", new_callable=AsyncMock
            ) as mock_disconnect,
        ):
            await push_lock._async_handle_disconnected(RuntimeError("boom"))

    mock_cancel.assert_not_called()
    mock_disconnect.assert_not_called()


@pytest.mark.asyncio
async def test_async_handle_disconnected_executes_disconnect_when_idle() -> None:
    """Handle-disconnected runs full cleanup when no connect is in progress."""
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:0a",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"

    with (
        patch.object(push_lock, "_cancel_disconnect_timer") as mock_cancel,
        patch.object(
            push_lock, "_execute_disconnect", new_callable=AsyncMock
        ) as mock_disconnect,
    ):
        await push_lock._async_handle_disconnected(RuntimeError("boom"))

    mock_cancel.assert_called_once()
    mock_disconnect.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(TimeoutError(), "TimeoutError"), (TimeoutError("no answer"), "no answer")],
    ids=["no-message", "message"],
)
async def test_an_unanswered_status_poll_names_its_cause_in_each_disconnect_line(
    error: TimeoutError, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A status poll that times out logs each cleanup with its cause."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:2a", always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    mock_lock = _answering_lock(push_lock)
    mock_lock.lock_status = AsyncMock(side_effect=error)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", return_value=mock_lock),
        pytest.raises(TimeoutError),
    ):
        await push_lock._update()

    assert [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if "Disconnected due to" in r.getMessage()
    ] == [
        (logging.DEBUG, f"Test Lock: Disconnected due to {cause}, cleaning up")
    ] * DEFAULT_ATTEMPTS


@pytest.mark.asyncio
async def test_a_canceled_connect_names_cancelled_error_in_its_disconnect_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A connect canceled with no message logs CancelledError as its cause."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:2b", always_connected=False)
    link = MagicMock(
        connect=AsyncMock(side_effect=asyncio.CancelledError()),
        disconnect=AsyncMock(),
    )

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_get_lock_instance", return_value=link),
        pytest.raises(asyncio.CancelledError),
    ):
        await push_lock._ensure_connected()

    assert (
        "yalexs_ble.push",
        logging.DEBUG,
        "Test Lock: Failed to connect due to CancelledError, forcing disconnect",
    ) in caplog.record_tuples


class _MockRetryLock:
    """Minimal PushLock surface needed by retry_bluetooth_connection_error."""

    def __init__(self) -> None:
        self.address = "aa:bb:cc:dd:ee:ff"
        self._async_handle_disconnected = AsyncMock()

    @property
    def name(self) -> str:
        return "lock"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        BleakDBusError("org.bluez.Error.Failed", []),
        DisconnectedError("disconnected"),
        BleakError("bleak error"),
        TimeoutError(),
        ResponseError("response"),
    ],
)
async def test_retry_eventually_succeeds_for_all_retryable_exceptions(
    exc: Exception,
) -> None:
    """All retryable exceptions get retried, then succeed on a later attempt."""
    lock = _MockRetryLock()
    calls = 0

    @retry_bluetooth_connection_error
    async def op(self):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise exc
        return "ok"

    with patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()):
        result = await op(lock)

    assert result == "ok"
    assert calls == 2
    lock._async_handle_disconnected.assert_awaited_once_with(exc)


@pytest.mark.asyncio
async def test_retry_disconnected_error_reraised_unchanged_at_max_attempts() -> None:
    """DisconnectedError is not a BleakError, so it re-raises unchanged."""
    lock = _MockRetryLock()
    err = DisconnectedError("gone")

    @retry_bluetooth_connection_error
    async def op(self):
        raise err

    with (
        patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()),
        pytest.raises(DisconnectedError) as exc_info,
    ):
        await op(lock)

    assert exc_info.value is err
    # Called once per attempt.
    assert lock._async_handle_disconnected.await_count == DEFAULT_ATTEMPTS


@pytest.mark.asyncio
async def test_retry_disconnect_bleak_error_converted_to_disconnected_error() -> None:
    """A BleakError that reads as a disconnect converts to DisconnectedError."""
    lock = _MockRetryLock()
    err = BleakError("device disconnected")

    @retry_bluetooth_connection_error
    async def op(self):
        raise err

    with (
        patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()),
        pytest.raises(DisconnectedError) as exc_info,
    ):
        await op(lock)

    assert exc_info.value.__cause__ is err
    assert lock._async_handle_disconnected.await_count == DEFAULT_ATTEMPTS


@pytest.mark.asyncio
async def test_retry_bleak_error_raises_at_max_attempts() -> None:
    """Non-disconnect retryable exceptions propagate their original type."""
    lock = _MockRetryLock()
    err = BleakError("nope")

    @retry_bluetooth_connection_error
    async def op(self):
        raise err

    with (
        patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()),
        pytest.raises(BleakError),
    ):
        await op(lock)

    assert lock._async_handle_disconnected.await_count == DEFAULT_ATTEMPTS


@pytest.mark.asyncio
async def test_retry_backoff_exceptions_sleep_between_attempts() -> None:
    """RETRY_BACKOFF_EXCEPTIONS pause 0.25s between retries; others do not."""
    lock = _MockRetryLock()

    @retry_bluetooth_connection_error
    async def op_backoff(self):
        raise BleakDBusError("org.bluez.Error.Failed", [])

    @retry_bluetooth_connection_error
    async def op_nobackoff(self):
        raise TimeoutError

    with patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()) as sleep_mock:
        with pytest.raises(BleakError):
            await op_backoff(lock)
        backoff_calls = list(sleep_mock.await_args_list)

    # Sleeps happen only between non-final attempts.
    assert backoff_calls == [call(0.25)] * (DEFAULT_ATTEMPTS - 1)

    lock2 = _MockRetryLock()
    with patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()) as sleep_mock:
        with pytest.raises(TimeoutError):
            await op_nobackoff(lock2)
        assert sleep_mock.await_args_list == []


@pytest.mark.asyncio
async def test_an_update_under_a_recent_jam_uses_every_attempt() -> None:
    """An update cycle under a jam the lock just reported uses every attempt."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:b4")
    push_lock._update_any_state([LockStatus.JAMMED])
    connect = AsyncMock(side_effect=DisconnectedError("dropped"))

    with (
        patch.object(push_lock, "_ensure_connected", connect),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        patch.object(push_lock, "_schedule_future_update_with_debounce"),
    ):
        await push_lock._execute_deferred_update()

    assert push_lock.lock_status == LockStatus.JAMMED
    assert connect.await_count == DEFAULT_ATTEMPTS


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


@pytest.mark.asyncio
async def test_update_any_state_auth_change_is_applied() -> None:
    """An AuthState change through _update_any_state updates the auth field."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:29", always_connected=False)
    assert push_lock._get_current_state().auth is None

    push_lock._update_any_state([AuthState(successful=True)])

    assert push_lock.auth == AuthState(successful=True)


@pytest.mark.asyncio
async def test_a_door_status_timeout_ends_the_cycle_before_the_lock_status_poll() -> (
    None
):
    """A door status poll timeout propagates out of _update and no later poll runs."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:28", always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    mock_lock = _answering_lock(push_lock)
    mock_lock.door_status = AsyncMock(side_effect=TimeoutError)

    with (
        patch.object(push_lock, "_ensure_connected", return_value=mock_lock),
        pytest.raises(TimeoutError),
    ):
        await push_lock._update()

    mock_lock.lock_status.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(TimeoutError(), "TimeoutError"), (TimeoutError("no answer"), "no answer")],
    ids=["no-message", "message"],
)
async def test_a_battery_request_that_times_out_names_its_cause(
    error: TimeoutError, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A battery request that times out logs its cause at INFO."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:9b", always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    mock_lock = MagicMock(battery=AsyncMock(side_effect=error))

    with caplog.at_level(logging.INFO, logger="yalexs_ble.push"):
        assert await push_lock._poll_battery(mock_lock) is True

    assert (
        "yalexs_ble.push",
        logging.INFO,
        f"Test Lock: Battery request timed out ({cause}), will retry in "
        f"{BATTERY_TIMEOUT_COOLDOWN} seconds. Continuing with other updates.",
    ) in caplog.record_tuples


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(BleakError(), "BleakError"), (BleakError("no link"), "no link")],
    ids=["no-message", "message"],
)
async def test_a_battery_request_that_fails_names_its_cause(
    error: BleakError, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A battery request that fails logs its cause at DEBUG."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:9b", always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    mock_lock = MagicMock(battery=AsyncMock(side_effect=error))

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        assert await push_lock._poll_battery(mock_lock) is True

    assert (
        "yalexs_ble.push",
        logging.DEBUG,
        f"Test Lock: Battery request failed ({cause}), continuing with other updates.",
    ) in caplog.record_tuples


@pytest.mark.asyncio
async def test_poll_battery_skips_models_without_battery_support() -> None:
    """A model on the no-battery-support list is never asked for a reading."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:19", always_connected=False)
    push_lock._lock_info = LockInfo(
        manufacturer="Yale",
        model="SL-103",
        serial="12345",
        firmware="2.0.0",
    )

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()

    assert await push_lock._poll_battery(mock_lock) is False
    mock_lock.battery.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("voltage", [2.5, 3.0])
async def test_impossible_battery_voltage_is_refused_and_surfaced(
    caplog: pytest.LogCaptureFixture, voltage: float
) -> None:
    """A reading at or below 3.0 V is refused, reported, and starts the cooldown.

    The 3.0 V threshold is upstream's; the warning and the cooldown armed
    at the refusal are what this change adds.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:15", always_connected=False)

    earliest = time.monotonic() + BATTERY_TIMEOUT_COOLDOWN
    with caplog.at_level(logging.WARNING, logger="yalexs_ble.push"):
        push_lock._update_any_state([BatteryState(voltage=voltage, percentage=0)])

    assert push_lock.battery is None
    assert caplog.records[0].getMessage() == (
        f"Test Lock: Battery voltage is impossible: {voltage}"
    )
    # Warning, not error: the lock behaved unexpectedly, the host did not fail.
    assert caplog.records[0].levelno == logging.WARNING
    # A refused reading must not suppress the next poll.
    assert BatteryState not in push_lock._seen_this_session
    # The cooldown is armed here, where the reading is thrown away.
    assert push_lock._earliest_battery_attempt_time >= earliest


@pytest.mark.asyncio
async def test_a_refused_battery_reading_starts_the_cooldown() -> None:
    """A poll whose reading is refused comes back with the cooldown running.

    The companion to the test above, taken through _poll_battery: the lock's
    answering frame is refused while the read is still awaiting it, so the
    cooldown is already armed when the poll returns.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:34", always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO

    mock_lock = MagicMock()
    mock_lock.battery = publishing_read(
        push_lock, BatteryState(voltage=2.5, percentage=0)
    )

    earliest = time.monotonic() + BATTERY_TIMEOUT_COOLDOWN
    assert await push_lock._poll_battery(mock_lock) is True

    assert push_lock.battery is None
    assert push_lock._earliest_battery_attempt_time >= earliest
    # The cooldown, not BatteryState in _seen_this_session, stops the next ask.
    assert await push_lock._poll_battery(mock_lock) is False
    mock_lock.battery.assert_called_once()


def _real_decoder(push_lock: PushLock) -> Lock:
    """A real Lock decoder feeding push_lock's state callback."""
    return Lock(
        lambda: BLEDevice(push_lock.address, "lock"),
        "0800200c9a66",
        1,
        "Test Lock",
        push_lock._state_callback,
    )


def _real_decoder_pair(address: str) -> tuple[PushLock, Lock]:
    """A PushLock fed by a real Lock decoder rather than a stub."""
    push_lock = _named_push_lock(address, always_connected=False)
    return push_lock, _real_decoder(push_lock)


@pytest.mark.asyncio
async def test_a_battery_frame_reaches_the_display_through_the_real_decoder() -> None:
    """Pin the only route from a battery frame to the display.

    With the fetch return discarded, Lock._parse_state's BATTERY branch is the
    one route between a battery frame from the lock and the published state, so
    this drives a real captured frame through the real decoder into
    _update_any_state rather than stubbing either side.
    """
    push_lock, lock = _real_decoder_pair("aa:bb:cc:dd:ee:17")

    lock._internal_state_callback(bytes.fromhex("bb0200a50f00000079140000000000000200"))

    battery = push_lock.battery
    assert battery is not None
    assert battery.voltage == 5.241
    assert battery.percentage == 28


@pytest.mark.asyncio
async def test_a_door_frame_reaches_the_display_through_the_real_decoder() -> None:
    """Pin the only route from a door status frame to the display.

    door_status() asks for DOOR_ONLY, and with the fetch return discarded that
    branch of Lock._parse_state is the one route between the lock's answering
    frame and the published state, so this drives a real captured frame
    through the real decoder into _update_any_state rather than stubbing
    either side.
    """
    push_lock, lock = _real_decoder_pair("aa:bb:cc:dd:ee:18")

    lock._internal_state_callback(bytes.fromhex("bb0200122e00000003000000000000000000"))

    assert push_lock.door_status is DoorStatus.OPENED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        # Built frames: a LOCK_ONLY status reply for each of the six, a DOOR_AND_LOCK
        # status push, and a LOCK_ONLY reply that holds the unnamed 0x08.
        ("bb020000020000000b000000000000000000", LockStatus.INTEGRATED_OTHER_SYSTEM),
        ("bb020000020000000d000000000000000000", LockStatus.MASTER_CODE_NOT_SET),
        ("bb020000020000000e000000000000000000", LockStatus.DEFAULT_MASTER_CODE_SET),
        ("bb020000020000000f000000000000000000", LockStatus.LOCK_NOT_HANDED),
        ("bb0200000200000010000000000000000000", LockStatus.SHABBAT_MODE),
        ("bb0200000200000011000000000000000000", LockStatus.INTERNAL_FORCED_LOCKED),
        ("bb0200002f0000000d010000000000000000", LockStatus.MASTER_CODE_NOT_SET),
        ("bb0200000200000008000000000000000000", LockStatus.UNKNOWN),
    ],
    ids=[
        "reply_0x0b",
        "reply_0x0d",
        "reply_0x0e",
        "reply_0x0f",
        "reply_0x10",
        "reply_0x11",
        "push_0x0d",
        "reply_0x08",
    ],
)
async def test_a_lock_state_outside_the_status_sets_shows_on_both_locks_and_is_polled(
    caplog: pytest.LogCaptureFixture,
    frame: str,
    expected: LockStatus,
) -> None:
    """A status outside every set shows on both locks and the next cycle polls."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:d1")
    lock = _real_decoder(push_lock)

    with caplog.at_level(logging.INFO, logger="yalexs_ble.lock"):
        lock._internal_state_callback(with_checksum(frame))

    assert (push_lock.lock_status, push_lock.secure_status) == (expected, expected)
    assert ("Unrecognized lock_status_str code" in caplog.text) is (
        expected is LockStatus.UNKNOWN
    )

    push_lock._seen_this_session.update({DoorStatus, BatteryState})
    mock_lock = MagicMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    await _run_update(push_lock, mock_lock)

    mock_lock.lock_status.assert_awaited_once()


def test_lock_status_names_every_vendor_lock_state() -> None:
    """LockStatus has a member for each named lock state and none for 0x08."""
    added = {
        "INTEGRATED_OTHER_SYSTEM": 0x0B,
        "MASTER_CODE_NOT_SET": 0x0D,
        "DEFAULT_MASTER_CODE_SET": 0x0E,
        "LOCK_NOT_HANDED": 0x0F,
        "SHABBAT_MODE": 0x10,
        "INTERNAL_FORCED_LOCKED": 0x11,
    }
    assert {name: LockStatus[name].value for name in added} == added
    assert {status.value for status in LockStatus} == set(range(0x12)) - {0x08}


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [LockStatus.UNKNOWN_01, LockStatus.UNKNOWN_06])
async def test_update_does_not_reconnect_on_a_setup_condition(
    caplog: pytest.LogCaptureFixture,
    reported: LockStatus,
) -> None:
    """A polled 0x01 or 0x06 reaches the display, warns, and forces no reconnect.

    The reconnect that used to answer these two is gone, so the warning is the
    only thing that records the condition. Without it a lock left in
    calibration or polarity discovery is diagnosable from nothing.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:16", always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True

    mock_lock = _answering_lock(push_lock)
    mock_lock.lock_status = publishing_read(push_lock, reported)

    with (
        caplog.at_level(logging.WARNING, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(
            push_lock, "_execute_forced_disconnect", new_callable=AsyncMock
        ) as forced_disconnect,
    ):
        await push_lock._update()
        push_lock._cancel_future_update()

    forced_disconnect.assert_not_awaited()
    assert push_lock.lock_status is reported
    assert "a setup condition that ends at the lock by hand" in caplog.text
    assert str(reported) in caplog.text


@pytest.mark.asyncio
async def test_a_repeated_setup_condition_is_recorded_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A repeated 0x01 is recorded once, not once per frame that carries it.

    The warning sits inside the lock_state.lock != state guard, so a frame
    that repeats the held status records nothing, however many arrive.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:35", always_connected=False)

    with caplog.at_level(logging.WARNING, logger="yalexs_ble.push"):
        push_lock._update_any_state([LockStatus.UNKNOWN_01])
        push_lock._update_any_state([LockStatus.UNKNOWN_01])

    assert push_lock.lock_status is LockStatus.UNKNOWN_01
    assert len(caplog.records) == 1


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


@pytest.mark.parametrize(
    "manufacturer_data",
    [
        # A HomeKit payload that ends before the state number it advertises.
        {APPLE_MFR_ID: bytes([HAP_FIRST_BYTE]) + b"\x00" * 8},
        # One byte short of the state record, which is the boundary the guard
        # turns on: at 14 bytes the unpack still runs off the end.
        {APPLE_MFR_ID: bytes([HAP_FIRST_BYTE]) + b"\x00" * 13},
        # An empty payload under each identifier.
        {APPLE_MFR_ID: b""},
        {YALE_MFR_ID: b""},
        {ASSA_ABLOY_MFR_ID: b""},
    ],
)
@pytest.mark.asyncio
async def test_a_short_advertisement_payload_is_skipped_not_parsed(
    manufacturer_data: dict[int, bytes],
) -> None:
    """A payload too short for the fields read from it schedules nothing.

    An advertisement is radio input and its length is not ours to assume. The
    parse used to index and unpack it unconditionally, so a truncated payload
    raised out of the callback the consumer dispatches from.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:28", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)

    push_lock.update_advertisement(ble_device, _advertisement(manufacturer_data))

    assert push_lock._cancel_deferred_update is None
    assert push_lock._last_hk_state == -1


def _update_scheduled(push_lock: PushLock) -> bool:
    """Whether an update is scheduled."""
    return push_lock._cancel_deferred_update is not None


@pytest.mark.parametrize("mfr_id", [YALE_MFR_ID, ASSA_ABLOY_MFR_ID])
@pytest.mark.asyncio
async def test_a_one_byte_advertisement_schedules_an_update_on_change(
    mfr_id: int,
) -> None:
    """Each company ID's 1-byte value schedules an update when it changes."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:1a", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)

    push_lock.update_advertisement(ble_device, _advertisement({mfr_id: b"\x00"}))
    assert push_lock._last_adv_value == 0
    assert _update_scheduled(push_lock)
    push_lock._cancel_future_update()

    push_lock.update_advertisement(ble_device, _advertisement({mfr_id: b"\x00"}))
    assert not _update_scheduled(push_lock)

    push_lock.update_advertisement(ble_device, _advertisement({mfr_id: b"\x01"}))
    assert push_lock._last_adv_value == 1
    assert _update_scheduled(push_lock)


@pytest.mark.asyncio
async def test_a_first_update_that_times_out_ends_the_wait_with_its_error() -> None:
    """A first update failing with TimeoutError ends the wait with that error."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:F3", always_connected=False)
    device = BLEDevice(push_lock.address, "Test Lock", None)
    update = AsyncMock(side_effect=TimeoutError("lock did not answer"))

    with (
        patch("yalexs_ble.push.get_device", AsyncMock(return_value=device)),
        patch.object(push_lock, "_locked_update", update),
    ):
        cancel = await push_lock.start()
        with pytest.raises(TimeoutError, match="lock did not answer"):
            await push_lock.wait_for_first_update(5)

    update.assert_awaited_once()
    cancel()
    await asyncio.gather(*push_lock._background_tasks)


@pytest.mark.asyncio
async def test_a_second_wait_for_first_update_raises_already_waited() -> None:
    """A second wait for the first update raises RuntimeError."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:F4", always_connected=False)
    with patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)):
        cancel = await push_lock.start()
    with pytest.raises(
        NoAdvertisementError, match="No advertisement received before timeout"
    ):
        await push_lock.wait_for_first_update(0)

    with pytest.raises(RuntimeError, match="Already waited for first update"):
        await push_lock.wait_for_first_update(1)

    cancel()
    await asyncio.gather(*push_lock._background_tasks)


@pytest.mark.asyncio
async def test_a_canceled_first_wait_ends_canceled_and_clears_the_future() -> None:
    """A canceled first wait raises CancelledError and clears _first_update_future."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:E8", always_connected=False)
    with patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)):
        await push_lock.start()
    waiting = asyncio.create_task(push_lock.wait_for_first_update(5))
    await asyncio.sleep(0)  # the wait awaits its future

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    with pytest.raises(RuntimeError, match="Already waited for first update"):
        await push_lock.wait_for_first_update(1)


@pytest.mark.asyncio
async def test_a_second_update_leaves_a_resolved_first_update_future_alone() -> None:
    """A second update raises nothing and leaves the resolved future as it was."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:F5", always_connected=False)
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))
    with patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)):
        await push_lock.start()
    link = MagicMock()
    link.connect = AsyncMock()
    link.is_connected = True
    link.battery = publishing_read(push_lock, BatteryState(voltage=6.0, percentage=80))
    link.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    link.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    link.lock_info = AsyncMock(return_value=TEST_LOCK_INFO)

    with patch.object(push_lock, "_get_lock_instance", return_value=link):
        await push_lock._execute_deferred_update()
        await push_lock._execute_deferred_update()

    await asyncio.wait_for(push_lock.wait_for_first_update(1), 1)


@pytest.mark.parametrize("mfr_id", [YALE_MFR_ID, ASSA_ABLOY_MFR_ID])
@pytest.mark.asyncio
async def test_a_lock_the_host_stack_does_not_know_starts_from_its_advertisement(
    mfr_id: int,
) -> None:
    """The first advertisement starts the first update when start() does not.

    start() schedules the first update only for a device the host's own
    Bluetooth stack knows, and a lock heard through a proxy is not one.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:1b", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)

    with (
        patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)),
        patch.object(push_lock, "_locked_update", AsyncMock(return_value=None)),
    ):
        cancel = await push_lock.start()
        assert not _update_scheduled(push_lock)
        push_lock.update_advertisement(
            ble_device, _advertisement({mfr_id: b"\x00\x00" + bytes(range(16))})
        )
        await push_lock.wait_for_first_update(1)
    cancel()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_wait_for_first_update_while_not_running_raises_not_running() -> None:
    """A wait for the first update on a PushLock that is not running raises
    NotRunningError."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:EB", always_connected=False)

    with pytest.raises(NotRunningError, match="not possible because not running"):
        await push_lock.wait_for_first_update(1)


@pytest.mark.asyncio
async def test_a_stop_ends_a_waiting_first_update_with_not_running() -> None:
    """A stop with no update running ends a wait for the first update at the stop."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:EA", always_connected=False)
    with patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)):
        await push_lock.start()
    waiting = asyncio.create_task(push_lock.wait_for_first_update(30))
    await asyncio.sleep(0)  # the wait awaits its future

    push_lock._cancel()
    with pytest.raises(NotRunningError, match="stopped before the first update"):
        await asyncio.wait_for(waiting, 1)

    await asyncio.gather(*push_lock._background_tasks)


@pytest.mark.asyncio
async def test_a_stop_before_any_first_wait_logs_no_unretrieved_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop before any first wait logs no unretrieved exception after a restart."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:EF", always_connected=False)
    device = BLEDevice(push_lock.address, "Test Lock", None)
    update = AsyncMock(return_value=None)

    with (
        patch("yalexs_ble.push.get_device", AsyncMock(return_value=device)),
        patch.object(push_lock, "_locked_update", update),
    ):
        await push_lock.start()
        push_lock._cancel()  # before ADV_UPDATE_COALESCE_SECONDS, so no update ran
        cancel = await push_lock.start()
        await push_lock.wait_for_first_update(1)

    update.assert_awaited_once()
    assert "never retrieved" not in caplog.text
    cancel()
    await asyncio.gather(*push_lock._background_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [None, AuthError("Authentication error: key or slot (key index) is incorrect")],
    ids=["succeeded", "failed"],
)
async def test_a_stop_after_an_unawaited_first_update_disconnects_the_link(
    error: Exception | None,
) -> None:
    """A stop after a first update that no wait awaited raises nothing and
    disconnects."""
    address = "AA:BB:CC:DD:EE:F0"
    push_lock = _named_push_lock(address, always_connected=False)
    link = MagicMock()
    link.connect = AsyncMock()
    link.is_connected = True
    link.battery = publishing_read(push_lock, BatteryState(voltage=6.0, percentage=80))
    link.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    link.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    link.lock_info = AsyncMock(return_value=TEST_LOCK_INFO)
    link.disconnect = AsyncMock()
    if error is not None:
        # The first read after the handshake is the lock info probe.
        link.lock_info = AsyncMock(side_effect=error)

    with (
        patch.object(push_lock, "_get_lock_instance", return_value=link),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
    ):
        with patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)):
            await push_lock.start()
        push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
        await push_lock._execute_deferred_update()
        push_lock._cancel()
        await asyncio.gather(*push_lock._background_tasks)

    link.connect.assert_awaited_once()
    link.disconnect.assert_awaited_once()
    _AUTH_FAILURE_HISTORY.auth_success(address)


@pytest.mark.asyncio
async def test_a_second_start_raises_already_running() -> None:
    """A start() on a PushLock that is running raises RuntimeError."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:EC", always_connected=False)
    with patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)):
        cancel = await push_lock.start()

        with pytest.raises(RuntimeError, match="Already running"):
            await push_lock.start()

    cancel()
    await asyncio.gather(*push_lock._background_tasks)


@pytest.mark.parametrize("mfr_id", [YALE_MFR_ID, ASSA_ABLOY_MFR_ID])
@pytest.mark.asyncio
async def test_only_an_empty_payload_is_logged_as_empty(
    mfr_id: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Only an empty payload is logged as empty; a later 18-byte payload is not."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:1c", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)
    push_lock.update_advertisement(ble_device, _advertisement({mfr_id: b"\x00"}))
    push_lock._cancel_future_update()

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        push_lock.update_advertisement(
            ble_device, _advertisement({mfr_id: b"\x00\x00" + bytes(16)})
        )
        push_lock.update_advertisement(ble_device, _advertisement({}))
        assert "Empty Yale advertisement payload" not in caplog.text
        push_lock.update_advertisement(ble_device, _advertisement({mfr_id: b""}))
        assert (
            f"Empty Yale advertisement payload under company ID {mfr_id}" in caplog.text
        )


@pytest.mark.parametrize(
    ("cached_id", "toggle_id"),
    [(YALE_MFR_ID, ASSA_ABLOY_MFR_ID), (ASSA_ABLOY_MFR_ID, YALE_MFR_ID)],
)
@pytest.mark.asyncio
async def test_a_one_byte_value_is_read_ahead_of_a_cached_longer_payload(
    cached_id: int, toggle_id: int
) -> None:
    """A 1-byte value under one ID is read when the other holds an 18-byte payload."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:1e", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)
    id_payload = b"\x00\x00" + bytes(range(16))
    push_lock.update_advertisement(ble_device, _advertisement({cached_id: id_payload}))
    push_lock._cancel_future_update()

    push_lock.update_advertisement(
        ble_device, _advertisement({cached_id: id_payload, toggle_id: b"\x01"})
    )

    assert push_lock._last_adv_value == 1
    assert _update_scheduled(push_lock)


@pytest.mark.parametrize(
    ("other_payload", "expected_value"),
    [(b"\x01", 1), (b"\x05\x00" + bytes(16), 5)],
)
@pytest.mark.asyncio
async def test_an_empty_payload_does_not_hide_the_other_id(
    other_payload: bytes, expected_value: int
) -> None:
    """An empty 465 payload does not hide a 1-byte or first 18-byte 302 payload."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:1f", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)

    push_lock.update_advertisement(
        ble_device,
        _advertisement({YALE_MFR_ID: b"", ASSA_ABLOY_MFR_ID: other_payload}),
    )

    assert push_lock._last_adv_value == expected_value
    assert _update_scheduled(push_lock)


@pytest.mark.asyncio
async def test_the_yale_company_id_is_read_before_assa_abloy() -> None:
    """An advertisement carrying both company IDs is read from 465."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:1d", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)

    push_lock.update_advertisement(
        ble_device,
        _advertisement({ASSA_ABLOY_MFR_ID: b"\x00", YALE_MFR_ID: b"\x01"}),
    )

    assert push_lock._last_adv_value == 1


def _hap_payload(state_num: int) -> bytes:
    """A full HomeKit advertisement payload carrying the given state number."""
    # <HHBB at byte 9: acid, then the global state number.
    return (
        bytes([HAP_FIRST_BYTE]) + b"\x00" * 8 + struct.pack("<HHBB", 1, state_num, 0, 0)
    )


@pytest.mark.asyncio
async def test_a_full_homekit_advertisement_still_reads_its_state_number() -> None:
    """The guard admits a payload long enough for the fields it reads."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:29", always_connected=False)
    ble_device = BLEDevice(push_lock.address, "Test Lock", None)

    push_lock.update_advertisement(
        ble_device, _advertisement({APPLE_MFR_ID: _hap_payload(0x1234)})
    )

    assert push_lock._last_hk_state == 0x1234
    assert push_lock._cancel_deferred_update is not None
    push_lock._cancel_future_update()

    # A changed state number schedules another update; a repeat does not.
    push_lock.update_advertisement(
        ble_device, _advertisement({APPLE_MFR_ID: _hap_payload(0x1235)})
    )
    assert push_lock._last_hk_state == 0x1235
    assert push_lock._cancel_deferred_update is not None
    push_lock._cancel_future_update()

    push_lock.update_advertisement(
        ble_device, _advertisement({APPLE_MFR_ID: _hap_payload(0x1235)})
    )
    assert push_lock._last_hk_state == 0x1235
    assert push_lock._cancel_deferred_update is None


@pytest.mark.asyncio
async def test_a_cycle_that_changed_nothing_still_reports() -> None:
    """A cycle that read the same values as the last one still publishes once.

    A consumer may mark the lock unavailable from its own advertisement
    tracking and mark it available again only from this callback, so the
    callback has to report that the lock is still answering and not only
    that it changed.
    """
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:30", always_connected=True)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True
    push_lock._advertisement_data = _advertisement({})

    # Everything the cycle could read is already held at the value the lock
    # will answer with, so no read in the cycle changes any field.
    push_lock._lock_state = LockState(
        lock=LockStatus.LOCKED,
        door=DoorStatus.CLOSED,
        battery=None,
        auth=AuthState(successful=True),
        secure=LockStatus.UNLOCKED,
    )
    push_lock._seen_this_session.add(DoorStatus)
    push_lock._seen_this_session.add(BatteryState)

    published: list[LockState] = []
    push_lock.register_callback(lambda state, info, conn: published.append(state))

    mock_lock = MagicMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.battery = AsyncMock()

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock._update()
        push_lock._cancel_future_update()

    push_lock._running = False
    push_lock._cancel_disconnect_timer()

    # The lock status was re-read and matched, so no field changed.
    mock_lock.lock_status.assert_awaited_once()
    assert push_lock.lock_status is LockStatus.LOCKED
    # The cycle still reported exactly once.
    assert len(published) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("address", "unseen", "read_name", "answer"),
    [
        ("aa:bb:cc:dd:ee:31", DoorStatus, "door_status", DoorStatus.OPENED),
        ("aa:bb:cc:dd:ee:33", LockStatus, "lock_status", LockStatus.LOCKED),
    ],
)
async def test_every_read_a_cycle_issues_records_the_round_trip_as_a_success(
    address: str,
    unseen: type,
    read_name: str,
    answer: Any,
) -> None:
    """A read that answers is a successful round trip, at each site that issues one.

    _seen_this_session is filled except for one type, so the cycle issues
    exactly the read that fetches it and no other. An answer applies
    AuthState(successful=True) and clears the consecutive-failure count that
    arms the reauth latch, whichever read it was.
    """
    push_lock = _named_push_lock(address, always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True
    push_lock._advertisement_data = _advertisement({})

    # At the reauth latch, so a reset is observable.
    for _ in range(AUTH_FAILURE_TO_START_REAUTH):
        _AUTH_FAILURE_HISTORY.auth_failed(address)
    assert _AUTH_FAILURE_HISTORY.should_raise(address) is True

    reads = {"door_status", "lock_status"}
    for seen in {LockStatus, DoorStatus, BatteryState} - {unseen}:
        push_lock._seen_this_session.add(seen)

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()
    for name in reads:
        setattr(mock_lock, name, AsyncMock())
    setattr(mock_lock, read_name, publishing_read(push_lock, answer))

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock._update()
        push_lock._cancel_future_update()

    push_lock._running = False
    push_lock._cancel_disconnect_timer()

    # Exactly the one read, so the assertions below name one site.
    getattr(mock_lock, read_name).assert_awaited_once()
    for name in reads - {read_name}:
        getattr(mock_lock, name).assert_not_awaited()
    mock_lock.battery.assert_not_awaited()

    assert push_lock.auth == AuthState(successful=True)
    assert _AUTH_FAILURE_HISTORY.should_raise(address) is False


def _backoff_lock(address: str, *, always_connected: bool = True) -> PushLock:
    """A running lock for the backoff tests."""
    push_lock = _named_push_lock(address, always_connected=always_connected)
    push_lock._running = True
    return push_lock


@pytest.mark.asyncio
async def test_reconnect_backoff_doubles_per_failure_and_caps() -> None:
    """Each failed update doubles the delay from the base up to the cap."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:41")
    seen = []
    with patch.object(push_lock, "_locked_update", side_effect=BleakError("boom")):
        for _ in range(7):
            await push_lock._execute_deferred_update()
            seen.append(push_lock._reconnect_backoff)
    assert seen == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]


@pytest.mark.asyncio
async def test_keep_alive_keeps_a_pending_backoff_and_stands_down_mid_update() -> None:
    """A long backoff survives the tick, and a tick during an update arms nothing."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:48")
    push_lock._reconnect_backoff = 32.0
    try:
        push_lock._keep_alive()
        pending = push_lock._cancel_deferred_update
        assert pending is not None
        assert pending.when() - push_lock.loop.time() == pytest.approx(32.0, abs=0.5)
        push_lock._keep_alive()
        assert push_lock._cancel_deferred_update is pending
        push_lock._cancel_future_update()
        push_lock._update_task = asyncio.create_task(asyncio.sleep(100))
        push_lock._keep_alive()
        assert push_lock._cancel_deferred_update is None
    finally:
        if push_lock._update_task is not None:
            push_lock._update_task.cancel()


@pytest.mark.parametrize(
    "exc",
    [
        AuthError("bad key"),
        TimeoutError("timed out"),
        BleakNotFoundError("not found"),
        BleakError("bleak error"),
        DisconnectedError("disconnected"),
        ValueError("unexpected"),
    ],
)
@pytest.mark.asyncio
async def test_every_update_failure_counts_and_paces_the_reconnect(
    exc: Exception,
) -> None:
    """Each failed update counts once and schedules the next try at the backoff."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:47")
    with (
        patch.object(push_lock, "_locked_update", side_effect=exc),
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
    ):
        await push_lock._execute_deferred_update()
        await push_lock._execute_deferred_update()
    assert push_lock._reconnect_backoff == RECONNECT_BACKOFF_TIME * 2
    assert [c.args for c in schedule.call_args_list] == [
        (RECONNECT_BACKOFF_TIME,),
        (RECONNECT_BACKOFF_TIME * 2,),
    ]


@pytest.mark.asyncio
async def test_auth_failures_below_the_latch_still_count_as_failed_updates() -> None:
    """Exhausted auth retries below the re-auth latch fail the update and pace it."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:52")
    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)
    try:
        with (
            patch.object(
                push_lock, "_ensure_connected", AsyncMock(side_effect=AuthError("x"))
            ),
            patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
            patch.object(
                push_lock, "_schedule_future_update_with_debounce"
            ) as schedule,
        ):
            await push_lock._execute_deferred_update()
        assert push_lock._reconnect_backoff == RECONNECT_BACKOFF_TIME
        schedule.assert_called_once_with(RECONNECT_BACKOFF_TIME)
        assert not _AUTH_FAILURE_HISTORY.should_raise(push_lock.address)
        assert push_lock.auth != AuthState(successful=False)
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)


@pytest.mark.asyncio
async def test_a_stopped_lock_never_rearms_a_reconnect() -> None:
    """The reconnect helper stands down once the lock is stopped."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:53")
    push_lock._running = False
    with patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule:
        push_lock._schedule_reconnect()
    schedule.assert_not_called()


@pytest.mark.asyncio
async def test_exhausted_auth_retries_fail_an_operation_too(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """lock() raises after its auth retries run out instead of returning None."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:54", always_connected=False)
    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)
    sleep = AsyncMock()
    caplog.set_level(logging.DEBUG, logger="yalexs_ble.push")
    try:
        with (
            patch.object(
                push_lock, "_ensure_connected", AsyncMock(side_effect=AuthError("x"))
            ),
            patch("yalexs_ble.push.asyncio.sleep", sleep),
            pytest.raises(DisconnectedError) as excinfo,
        ):
            await push_lock.lock()
        assert isinstance(excinfo.value.__cause__, AuthError)
        assert not _AUTH_FAILURE_HISTORY.should_raise(push_lock.address)
        assert sleep.await_args_list == [call(0.25)] * (DEFAULT_ATTEMPTS - 1)
        retries = [r for r in caplog.records if "retrying" in r.getMessage()]
        assert len(retries) == DEFAULT_ATTEMPTS - 1
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)


@pytest.mark.asyncio
async def test_a_failed_update_does_not_reconnect_when_not_always_connected() -> None:
    """Only an always-connected lock reconnects on its own after a failure."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:4f", always_connected=False)
    with (
        patch.object(push_lock, "_locked_update", side_effect=BleakError("boom")),
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
    ):
        await push_lock._execute_deferred_update()
    assert push_lock._reconnect_backoff == RECONNECT_BACKOFF_TIME
    schedule.assert_not_called()


@pytest.mark.asyncio
async def test_disconnect_during_an_update_leaves_the_reconnect_to_it() -> None:
    """The disconnect callback schedules nothing while an update is in flight."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:50")
    started = asyncio.Event()
    release = asyncio.Event()

    async def _update() -> None:
        started.set()
        await release.wait()
        raise BleakError("link dropped")

    with (
        patch.object(push_lock, "_locked_update", side_effect=_update),
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
    ):
        push_lock._update_task = asyncio.create_task(
            push_lock._execute_deferred_update()
        )
        await started.wait()
        push_lock._disconnected_callback()
        schedule.assert_not_called()
        release.set()
        await push_lock._update_task
    schedule.assert_called_once_with(RECONNECT_BACKOFF_TIME)


@pytest.mark.asyncio
async def test_deferred_update_is_ignored_when_not_running() -> None:
    """A stopped lock neither updates nor counts a failure."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:51", always_connected=True)
    with patch.object(push_lock, "_locked_update") as update:
        await push_lock._execute_deferred_update()
    update.assert_not_called()
    assert push_lock._reconnect_backoff == 0.0


@pytest.mark.parametrize(("connected", "scheduled"), [(True, []), (False, [call(0.0)])])
@pytest.mark.asyncio
async def test_deferred_update_success_clears_backoff(
    connected: bool, scheduled: list[Any]
) -> None:
    """A completed update clears the backoff, and reconnects now if the link dropped."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:44")
    push_lock._reconnect_backoff = 16.0
    push_lock._client = MagicMock(is_connected=connected)
    with (
        patch.object(push_lock, "_locked_update", return_value=None),
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
    ):
        await push_lock._execute_deferred_update()
    assert push_lock._reconnect_backoff == 0.0
    assert schedule.call_args_list == scheduled


@pytest.mark.parametrize("connected", [True, False])
@pytest.mark.asyncio
async def test_deferred_update_cancel_is_not_a_failure(connected: bool) -> None:
    """A cancel does not count, but a link lost under it still gets its reconnect."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:45")
    push_lock._reconnect_backoff = 4.0
    push_lock._client = MagicMock(is_connected=connected)
    with (
        patch.object(push_lock, "_locked_update", side_effect=asyncio.CancelledError),
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
        pytest.raises(asyncio.CancelledError),
    ):
        await push_lock._execute_deferred_update()
    assert push_lock._reconnect_backoff == 4.0
    assert schedule.call_args_list == ([] if connected else [call(4.0)])


@pytest.mark.asyncio
async def test_a_cycle_that_yields_to_the_floor_leaves_the_backoff_alone() -> None:
    """A cycle that yields to the floor records no outcome, so the backoff stands."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:f9")
    push_lock._reconnect_backoff = 8.0
    push_lock._earliest_update_time = time.monotonic() + 5.0
    await push_lock._execute_deferred_update()
    assert push_lock._reconnect_backoff == 8.0


@pytest.mark.asyncio
async def test_complete_operation_clears_backoff() -> None:
    """A completed operation proves the connection works."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:46")
    push_lock._reconnect_backoff = 8.0
    with (
        patch.object(push_lock, "_reset_disconnect_timer"),
        patch.object(push_lock, "_reschedule_next_keep_alive"),
    ):
        push_lock._complete_operation(time.monotonic())
    assert push_lock._reconnect_backoff == 0.0


@pytest.mark.asyncio
async def test_validate_clears_the_backoff() -> None:
    """A completed validate proves the connection works."""
    push_lock = _backoff_lock("aa:bb:cc:dd:ee:4c")
    push_lock._reconnect_backoff = 8.0
    with patch.object(push_lock, "_locked_update", return_value=None):
        await push_lock.validate()
    assert push_lock._reconnect_backoff == 0.0


@pytest.mark.asyncio
async def test_start_does_not_inherit_a_backoff() -> None:
    """A restarted lock ramps from the base delay again."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:4e", always_connected=True)
    push_lock._reconnect_backoff = 60.0
    with (
        patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)),
        patch.object(push_lock, "_schedule_future_update_with_debounce"),
    ):
        await push_lock.start()
    assert push_lock._reconnect_backoff == 0.0
    push_lock._cancel()
    await asyncio.sleep(0)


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


@pytest.mark.asyncio
async def test_push_lock_keycode_round_trip() -> None:
    push_lock, lock = _keycode_push_lock()
    assert push_lock._disconnect_timer is None
    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        assert await push_lock.get_keycode(200) == "135790"
        await push_lock.set_keycode(200, "135790")
        await push_lock.clear_keycode(200, "135790")
        await push_lock.set_keycode_schedule(200)
        await push_lock.set_keycode_schedule(201, credential_type=0x00)
    lock.get_keycode.assert_awaited_once_with(200)
    lock.set_keycode.assert_awaited_once_with(200, "135790")
    lock.clear_keycode.assert_awaited_once_with(200, "135790")
    assert lock.set_keycode_schedule.await_args_list == [
        call(200, 0xFF),
        call(201, 0x00),
    ]
    assert push_lock._last_operation_complete_time != NEVER_TIME
    assert push_lock._disconnect_timer is not None


@pytest.mark.asyncio
async def test_push_lock_keycode_error_propagates_without_retry() -> None:
    push_lock, lock = _keycode_push_lock()
    lock.clear_keycode.side_effect = KeycodeError(Commands.KEYCODE_CLEAR, 0x06)
    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        pytest.raises(KeycodeError),
    ):
        await push_lock.clear_keycode(5)
    lock.clear_keycode.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "name"),
    [
        ("get_keycode", (1,), "get_keycode"),
        ("set_keycode", (1, "135790"), "set_keycode"),
        ("clear_keycode", (1,), "clear_keycode"),
        ("set_keycode_schedule", (1,), "set_keycode_schedule"),
        ("get_status", (StatusType.RTC,), f"get_status 0x{StatusType.RTC:02X}"),
        ("get_parameter", (0xB2,), "get_parameter 0xB2"),
        ("set_parameter", (0xB2, 30), "set_parameter 0xB2"),
        ("get_unity_parameter", (0x01,), "get_unity_parameter 0x01"),
        ("set_unity_parameter", (0x0D, 0xFF), "set_unity_parameter 0x0D"),
        ("sync_rtc", (), "sync_rtc"),
        ("set_rtc", (0,), "set_rtc"),
        ("set_timezone_info", (ZONE_PAYLOAD,), "set_timezone_info"),
    ],
)
async def test_push_lock_commands_require_running(
    method: str,
    args: tuple[object, ...],
    name: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A call on a PushLock that is not running logs its failure at DEBUG."""
    push_lock, _ = _keycode_push_lock()
    push_lock._running = False
    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(
            push_lock, "_ensure_connected", new_callable=AsyncMock
        ) as ensure_connected,
        pytest.raises(NotRunningError, match="not running") as raised,
    ):
        await getattr(push_lock, method)(*args)
    assert isinstance(raised.value, YaleXSBLEError)
    ensure_connected.assert_not_awaited()
    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            f"{push_lock.name}: {name} failed: NotRunningError: {raised.value}",
        )
    ]


@pytest.mark.asyncio
async def test_push_lock_keycode_stopped_in_flight_is_not_sent_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    push_lock, lock = _keycode_push_lock()

    async def _stopped_in_flight(_slot: int, _pin: str | None) -> None:
        push_lock._running = False
        raise DisconnectedError("stopping")

    lock.clear_keycode.side_effect = _stopped_in_flight
    ensure_connected = AsyncMock(return_value=lock)
    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(
            ResultUnknownError, match="stopped during clear_keycode"
        ) as raised,
    ):
        await push_lock.clear_keycode(1)

    assert isinstance(raised.value, YaleXSBLEError)
    ensure_connected.assert_awaited_once()
    lock.clear_keycode.assert_awaited_once_with(1, None)
    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            f"Test Lock: clear_keycode failed: ResultUnknownError: {raised.value}",
        )
    ]


_STOP_PATHS = [
    pytest.param(
        "clear_keycode", lambda p: p.clear_keycode(1), "clear_keycode", id="keycode"
    ),
    pytest.param(
        "force_lock", lambda p: p.lock(), "Lock operation", id="lock-operation"
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("attr", "call", "name"), _STOP_PATHS)
async def test_a_call_after_a_call_stopped_in_flight_is_not_running(
    attr: str, call: Callable[[PushLock], Awaitable[None]], name: str
) -> None:
    """A call after a call stopped in flight raises NotRunningError and sends
    nothing."""
    push_lock = _operational_push_lock()

    async def _stopped_in_flight(*_args: Any, **_kwargs: Any) -> None:
        push_lock._running = False
        raise DisconnectedError("stopping")

    mock_lock = MagicMock(**{attr: AsyncMock(side_effect=_stopped_in_flight)})
    ensure_connected = AsyncMock(return_value=mock_lock)
    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
    ):
        with pytest.raises(ResultUnknownError, match=f"stopped during {name}"):
            await call(push_lock)
        with pytest.raises(
            NotRunningError, match=f"{name} not possible because not running"
        ):
            await call(push_lock)

    ensure_connected.assert_awaited_once()
    getattr(mock_lock, attr).assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("attr", "call", "name"), _STOP_PATHS)
@pytest.mark.parametrize("error", [BleakError("no link"), AuthError("bad key")])
async def test_a_call_stopped_while_connecting_is_not_running(
    attr: str,
    call: Callable[[PushLock], Awaitable[None]],
    name: str,
    error: Exception,
) -> None:
    """A stop during a connect that then fails raises NotRunningError and sends
    nothing."""
    push_lock = _operational_push_lock()
    mock_lock = MagicMock(**{attr: AsyncMock()})

    async def _stopped_while_connecting() -> Lock:
        push_lock._running = False
        raise error

    ensure_connected = AsyncMock(side_effect=_stopped_while_connecting)
    try:
        with (
            patch.object(push_lock, "_ensure_connected", ensure_connected),
            patch.object(
                push_lock, "_async_handle_disconnected", new_callable=AsyncMock
            ),
            patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
            pytest.raises(
                NotRunningError, match=f"{name} not possible because not running"
            ),
        ):
            await call(push_lock)
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)

    ensure_connected.assert_awaited_once()
    getattr(mock_lock, attr).assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("attr", "call", "name"), _STOP_PATHS)
async def test_a_call_stopped_during_a_successful_connect_is_not_sent(
    attr: str, call: Callable[[PushLock], Awaitable[None]], name: str
) -> None:
    """A stop while the connect is awaited ends the call before the command."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:7a")
    push_lock._ble_device = MagicMock()
    # The link being made has no session yet.
    push_lock._client = push_lock._get_lock_instance()
    mock_lock = MagicMock(**{attr: AsyncMock()})

    async def _stopped_while_connecting() -> MagicMock:
        push_lock._cancel()
        return mock_lock

    with (
        patch.object(
            push_lock,
            "_ensure_connected",
            AsyncMock(side_effect=_stopped_while_connecting),
        ),
        patch.object(
            push_lock, "_async_handle_disconnected", new_callable=AsyncMock
        ) as handle_disconnected,
        pytest.raises(
            NotRunningError, match=f"{name} not possible because not running"
        ),
    ):
        await call(push_lock)
    await asyncio.sleep(0)

    handle_disconnected.assert_not_awaited()
    getattr(mock_lock, attr).assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("attr", "call", "name"), _STOP_PATHS)
@pytest.mark.parametrize("connects", [True, False], ids=["connected", "not-connected"])
async def test_a_call_stopped_during_a_later_connect_is_unknown(
    attr: str,
    call: Callable[[PushLock], Awaitable[None]],
    name: str,
    connects: bool,
) -> None:
    """A stop during a later connect raises ResultUnknownError."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:7b")
    mock_lock = MagicMock(
        **{attr: AsyncMock(side_effect=BleakError("link dropped after the write"))}
    )
    attempts = 0

    async def _stopped_while_reconnecting() -> MagicMock:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            push_lock._cancel()
            if not connects:
                raise BleakError("no link")
        return mock_lock

    ensure_connected = AsyncMock(side_effect=_stopped_while_reconnecting)
    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(
            ResultUnknownError,
            match=f"stopped during {name}; its result is unknown",
        ),
    ):
        await call(push_lock)
    await asyncio.sleep(0)

    assert ensure_connected.await_count == 2
    getattr(mock_lock, attr).assert_awaited_once()


@contextmanager
def _stopped_during_the_cooldown_wait(
    push_lock: PushLock, session: Session
) -> Iterator[None]:
    """Make session wait out its cooldown before a write, and stop push_lock then."""
    clock = [1000.0]
    session.enable_cooldown()
    session._last_callback_time = clock[0] - 0.2

    async def sleep(delay: float) -> None:
        if push_lock._running:
            push_lock._cancel()
        clock[0] += delay

    with (
        patch("yalexs_ble.session.monotonic", lambda: clock[0]),
        patch("yalexs_ble.session.asyncio.sleep", sleep),
    ):
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize(("attr", "call", "name"), _STOP_PATHS)
async def test_a_call_stopped_during_the_cooldown_wait_is_not_written(
    attr: str, call: Callable[[PushLock], Awaitable[None]], name: str
) -> None:
    """A stop during the cooldown wait before the write leaves the result unknown."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:7c")
    lock, session, client = _lock_on_a_real_session(push_lock)
    push_lock._client = lock
    client.write_gatt_char = AsyncMock()

    with (
        _stopped_during_the_cooldown_wait(push_lock, session),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
        pytest.raises(ResultUnknownError, match=f"stopped during {name}"),
    ):
        await call(push_lock)
    await asyncio.sleep(0)

    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_push_lock_keycode_stopped_before_a_re_send_is_not_written_again() -> (
    None
):
    """A stop during the wait before a re-send refuses the re-send."""
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:77")
    push_lock._client = lock
    session.enable_cooldown()
    corrupt = bytearray(with_checksum("bb390000c800135790ffffffff0000000000"))
    corrupt[-1] ^= 0x01
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [corrupt])
    )
    clock = [1000.0]

    async def stop_during_the_wait(_futures: object, timeout: float) -> None:
        if push_lock._running:
            push_lock._cancel()
        clock[0] += timeout

    with (
        patch("yalexs_ble.session.monotonic", lambda: clock[0]),
        patch("yalexs_ble.session.asyncio.wait", stop_during_the_wait),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(ResultUnknownError, match="stopped during get_keycode"),
    ):
        await push_lock.get_keycode(200)
    await asyncio.sleep(0)

    client.write_gatt_char.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("attr", "call", "name"), _STOP_PATHS)
async def test_a_call_after_a_restart_is_written_on_a_fresh_link(
    attr: str, call: Callable[[PushLock], Awaitable[None]], name: str
) -> None:
    """A start() before the stop's disconnect leaves the next attempt a fresh link."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:7d")
    old_lock, _session, old_client = _lock_on_a_real_session(push_lock)
    old_client.write_gatt_char = AsyncMock()
    push_lock._client = old_lock
    fresh_lock = MagicMock(
        connect=AsyncMock(), disconnect=AsyncMock(), **{attr: AsyncMock()}
    )
    push_lock._cancel()
    with (
        patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)),
        patch.object(push_lock, "_schedule_future_update_with_debounce"),
    ):
        await push_lock.start()

    with (
        patch.object(push_lock, "_get_lock_instance", return_value=fresh_lock),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
    ):
        await call(push_lock)

    old_client.write_gatt_char.assert_not_awaited()
    getattr(fresh_lock, attr).assert_awaited_once()
    push_lock._cancel()
    await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("attr", "call", "name"), _STOP_PATHS)
async def test_a_call_stopped_before_the_last_write_is_unknown(
    attr: str, call: Callable[[PushLock], Awaitable[None]], name: str
) -> None:
    """A stop that refuses the last attempt's write ends in ResultUnknownError."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:7e")
    lock, session, client = _lock_on_a_real_session(push_lock)
    push_lock._client = lock
    client.write_gatt_char = AsyncMock()
    ensure_connected = AsyncMock(
        side_effect=[*[BleakError("no link")] * (DEFAULT_ATTEMPTS - 1), lock]
    )

    with (
        _stopped_during_the_cooldown_wait(push_lock, session),
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
        pytest.raises(ResultUnknownError, match=f"stopped during {name}") as raised,
    ):
        await call(push_lock)
    await asyncio.sleep(0)

    assert isinstance(raised.value.__cause__, DisconnectedError)
    assert ensure_connected.await_count == DEFAULT_ATTEMPTS
    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_push_lock_keycode_stopped_after_the_last_write_is_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop after the last attempt's write ends in ResultUnknownError."""
    push_lock, lock = _keycode_push_lock()
    writes = 0

    async def _stopped_in_flight_on_the_last_attempt(
        _slot: int, _pin: str | None
    ) -> None:
        nonlocal writes
        writes += 1
        if writes < DEFAULT_ATTEMPTS:
            raise BleakError("link dropped after the write")
        push_lock._cancel()
        raise DisconnectedError("stopping")

    lock.clear_keycode.side_effect = _stopped_in_flight_on_the_last_attempt
    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(
            ResultUnknownError, match="stopped during clear_keycode"
        ) as raised,
    ):
        await push_lock.clear_keycode(1)
    await asyncio.sleep(0)

    assert isinstance(raised.value.__cause__, DisconnectedError)
    assert lock.clear_keycode.await_count == DEFAULT_ATTEMPTS
    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            f"Test Lock: clear_keycode failed: ResultUnknownError: {raised.value}",
        )
    ]


@pytest.mark.asyncio
async def test_push_lock_keycode_disconnects_on_a_running_lock_keep_their_type() -> (
    None
):
    """Attempts that all disconnect on a running PushLock raise DisconnectedError."""
    push_lock, lock = _keycode_push_lock()
    lock.clear_keycode.side_effect = DisconnectedError("link dropped")

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(DisconnectedError, match="link dropped"),
    ):
        await push_lock.clear_keycode(1)

    assert lock.clear_keycode.await_count == DEFAULT_ATTEMPTS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (EOFError(), "Test Lock: clear_keycode failed: EOFError"),
        (
            EOFError("link closed"),
            "Test Lock: clear_keycode failed: EOFError: link closed",
        ),
    ],
    ids=["no-message", "message"],
)
async def test_push_lock_command_failure_debug_line_names_the_type_and_any_message(
    error: EOFError, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    push_lock, lock = _keycode_push_lock()
    lock.clear_keycode.side_effect = error
    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(EOFError) as raised,
    ):
        await push_lock.clear_keycode(1)

    assert raised.value is error
    assert lock.clear_keycode.await_count == DEFAULT_ATTEMPTS
    assert _failure_lines(caplog) == [(logging.DEBUG, message)]


def _timeout_of(seconds: float) -> Callable[[float], Any]:
    """A util.asyncio_timeout replacement with a fixed deadline."""
    return lambda _: asyncio.timeout(seconds)


def _keycode_real_session(
    address: str, **kwargs: Any
) -> tuple[PushLock, Lock, Session, MagicMock]:
    """A running PushLock whose Lock answers from a real Session over a mock client."""
    push_lock = _named_push_lock(address, always_connected=False, **kwargs)
    push_lock._running = True
    lock, session, client = _lock_on_a_real_session(push_lock)
    return push_lock, lock, session, client


def _latch_reauth(address: str) -> None:
    """Fail auth up to the re-auth latch, so a reset is observable."""
    for _ in range(AUTH_FAILURE_TO_START_REAUTH):
        _AUTH_FAILURE_HISTORY.auth_failed(address)
    assert _AUTH_FAILURE_HISTORY.should_raise(address) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "name", "detail"),
    [
        (
            "set_keycode",
            (1, "135790"),
            "set_keycode",
            ": no KEYCODE_SET reply",
        ),
        ("get_unity_parameter", (0x01,), "get_unity_parameter 0x01", ""),
        ("set_unity_parameter", (0x0D, 0xFF), "set_unity_parameter 0x0D", ""),
    ],
)
async def test_push_lock_command_timeout_keeps_the_connection(
    method: str,
    args: tuple[object, ...],
    name: str,
    detail: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    push_lock, lock, _session, client = _keycode_real_session(
        "aa:bb:cc:dd:ee:31", idle_disconnect_delay=0.05
    )
    client.write_gatt_char = AsyncMock()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(
            push_lock, "_async_handle_disconnected", new_callable=AsyncMock
        ) as handle_disconnected,
        patch.object(
            push_lock, "_execute_timed_disconnect", new_callable=AsyncMock
        ) as timed_disconnect,
        patch.object(
            push_lock,
            "_disconnect_with_timer",
            wraps=push_lock._disconnect_with_timer,
        ) as idle_timer,
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.3)),
        pytest.raises(TimeoutError, match=f"did not answer {name}{detail}$") as raised,
    ):
        push_lock._reset_disconnect_timer()
        await getattr(push_lock, method)(*args)

    assert isinstance(raised.value.__cause__, TimeoutError)
    assert push_lock.auth is None
    assert push_lock._last_operation_complete_time == NEVER_TIME
    assert idle_timer.call_count >= 1
    timed_disconnect.assert_not_called()
    handle_disconnected.assert_not_called()
    assert client.write_gatt_char.await_count == 1
    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            f"Test Lock: {name} failed: TimeoutError: "
            f"Test Lock: lock did not answer {name}{detail}",
        )
    ]


@pytest.mark.asyncio
async def test_push_lock_keycode_write_that_hangs_ends_the_link() -> None:
    """A keycode write that does not return ends the link and is not sent again."""
    push_lock, lock, _session, client = _keycode_real_session("aa:bb:cc:dd:ee:36")

    async def never_returns(*_args: object) -> None:
        await asyncio.Event().wait()

    client.write_gatt_char = AsyncMock(side_effect=never_returns)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
        pytest.raises(
            TimeoutError, match="did not answer get_keycode: no KEYCODE_GET reply"
        ),
    ):
        await push_lock.get_keycode(200)
    await asyncio.sleep(0)

    assert client.write_gatt_char.await_count == 1
    client.disconnect.assert_awaited_once()


def _keycode_reply(command: bytes) -> bytes:
    """A keycode reply holding the command's bytes 4 to 14 and COMM_SUCCESS."""
    return with_checksum(f"bb{command[0x01]:02x}0000{command[0x04:0x0F].hex()}000000")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opcode", "other"),
    [
        # Replies for set_keycode(8, "135790") with PIN 246801, access type 0x01
        # and slot 7.
        pytest.param(
            Commands.KEYCODE_SET, "bb270000246801ffffffff00000000000000", id="Set-pin"
        ),
        pytest.param(
            Commands.KEYCODE_ACCESS,
            "bb2b00000000000000000000010000000000",
            id="Access-schedule",
        ),
        pytest.param(
            Commands.KEYCODE_COMMIT,
            "bb2c0000135790ffffffff07000000000000",
            id="Commit-slot",
        ),
    ],
)
async def test_push_lock_keycode_timeout_after_a_reply_with_other_fields(
    opcode: Commands, other: str
) -> None:
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:37")
    session.cipher_encrypt = MagicMock(update=bytes)

    async def answer(_char: object, command: bytes, _response: bool) -> None:
        if command[0x01] == opcode:
            session._notify(0, bytearray(with_checksum(other)))
        else:
            session._notify(0, bytearray(_keycode_reply(command)))

    client.write_gatt_char = AsyncMock(side_effect=answer)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
        pytest.raises(
            TimeoutError,
            match=f"did not answer set_keycode: no matching {opcode.name} reply$",
        ) as raised,
    ):
        await push_lock.set_keycode(8, "135790")

    assert isinstance(raised.value.__cause__, TimeoutError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame",
    [
        pytest.param("aa390000c800000000000000000000000000", id="ack"),
        pytest.param("bb280000ffffffffffffffc8000000000000", id="Clear-reply"),
    ],
)
async def test_push_lock_keycode_timeout_after_frames_of_other_opcodes(
    frame: str,
) -> None:
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:38")

    async def deliver(*_args: object) -> None:
        session._notify(0, bytearray(with_checksum(frame)))

    client.write_gatt_char = AsyncMock(side_effect=deliver)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
        pytest.raises(
            TimeoutError, match="did not answer get_keycode: no KEYCODE_GET reply"
        ),
    ):
        await push_lock.get_keycode(200)


@pytest.mark.asyncio
async def test_push_lock_keycode_timeout_reads_only_its_own_wait() -> None:
    """A reply with other fields in one wait is not reported by the next."""
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:39")
    other_slot = with_checksum("bb390000c900000000000000000000000000")
    answer = with_checksum("bb390000c800135790ffffffff0000000000")
    writes = 0

    async def answer_the_first(*_args: object) -> None:
        nonlocal writes
        writes += 1
        if writes == 1:
            session._notify(0, bytearray(other_slot))
            session._notify(0, bytearray(answer))

    client.write_gatt_char = AsyncMock(side_effect=answer_the_first)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
    ):
        assert await push_lock.get_keycode(200) == "135790"
        with pytest.raises(
            TimeoutError, match="did not answer get_keycode: no KEYCODE_GET reply"
        ):
            await push_lock.get_keycode(200)

    assert writes == 2


@pytest.mark.asyncio
async def test_push_lock_keycode_connect_timeout_is_retried() -> None:
    push_lock, lock = _keycode_push_lock()
    ensure_connected = AsyncMock(side_effect=[TimeoutError(), lock])

    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(
            push_lock, "_async_handle_disconnected", new_callable=AsyncMock
        ) as handle_disconnected,
    ):
        assert await push_lock.get_keycode(200) == "135790"

    assert ensure_connected.await_count == 2
    handle_disconnected.assert_awaited_once()


@pytest.mark.asyncio
async def test_push_lock_keycode_leaves_a_scheduled_update_armed() -> None:
    push_lock, lock = _keycode_push_lock()
    push_lock._schedule_future_update(60)
    scheduled = push_lock._cancel_deferred_update

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.get_keycode(200)
        await push_lock.set_keycode(200, "135790")
        await push_lock.clear_keycode(200)

    assert scheduled is not None
    assert push_lock._cancel_deferred_update is scheduled
    assert not scheduled.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("slot", [-1, 0x10000])
@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_keycode", ()),
        ("set_keycode", ("135790",)),
        ("clear_keycode", ()),
        ("set_keycode_schedule", ()),
    ],
)
async def test_push_lock_keycode_refuses_a_bad_slot_without_connecting(
    name: str, args: tuple[str, ...], slot: int, caplog: pytest.LogCaptureFixture
) -> None:
    push_lock, lock = _keycode_push_lock()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(
            push_lock, "_ensure_connected", AsyncMock(return_value=lock)
        ) as ensure_connected,
        pytest.raises(ValueError, match="slot out of range"),
    ):
        await getattr(push_lock, name)(slot, *args)

    ensure_connected.assert_not_awaited()
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize("pin", ["", "12a4", "1" * 15])
@pytest.mark.parametrize("name", ["set_keycode", "clear_keycode"])
async def test_push_lock_keycode_refuses_a_bad_pin_without_connecting(
    name: str, pin: str, caplog: pytest.LogCaptureFixture
) -> None:
    push_lock, lock = _keycode_push_lock()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(
            push_lock, "_ensure_connected", AsyncMock(return_value=lock)
        ) as ensure_connected,
        pytest.raises(ValueError, match="PIN must be"),
    ):
        await getattr(push_lock, name)(1, pin)

    ensure_connected.assert_not_awaited()
    getattr(lock, name).assert_not_awaited()
    assert not caplog.records


@pytest.mark.asyncio
async def test_push_lock_keycode_refuses_a_bad_credential_type_without_connecting(
    caplog: pytest.LogCaptureFixture,
) -> None:
    push_lock, lock = _keycode_push_lock()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(
            push_lock, "_ensure_connected", AsyncMock(return_value=lock)
        ) as ensure_connected,
        pytest.raises(ValueError, match="Credential type"),
    ):
        await push_lock.set_keycode_schedule(1, credential_type=0x100)

    ensure_connected.assert_not_awaited()
    lock.set_keycode_schedule.assert_not_awaited()
    assert not caplog.records


@pytest.mark.asyncio
async def test_push_lock_keycode_that_answered_clears_the_reauth_count() -> None:
    push_lock, lock = _keycode_push_lock()
    _latch_reauth(push_lock.address)

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.get_keycode(200)

    assert _AUTH_FAILURE_HISTORY.should_raise(push_lock.address) is False


@pytest.mark.asyncio
async def test_push_lock_keycode_late_answer_is_taken_by_the_next_clear() -> None:
    """Known limit: a Clear's answer is matched by opcode alone."""
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:33")
    # A Clear result frame: slot 7 at the command's slot offset, KEYCODE_EXISTING_KEY.
    late = with_checksum("bb280000ffffffffffffff07000000060000")
    writes = 0

    async def write_gatt_char(*_: object) -> None:
        nonlocal writes
        writes += 1
        if writes == 3:
            session._notify(0, bytearray(late))

    client.write_gatt_char = write_gatt_char

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
    ):
        with pytest.raises(TimeoutError, match="did not answer clear_keycode"):
            await push_lock.clear_keycode(7)
        # With no command waiting the late answer is dropped.
        session._notify(0, bytearray(late))
        with pytest.raises(TimeoutError, match="did not answer clear_keycode"):
            await push_lock.clear_keycode(8)
        with pytest.raises(KeycodeError, match="KEYCODE_EXISTING_KEY"):
            await push_lock.clear_keycode(9)

    assert writes == 3


@pytest.mark.asyncio
async def test_push_lock_keycode_checksum_failure_debug_line_shows_the_frame(
    caplog: pytest.LogCaptureFixture,
) -> None:
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:35")
    corrupt = bytearray(with_checksum("bb390000c800135790ffffffff0000000000"))
    corrupt[-1] ^= 0x01
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [corrupt])
    )

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(ResponseError, match=corrupt.hex()) as raised,
    ):
        await push_lock.get_keycode(200)

    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            f"Test Lock: get_keycode failed: ResponseError: {raised.value}",
        )
    ]


def _latched_keycode_push_lock() -> tuple[PushLock, MagicMock, list[AuthState | None]]:
    """A keycode PushLock at the re-auth latch whose callback records auth."""
    push_lock, lock = _keycode_push_lock()
    _latch_reauth(push_lock.address)
    push_lock._lock_state = replace(
        push_lock._get_current_state(), auth=AuthState(successful=False)
    )
    published: list[AuthState | None] = []
    push_lock.register_callback(lambda state, info, conn: published.append(state.auth))
    return push_lock, lock, published


@pytest.mark.asyncio
async def test_push_lock_keycode_that_answered_publishes_auth_success() -> None:
    push_lock, lock, published = _latched_keycode_push_lock()
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = _advertisement({})

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.get_keycode(200)

    assert published == [AuthState(successful=True)]
    assert _AUTH_FAILURE_HISTORY.should_raise(push_lock.address) is False


@pytest.mark.asyncio
async def test_push_lock_keycode_stores_auth_success_without_a_callback() -> None:
    push_lock, lock = _keycode_push_lock()
    assert push_lock._lock_info is None
    assert push_lock.connection_info is None

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.get_keycode(200)

    assert push_lock.lock_state is not None
    assert push_lock.lock_state.auth == AuthState(successful=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lock_info", "advertisement"),
    [(None, _advertisement({})), (TEST_LOCK_INFO, None)],
)
async def test_push_lock_keycode_holds_auth_success_until_it_can_publish(
    lock_info: LockInfo | None, advertisement: AdvertisementData | None
) -> None:
    push_lock, lock, published = _latched_keycode_push_lock()
    push_lock._lock_info = lock_info
    push_lock._advertisement_data = advertisement

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        assert await push_lock.get_keycode(200) == "135790"

    assert published == []
    assert push_lock.lock_state is not None
    assert push_lock.lock_state.auth == AuthState(successful=True)
    assert _AUTH_FAILURE_HISTORY.should_raise(push_lock.address) is False

    # Known on both counts, the stored state is published as it stands.
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._advertisement_data = _advertisement({})
    push_lock._callback_state(push_lock._get_current_state())
    assert published == [AuthState(successful=True)]


@pytest.mark.asyncio
async def test_push_lock_keycode_failure_logs_one_debug_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:32")
    malformed = with_checksum("bb390000c800135790eeeeeeee0000000000")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [malformed])
    )

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        pytest.raises(ValueError, match="Malformed PIN field"),
    ):
        await push_lock.get_keycode(200)

    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            "Test Lock: get_keycode failed: ValueError: Malformed PIN field",
        )
    ]


def _log_record(log_type: int, index: int = 0) -> bytes:
    """A GetLog reply built with the log type at byte[4] and an index at byte[2]."""
    frame = bytearray.fromhex(f"bb2d{index:02x}00{log_type:02x}{'00' * 13}")
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


# Built GetLog replies: five LockOperation (0x00) records.
_RECORDS = [_log_record(0x00, index) for index in range(1, 6)]
# GetLog replies captured from a Yale lock: a LockOperation (0x00) record, a
# CodeOperation (0x07) record, and the GetLogError (0x80) that ends the log.
_LOCK_OPERATION_RECORD = bytes.fromhex("bb2d0056000b0500a0a176a3df14194a0200")
_CODE_OPERATION_RECORD = bytes.fromhex("bb2d0072079aa176a333004bea14cd000200")
_GET_LOG_ERROR = bytes.fromhex("bb2d00de800200009aa176a3a8a176a30200")
# A GetLogError captured from a Yale lock with the dirty bit, byte[5] bit 3, set:
# it answered a GetLog that raced the lock's write of a door record.
_DIRTY_GET_LOG_ERROR = bytes.fromhex("bb2d00f0800a0000c542dd6ac542dd6a0200")


def _count_reply(count: int) -> bytes:
    """A LOCK_EVENTS_UNREAD reply built to the captured layout, count at byte[8:12]."""
    return with_checksum(
        "bb02000009000000" + count.to_bytes(4, "little").hex() + "000000000200"
    )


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


def _drain_on_a_real_session(
    push_lock: PushLock, replies: Iterable[bytes]
) -> tuple[Lock, list[bytes]]:
    """Connect push_lock to a real Lock and Session that answer with replies.

    Each written command is kept in plain text.
    """
    _ready_to_drain(push_lock)
    lock, session, client = _lock_on_a_real_session(push_lock)
    session.cipher_encrypt = MagicMock(update=bytes)
    answers = iter(replies)
    written: list[bytes] = []

    async def answer(_char: object, command: bytearray, _response: bool) -> None:
        written.append(bytes(command))
        session._notify(0, bytearray(next(answers)))

    client.write_gatt_char = AsyncMock(side_effect=answer)
    push_lock._client = lock
    return lock, written


def _commands(written: list[bytes]) -> list[tuple[int, int]]:
    """Each written command's opcode and byte[4]."""
    return [(command[0x01], command[0x04]) for command in written]


_COUNT_READ = (Commands.GETSTATUS.value, StatusType.LOCK_EVENTS_UNREAD.value)
_GET_LOG = (Commands.GETLOG.value, 0x00)
_LOCK_STATUS_POLL = (Commands.GETSTATUS.value, StatusType.LOCK_ONLY.value)


async def _drained(push_lock: PushLock) -> None:
    """Wait for the drain task, if one has started, to end."""
    if (task := push_lock._activity_drain_task) is not None:
        await asyncio.wait({task})


async def _run_update(push_lock: PushLock, mock_lock: Lock | MagicMock) -> None:
    with patch.object(push_lock, "_ensure_connected", return_value=mock_lock):
        await push_lock._update()


async def _update_and_drain(push_lock: PushLock, mock_lock: Lock | MagicMock) -> None:
    """Run one update cycle, then wait for a drain it started to end."""
    await _run_update(push_lock, mock_lock)
    await _drained(push_lock)


async def _drain_on_a_door_change(push_lock: PushLock) -> None:
    """Report the door open, then wait for the drain it starts to end."""
    push_lock._update_any_state([DoorStatus.OPENED])
    await _drained(push_lock)


# Seconds each GetLog takes on a patched clock. The drain after a settled lock
# change then sends _WINDOW_READS GetLog commands to an empty log: those sent
# inside ACTIVITY_DRAIN_WINDOW, and the first one sent after it.
_READ_TIME = 0.6
_WINDOW_READS = math.ceil(ACTIVITY_DRAIN_WINDOW / _READ_TIME) + 1


_Entry = TypeVar("_Entry")


def _due_on_a_clock(
    clock: list[float], log: list[tuple[float, _Entry]]
) -> _Entry | bytes:
    """Move clock on by _READ_TIME, then take the first entry log holds by then."""
    clock[0] += _READ_TIME
    if not log or log[0][0] > clock[0]:
        return _GET_LOG_ERROR
    return log.pop(0)[1]


def _log_on_a_clock(
    clock: list[float], log: list[tuple[float, bytes | Exception]]
) -> AsyncMock:
    """A GetLog mock answering each read with _due_on_a_clock over log."""

    async def get_log() -> bytes:
        entry = _due_on_a_clock(clock, log)
        if isinstance(entry, Exception):
            raise entry
        return entry

    return AsyncMock(side_effect=get_log)


def _replies_on_a_clock(
    clock: list[float], log: list[tuple[float, bytes]]
) -> Iterator[bytes]:
    """GetLog replies, each from _due_on_a_clock over log.

    The replies end after ACTIVITY_DRAIN_MARGIN, so a drain that never ends fails
    its test.
    """
    for _ in range(ACTIVITY_DRAIN_MARGIN):
        yield _due_on_a_clock(clock, log)


def _drain_on_a_clock(
    clock: list[float],
    log: list[tuple[float, bytes]],
    *,
    always_connected: bool = False,
) -> tuple[PushLock, list[bytes], list[tuple[bytes, bool]]]:
    """A running PushLock on a real Lock and Session over log, with one recorder."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:d3", always_connected=always_connected)
    received: list[tuple[bytes, bool]] = []
    # Registered before the lock is up, so no drain starts here.
    push_lock.register_log_record_callback(_recorder(received))
    push_lock._backlog_remaining = 0
    _, written = _drain_on_a_real_session(push_lock, _replies_on_a_clock(clock, log))
    return push_lock, written, received


@pytest.mark.asyncio
async def test_the_records_within_the_unread_count_are_delivered_as_backlog() -> None:
    """After a registration into an empty list, the first N records are backlog."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c1", always_connected=False)
    received: list[tuple[bytes, bool]] = []
    _, written = _drain_on_a_real_session(
        push_lock, [_count_reply(3), *_RECORDS, _GET_LOG_ERROR]
    )

    # A registration into an empty list on a connected lock drains at once.
    push_lock.register_log_record_callback(_recorder(received))
    await _drained(push_lock)

    assert received == [
        *((record, True) for record in _RECORDS[:3]),
        *((record, False) for record in _RECORDS[3:]),
        (_GET_LOG_ERROR, False),
    ]
    assert _commands(written) == [_COUNT_READ, *[_GET_LOG] * 6]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "backlog"), [(0, False), (1, True)], ids=["no backlog", "backlog of one"]
)
async def test_a_get_log_error_with_the_dirty_bit_is_delivered_and_the_drain_reads_on(
    count: int, backlog: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A dirty GetLogError is delivered with backlog false and uses no backlog count."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:cc", always_connected=False)
    received: list[tuple[bytes, bool]] = []
    _, written = _drain_on_a_real_session(
        push_lock,
        [_count_reply(count), _DIRTY_GET_LOG_ERROR, _RECORDS[0], _GET_LOG_ERROR],
    )

    with caplog.at_level(logging.WARNING, logger="yalexs_ble.push"):
        push_lock.register_log_record_callback(_recorder(received))
        await _drained(push_lock)

    assert received == [
        (_DIRTY_GET_LOG_ERROR, False),
        (_RECORDS[0], backlog),
        (_GET_LOG_ERROR, False),
    ]
    assert _commands(written) == [_COUNT_READ, *[_GET_LOG] * 3]
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changes", "log", "expected"),
    [
        (
            [DoorStatus.OPENED, DoorStatus.CLOSED],
            [(0.0, _RECORDS[0]), (1.5, _RECORDS[1])],
            [
                (_RECORDS[0], True),
                (_GET_LOG_ERROR, False),
                (_RECORDS[1], False),
                (_GET_LOG_ERROR, False),
            ],
        ),
        (
            [LockStatus.LOCKED],
            [(1.5, _RECORDS[1])],
            [
                (_GET_LOG_ERROR, False),
                (_GET_LOG_ERROR, False),
                (_RECORDS[1], False),
                (_GET_LOG_ERROR, False),
            ],
        ),
    ],
    ids=["next drain", "same drain in the window"],
)
async def test_the_get_log_error_ends_a_backlog_the_log_ran_out_before(
    changes: list[LockStatus | DoorStatus],
    log: list[tuple[float, bytes]],
    expected: list[tuple[bytes, bool]],
) -> None:
    """A GetLogError read with backlog left ends it; a later record is not backlog."""
    with _patched_clock() as clock:
        push_lock, mock_lock, received = _activity_push_lock([], count=2)
        changed = clock[0]
        mock_lock.get_log = _log_on_a_clock(
            clock, [(changed + offset, reply) for offset, reply in log]
        )
        for change in changes:
            push_lock._update_any_state([change])
            await _drained(push_lock)

    assert received == expected
    mock_lock.unread_event_count.assert_awaited_once()


@pytest.mark.asyncio
async def test_every_callback_receives_every_reply_unchanged() -> None:
    """Every reply reaches every callback unchanged, whatever its type."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c2", always_connected=False)
    first: list[tuple[bytes, bool]] = []
    second: list[tuple[bytes, bool]] = []
    push_lock.register_log_record_callback(_recorder(first))
    push_lock.register_log_record_callback(_recorder(second))
    push_lock._backlog_remaining = 0
    replies = [
        _log_record(0x11),
        _LOCK_OPERATION_RECORD,
        _CODE_OPERATION_RECORD,
        _GET_LOG_ERROR,
    ]
    lock, written = _drain_on_a_real_session(push_lock, [*replies, _RECORDS[0]])

    await _update_and_drain(push_lock, lock)

    assert first == [(reply, False) for reply in replies]
    assert second == first
    assert _commands(written) == [_GET_LOG] * len(replies)


@pytest.mark.asyncio
async def test_the_next_get_log_waits_for_every_callback_in_registration_order() -> (
    None
):
    """No GetLog is sent until every callback has returned, each in its turn."""
    calls: list[tuple[str, bytes]] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(record: LogRecord, _backlog: bool) -> None:
        calls.append(("slow", record.raw))
        started.set()
        await release.wait()

    async def fast(record: LogRecord, _backlog: bool) -> None:
        calls.append(("fast", record.raw))

    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c3", always_connected=False)
    push_lock.register_log_record_callback(slow)
    push_lock.register_log_record_callback(fast)
    push_lock._backlog_remaining = 0
    lock, written = _drain_on_a_real_session(push_lock, [_RECORDS[0], _GET_LOG_ERROR])

    await _run_update(push_lock, lock)
    await asyncio.wait_for(started.wait(), 1)
    assert calls == [("slow", _RECORDS[0])]
    assert _commands(written) == [_GET_LOG]
    release.set()
    await _drained(push_lock)

    assert calls == [
        ("slow", _RECORDS[0]),
        ("fast", _RECORDS[0]),
        ("slow", _GET_LOG_ERROR),
        ("fast", _GET_LOG_ERROR),
    ]
    assert _commands(written) == [_GET_LOG, _GET_LOG]


@pytest.mark.asyncio
async def test_a_registration_beside_others_shares_their_flags() -> None:
    """A callback that joins a list that is not empty arms no backlog of its own."""
    push_lock, mock_lock, first = _activity_push_lock(
        [_RECORDS[0], _GET_LOG_ERROR, _RECORDS[1], _GET_LOG_ERROR], count=1
    )
    await _update_and_drain(push_lock, mock_lock)
    second: list[tuple[bytes, bool]] = []
    push_lock.register_log_record_callback(_recorder(second))
    await _drain_on_a_door_change(push_lock)

    assert first[2:] == [(_RECORDS[1], False), (_GET_LOG_ERROR, False)]
    assert second == first[2:]
    mock_lock.unread_event_count.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_registration_into_an_empty_list_arms_a_new_backlog() -> None:
    """After the last callback goes, the next registration drains with a new count."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_RECORDS[0], _GET_LOG_ERROR, _RECORDS[1], _GET_LOG_ERROR], count=1
    )
    await _update_and_drain(push_lock, mock_lock)
    push_lock._activity_callbacks.clear()
    # On a connected lock the registration starts the drain at once.
    push_lock.register_log_record_callback(_recorder(received))
    await _drained(push_lock)

    assert received == [
        (_RECORDS[0], True),
        (_GET_LOG_ERROR, False),
        (_RECORDS[1], True),
        (_GET_LOG_ERROR, False),
    ]
    assert mock_lock.unread_event_count.await_count == 2


@pytest.mark.asyncio
async def test_a_raising_callback_is_logged_and_the_drain_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A callback's exception is a warning; the others get every record."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR]
    )
    failing = AsyncMock(side_effect=ValueError("boom"))
    push_lock._activity_callbacks.insert(0, failing)

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        await _update_and_drain(push_lock, mock_lock)

    assert received == [
        (_RECORDS[0], False),
        (_RECORDS[1], False),
        (_GET_LOG_ERROR, False),
    ]
    assert failing.await_count == 3
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert [r.getMessage() for r in warnings] == [
        "Test Lock: Unexpected error in a log record callback (log_type 0x00)",
        "Test Lock: Unexpected error in a log record callback (log_type 0x00)",
        "Test Lock: Unexpected error in a log record callback (log_type 0x80)",
    ]
    assert all(r.exc_info for r in warnings)
    assert "Reading lock activity failed" not in caplog.text


async def _loop_clock_moves_on(seconds: float) -> None:
    """Run every event loop timer due within seconds from now, with no real wait."""
    loop = asyncio.get_running_loop()
    passed = asyncio.Event()
    loop.call_later(seconds, passed.set)
    real_time = loop.time
    with patch.object(loop, "time", lambda: real_time() + seconds):
        await asyncio.wait_for(passed.wait(), 1)


def _held_on_the_first_record(
    push_lock: PushLock,
    wrap: Callable[[LogRecordCallback], LogRecordCallback] = lambda held: held,
) -> tuple[asyncio.Event, asyncio.Event, list[str], LogRecordCallback]:
    """Register a log record callback whose first call returns only once released."""
    started = asyncio.Event()
    release = asyncio.Event()
    ended: list[str] = []

    async def held(_record: LogRecord, _backlog: bool) -> None:
        if started.is_set():
            return
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise
        ended.append("returned")

    callback = wrap(held)
    push_lock.register_log_record_callback(callback)
    return started, release, ended, callback


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wrap", "running", "warnings"),
    [
        (lambda held: held, LOG_RECORD_CALLBACK_WARNING_TIME - 1, []),
        (
            lambda held: held,
            LOG_RECORD_CALLBACK_WARNING_TIME + 1,
            [
                "Test Lock: A log record callback"
                " _held_on_the_first_record.<locals>.held has not returned"
                " within 2.0 seconds (log_type 0x07)"
            ],
        ),
        (
            functools.partial,
            LOG_RECORD_CALLBACK_WARNING_TIME + 1,
            [
                "Test Lock: A log record callback {callback!r} has not returned"
                " within 2.0 seconds (log_type 0x07)"
            ],
        ),
    ],
    ids=["returns-within", "returns-after", "partial-returns-after"],
)
async def test_a_callback_still_running_at_the_warning_time_logs_one_warning(
    wrap: Callable[[LogRecordCallback], LogRecordCallback],
    running: float,
    warnings: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The drain warns once for a callback running at the warning time and awaits it."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_CODE_OPERATION_RECORD, _GET_LOG_ERROR]
    )
    started, release, ended, callback = _held_on_the_first_record(push_lock, wrap)
    warnings = [warning.format(callback=callback) for warning in warnings]

    with caplog.at_level(logging.WARNING, logger="yalexs_ble.push"):
        await _run_update(push_lock, mock_lock)
        await asyncio.wait_for(started.wait(), 1)
        await _loop_clock_moves_on(running)
        assert [r.getMessage() for r in caplog.records] == warnings
        assert mock_lock.get_log.await_count == 1
        release.set()
        await _drained(push_lock)
        # A warning timer not cancelled on the callback's return would fire here.
        await _loop_clock_moves_on(LOG_RECORD_CALLBACK_WARNING_TIME + 1)

    assert [r.getMessage() for r in caplog.records] == warnings
    assert ended == ["returned"]
    assert received == [(_CODE_OPERATION_RECORD, False), (_GET_LOG_ERROR, False)]
    assert mock_lock.get_log.await_count == 2


@pytest.mark.asyncio
async def test_a_callback_running_when_the_lock_stops_is_cancelled_with_no_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop cancels a running callback with the drain, and no warning follows."""
    push_lock, mock_lock, received = _activity_push_lock([_RECORDS[0], _GET_LOG_ERROR])
    started, _, ended, _ = _held_on_the_first_record(push_lock)

    with caplog.at_level(logging.WARNING, logger="yalexs_ble.push"):
        await _run_update(push_lock, mock_lock)
        await asyncio.wait_for(started.wait(), 1)
        push_lock._cancel()
        await _drained(push_lock)
        await _loop_clock_moves_on(LOG_RECORD_CALLBACK_WARNING_TIME + 1)

    assert ended == ["cancelled"]
    assert not caplog.records
    assert received == [(_RECORDS[0], False)]
    assert mock_lock.get_log.await_count == 1


@pytest.mark.asyncio
async def test_a_drain_that_stops_early_leaves_the_rest_of_the_backlog() -> None:
    """The next drain flags the records the count still holds."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_RECORDS[0], _RECORDS[1], BleakError("bus"), *_RECORDS[2:], _GET_LOG_ERROR],
        count=5,
    )
    await _update_and_drain(push_lock, mock_lock)
    await _update_and_drain(push_lock, mock_lock)
    assert received == [
        *((record, True) for record in _RECORDS),
        (_GET_LOG_ERROR, False),
    ]
    mock_lock.unread_event_count.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_largest_readable_count_is_read() -> None:
    """A count of UNREAD_COUNT_LIMIT - 1 is read and counts its records as backlog."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:d6", always_connected=False)
    _, written = _drain_on_a_real_session(
        push_lock, [_count_reply(UNREAD_COUNT_LIMIT - 1), _RECORDS[0], _GET_LOG_ERROR]
    )
    received: list[tuple[bytes, bool]] = []

    push_lock.register_log_record_callback(_recorder(received))
    await _drained(push_lock)

    assert _commands(written) == [_COUNT_READ, _GET_LOG, _GET_LOG]
    assert received == [(_RECORDS[0], True), (_GET_LOG_ERROR, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "error", "cause"),
    [
        (UNREAD_COUNT_LIMIT, None, f"Unread count {UNREAD_COUNT_LIMIT} is not a depth"),
        (1500, None, "Unread count 1500 is not a depth"),
        (-1, None, "Unread count -1 is not a depth"),
        (0, TimeoutError(), "TimeoutError"),
    ],
    ids=["limit", "above", "negative", "unanswered"],
)
async def test_a_count_that_is_not_a_depth_or_unanswered_ends_the_drain_as_a_failure(
    count: int,
    error: Exception | None,
    cause: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A refused or unanswered count sends no GetLog, stays owed and fails the drain."""
    push_lock, mock_lock, received = _activity_push_lock([], count=count)
    if error is not None:
        mock_lock.unread_event_count = AsyncMock(side_effect=error)
    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        for _ in range(ACTIVITY_DRAIN_FAILURE_THRESHOLD):
            await _update_and_drain(push_lock, mock_lock)

    mock_lock.get_log.assert_not_awaited()
    assert received == []
    assert push_lock._activity_drain_pending is True
    lines = [r for r in caplog.records if "Reading lock activity" in r.getMessage()]
    assert [r.levelno for r in lines] == [logging.DEBUG] * (
        ACTIVITY_DRAIN_FAILURE_THRESHOLD - 1
    ) + [logging.WARNING]
    assert all(f"({cause})" in r.getMessage() for r in lines)
    assert not [r for r in caplog.records if "unread count" in r.getMessage()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replaced", "commands"),
    [
        (False, [_GET_LOG]),
        (True, [_GET_LOG, _COUNT_READ, _GET_LOG]),
    ],
    ids=["removed", "replaced"],
)
async def test_the_removal_of_the_last_callback_sends_no_further_get_log(
    replaced: bool, commands: list[tuple[int, int]]
) -> None:
    """No GetLog follows the last callback's removal; a replacement drains anew."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c4", always_connected=False)
    received: list[bytes] = []
    replacement = AsyncMock()

    async def once(record: LogRecord, _backlog: bool) -> None:
        received.append(record.raw)
        unregister()
        if replaced:
            push_lock.register_log_record_callback(replacement)

    unregister = push_lock.register_log_record_callback(once)
    push_lock._backlog_remaining = 0
    lock, written = _drain_on_a_real_session(
        push_lock, [_RECORDS[0], _count_reply(0), _GET_LOG_ERROR]
    )

    await _update_and_drain(push_lock, lock)

    assert received == [_RECORDS[0]]
    assert _commands(written) == commands
    assert replacement.await_args_list == (
        [call(parse_log_event_packet(_GET_LOG_ERROR), False)] if replaced else []
    )


@pytest.mark.asyncio
async def test_a_callback_removed_during_a_record_receives_nothing_more() -> None:
    """A callback removed while an earlier one runs receives no further record."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c5", always_connected=False)
    first: list[bytes] = []
    second: list[tuple[bytes, bool]] = []

    async def remove_second(record: LogRecord, _backlog: bool) -> None:
        if not first:
            unregister_second()
        first.append(record.raw)

    push_lock.register_log_record_callback(remove_second)
    unregister_second = push_lock.register_log_record_callback(_recorder(second))
    push_lock._backlog_remaining = 0
    lock, _ = _drain_on_a_real_session(
        push_lock, [_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR]
    )

    await _update_and_drain(push_lock, lock)

    assert first == [_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR]
    assert second == []


@pytest.mark.asyncio
async def test_a_callback_removing_itself_skips_no_other_callback() -> None:
    """A callback that removes itself leaves the later callbacks their record."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c8", always_connected=False)
    first: list[bytes] = []
    second: list[tuple[bytes, bool]] = []

    async def remove_self(record: LogRecord, _backlog: bool) -> None:
        first.append(record.raw)
        unregister_self()

    unregister_self = push_lock.register_log_record_callback(remove_self)
    push_lock.register_log_record_callback(_recorder(second))
    push_lock._backlog_remaining = 0
    replies = [_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR]
    lock, _ = _drain_on_a_real_session(push_lock, replies)

    await _update_and_drain(push_lock, lock)

    assert first == [_RECORDS[0]]
    assert second == [(reply, False) for reply in replies]


@pytest.mark.asyncio
async def test_a_backlog_armed_during_a_read_flags_its_record_and_drains_anew() -> None:
    """A registration into an emptied list during a GetLog flags that record."""
    push_lock, mock_lock, removed = _activity_push_lock([])
    received: list[tuple[bytes, bool]] = []
    replies = iter([_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR])

    async def get_log() -> bytes:
        if record not in push_lock._activity_callbacks:
            push_lock._activity_callbacks.clear()
            push_lock.register_log_record_callback(record)
        return next(replies)

    record = _recorder(received)
    mock_lock.get_log = AsyncMock(side_effect=get_log)
    mock_lock.unread_event_count = AsyncMock(return_value=1)

    await _update_and_drain(push_lock, mock_lock)

    assert removed == []
    assert received == [
        (_RECORDS[0], True),
        (_RECORDS[1], True),
        (_GET_LOG_ERROR, False),
    ]
    assert mock_lock.method_calls == [
        call.get_log(),
        call.unread_event_count(),
        call.get_log(),
        call.get_log(),
    ]


@pytest.mark.asyncio
async def test_a_backlog_armed_while_a_drain_waits_for_the_lock_is_counted_first() -> (
    None
):
    """A backlog armed while a drain waits for the operation lock has its count read."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:ca", always_connected=False)
    removed: list[tuple[bytes, bool]] = []
    received: list[tuple[bytes, bool]] = []
    unregister = push_lock.register_log_record_callback(_recorder(removed))
    push_lock._backlog_remaining = 0
    _, written = _drain_on_a_real_session(
        push_lock, [_count_reply(1), _RECORDS[0], _GET_LOG_ERROR]
    )

    async with push_lock._operation_lock:
        push_lock._update_any_state([DoorStatus.OPENED])
        # The drain starts, yields once before its read, and waits for the lock.
        for _ in range(2):
            await asyncio.sleep(0)
        unregister()
        push_lock.register_log_record_callback(_recorder(received))
    await _drained(push_lock)

    assert _commands(written) == [_COUNT_READ, _GET_LOG, _GET_LOG]
    assert removed == []
    assert received == [(_RECORDS[0], True), (_GET_LOG_ERROR, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backlog", "reads", "kept", "commands"),
    [
        (False, 0, False, []),
        (True, 0, False, []),
        (False, 1, False, [_GET_LOG]),
        (True, 0, True, [_COUNT_READ, _GET_LOG, _GET_LOG]),
    ],
    ids=["singleton-get-log", "backlog-count-read", "later-get-log", "a-reader-left"],
)
async def test_a_drain_sends_no_read_once_its_last_reader_left_during_the_wait(
    backlog: bool,
    reads: int,
    kept: bool,
    commands: list[tuple[int, int]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A read whose last reader left while it waited for the lock is not sent."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:cb", always_connected=False)
    unregister = push_lock.register_log_record_callback(_recorder([]))
    if kept:
        push_lock.register_log_record_callback(_recorder([]))
    if not backlog:
        push_lock._backlog_remaining = 0
    replies = [_RECORDS[0], _GET_LOG_ERROR]
    _, written = _drain_on_a_real_session(
        push_lock, [_count_reply(1), *replies] if backlog else replies
    )
    operation_lock = push_lock._operation_lock

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        await operation_lock.acquire()
        push_lock._update_any_state([DoorStatus.OPENED])
        # The drain starts, yields once before its read, and waits for the lock.
        for _ in range(2):
            await asyncio.sleep(0)
        for _ in range(reads):
            # Queued behind the drain, the lock comes back after the drain's read.
            operation_lock.release()
            await operation_lock.acquire()
        unregister()
        operation_lock.release()
        await _drained(push_lock)

    assert _commands(written) == commands
    # Each request sent arms the disconnect timer.
    assert (push_lock._disconnect_timer is not None) is bool(commands)
    assert "Reading lock activity" not in caplog.text


@pytest.mark.asyncio
async def test_each_new_connection_starts_a_drain_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A new connection drains at once, reading the count only with a backlog armed."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c6", always_connected=False)
    received: list[tuple[bytes, bool]] = []
    push_lock.register_log_record_callback(_recorder(received))
    first, first_written = _drain_on_a_real_session(
        push_lock, [_count_reply(1), _RECORDS[0], _GET_LOG_ERROR]
    )
    second, second_written = _drain_on_a_real_session(push_lock, [_GET_LOG_ERROR])
    push_lock._client = None

    with (
        caplog.at_level(logging.INFO, logger="yalexs_ble.push"),
        patch.object(push_lock, "_get_lock_instance", side_effect=[first, second]),
        patch.object(first, "connect", AsyncMock()),
        patch.object(second, "connect", AsyncMock()),
    ):
        await push_lock._ensure_connected()
        await _drained(push_lock)
        cast(MagicMock, first.client).is_connected = False
        await push_lock._ensure_connected()
        await _drained(push_lock)

    assert received == [
        (_RECORDS[0], True),
        (_GET_LOG_ERROR, False),
        (_GET_LOG_ERROR, False),
    ]
    assert _commands(first_written) == [_COUNT_READ, _GET_LOG, _GET_LOG]
    assert _commands(second_written) == [_GET_LOG]
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.INFO] == [
        "Test Lock: Activity log unread count: 1",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "log", "replies"),
    [
        (LockStatus.LOCKED, [_RECORDS[0]], [_RECORDS[0], _GET_LOG_ERROR]),
        (
            LockStatus.LOCKED,
            [_RECORDS[0], _RECORDS[1]],
            [_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR],
        ),
        (LockStatus.LOCKED, [], [_GET_LOG_ERROR] * _WINDOW_READS),
        (
            LockStatus.LOCKED,
            [_DIRTY_GET_LOG_ERROR, _RECORDS[0]],
            [_DIRTY_GET_LOG_ERROR, _RECORDS[0], _GET_LOG_ERROR],
        ),
        (DoorStatus.OPENED, [_RECORDS[0]], [_RECORDS[0], _GET_LOG_ERROR]),
        (DoorStatus.OPENED, [], [_GET_LOG_ERROR]),
    ],
    ids=[
        "lock-record",
        "lock-two-records",
        "lock-no-record",
        "lock-dirty-then-record",
        "door-record",
        "door-no-record",
    ],
)
async def test_a_drain_ends_at_the_get_log_error_after_a_record_or_the_window(
    change: LockStatus | DoorStatus, log: list[bytes], replies: list[bytes]
) -> None:
    """A change's drain ends at a GetLogError after a record, or after the window."""
    with _patched_clock() as clock:
        push_lock, written, received = _drain_on_a_clock(
            clock, [(clock[0], reply) for reply in log]
        )
        push_lock._update_any_state([change])
        await _drained(push_lock)

    assert _commands(written) == [_GET_LOG] * len(replies)
    assert received == [(reply, False) for reply in replies]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("always_connected", "first"),
    [
        (False, _GET_LOG_ERROR),
        (True, _GET_LOG_ERROR),
        (False, _DIRTY_GET_LOG_ERROR),
    ],
    ids=["on-demand", "always-connected", "dirty-get-log-error-first"],
)
async def test_a_record_written_after_a_settled_lock_change_is_read_in_the_window(
    always_connected: bool, first: bytes
) -> None:
    """A record written 1.5 s after a settled lock change is read in the window."""
    with _patched_clock() as clock:
        changed = clock[0]
        push_lock, written, received = _drain_on_a_clock(
            clock,
            [(changed, first), (changed + 1.5, _RECORDS[0])],
            always_connected=always_connected,
        )
        delivered: list[float] = []

        async def note_the_time(record: LogRecord, _backlog: bool) -> None:
            if record.raw == _RECORDS[0]:
                delivered.append(clock[0] - changed)

        push_lock.register_log_record_callback(note_the_time)
        push_lock._update_any_state([LockStatus.LOCKED])
        await _drained(push_lock)

    # The GetLogError after the record ends the drain, although its read started
    # inside the window.
    assert _commands(written) == [_GET_LOG] * 4
    assert received == [
        (first, False),
        (_GET_LOG_ERROR, False),
        (_RECORDS[0], False),
        (_GET_LOG_ERROR, False),
    ]
    assert len(delivered) == 1
    assert delivered[0] < ACTIVITY_DRAIN_WINDOW


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transit", "callback_time"),
    [(1.5, 0.0), (0.0, 1.5)],
    ids=["slow-reply", "long-callback"],
)
async def test_the_get_log_sent_after_the_window_reads_a_record_written_in_it(
    transit: float, callback_time: float
) -> None:
    """A record written in the window after its last read is answered is read next."""
    with _patched_clock() as clock:
        push_lock, mock_lock, received = _activity_push_lock([])
        changed = clock[0]
        # The lock answers the first GetLog, the only one sent in the window, at
        # 0.6 s and writes the record at 1.9 s; the reply's transit or the callback
        # then takes the drain past the window's end at 2.0 s.
        answer = _log_on_a_clock(clock, [(changed + 1.9, _RECORDS[0])])

        async def get_log() -> bytes:
            reply: bytes = await answer()
            clock[0] += transit
            return reply

        async def take_time(_record: LogRecord, _backlog: bool) -> None:
            clock[0] += callback_time

        mock_lock.get_log = AsyncMock(side_effect=get_log)
        push_lock.register_log_record_callback(take_time)
        push_lock._update_any_state([LockStatus.LOCKED])
        await _drained(push_lock)

    assert received == [
        (_GET_LOG_ERROR, False),
        (_RECORDS[0], False),
        (_GET_LOG_ERROR, False),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "before"),
    [
        (LockStatus.LOCKED, [_GET_LOG_ERROR, _GET_LOG_ERROR]),
        (LockStatus.LOCKED, [_RECORDS[0]]),
        (DoorStatus.OPENED, [_RECORDS[0]]),
    ],
    ids=["in-a-lock-window", "after-a-lock-record", "after-a-door-record"],
)
async def test_a_settled_lock_change_during_a_drain_reads_on_for_its_window(
    first: LockStatus | DoorStatus, before: list[bytes]
) -> None:
    """A settled lock change during a drain moves the window, and the drain reads on."""
    with _patched_clock() as clock:
        push_lock, written, received = _drain_on_a_clock(
            clock, [(clock[0], reply) for reply in before]
        )

        async def unlock_at_the_last_reply_before(
            _record: LogRecord, _backlog: bool
        ) -> None:
            if len(received) == len(before):
                push_lock._update_any_state([LockStatus.UNLOCKED])

        push_lock.register_log_record_callback(unlock_at_the_last_reply_before)
        push_lock._update_any_state([first])
        await _drained(push_lock)

    # A record read before the unlock does not count, so the drain sends
    # _WINDOW_READS from it; the drain the unlock owes then reads once.
    replies = [*before, *[_GET_LOG_ERROR] * (_WINDOW_READS + 1)]
    assert _commands(written) == [_GET_LOG] * len(replies)
    assert received == [(reply, False) for reply in replies]
    assert push_lock.lock_status is LockStatus.UNLOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("records", "warned", "count"),
    [
        (ACTIVITY_DRAIN_MARGIN - 1, False, None),
        (ACTIVITY_DRAIN_MARGIN, True, None),
        (ACTIVITY_DRAIN_MARGIN, True, 2),
    ],
    ids=[
        "ends-within-the-margin",
        "no-end-within-the-margin",
        "backlog-drain-no-end-within-the-margin",
    ],
)
async def test_the_guard_counts_reads_from_the_last_get_log_error_in_the_window(
    records: int,
    warned: bool,
    count: int | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In the window the guard counts ACTIVITY_DRAIN_MARGIN reads from a GetLogError."""
    with (
        _patched_clock() as clock,
        caplog.at_level(logging.WARNING, logger="yalexs_ble.push"),
    ):
        push_lock, mock_lock, received = _activity_push_lock([], count=count)
        changed = clock[0]
        # The first read finds the log empty; the records follow it.
        mock_lock.get_log = _log_on_a_clock(
            clock,
            [
                (changed + 1.0, _log_record(0x00, index % 256))
                for index in range(records)
            ],
        )
        push_lock._update_any_state([LockStatus.LOCKED])
        await _drained(push_lock)

    reads = 1 + min(records + 1, ACTIVITY_DRAIN_MARGIN)
    assert mock_lock.get_log.await_count == reads
    assert len(received) == reads
    assert received[0] == (_GET_LOG_ERROR, False)
    assert [r.getMessage() for r in caplog.records] == (
        [
            f"Test Lock: Activity log end not reached within {ACTIVITY_DRAIN_MARGIN} "
            f"reads; not trying again for {ACTIVITY_DRAIN_FAILURE_BACKOFF} seconds"
        ]
        if warned
        else []
    )


async def _door_opens(push_lock: PushLock, _lock: Lock) -> None:
    """The lock reports the door open."""
    push_lock._update_any_state([DoorStatus.OPENED])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start", [_door_opens, _run_update], ids=["door-change", "update-cycle"]
)
async def test_a_drain_with_no_backlog_armed_sends_get_log_first_and_no_count(
    start: Callable[[PushLock, Lock], Awaitable[None]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A drain with no backlog armed sends GetLog first and reads and logs no count."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c9", always_connected=False)
    received: list[tuple[bytes, bool]] = []
    push_lock.register_log_record_callback(_recorder(received))
    push_lock._backlog_remaining = 0
    lock, written = _drain_on_a_real_session(push_lock, [_RECORDS[0], _GET_LOG_ERROR])

    with caplog.at_level(logging.INFO, logger="yalexs_ble.push"):
        await start(push_lock, lock)
        await _drained(push_lock)

    assert _commands(written) == [_GET_LOG, _GET_LOG]
    assert received == [(_RECORDS[0], False), (_GET_LOG_ERROR, False)]
    assert not [r for r in caplog.records if r.levelno == logging.INFO]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [LockStatus.UNKNOWN, LockStatus.SHABBAT_MODE],
    ids=["unknown", "shabbat-mode"],
)
async def test_a_change_to_a_status_outside_the_position_sets_starts_no_drain(
    status: LockStatus,
) -> None:
    """A change from a position to UNKNOWN or to SHABBAT_MODE starts no drain."""
    push_lock, mock_lock, received = _activity_push_lock([_GET_LOG_ERROR])
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    await _update_and_drain(push_lock, mock_lock)
    assert mock_lock.get_log.await_count == 1

    push_lock._update_any_state([status])
    await _drained(push_lock)

    assert push_lock.lock_status is status
    assert mock_lock.get_log.await_count == 1
    assert received == [(_GET_LOG_ERROR, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transitional", "settled"),
    [
        (
            lambda push_lock: push_lock._update_any_state([LockStatus.UNLOCKING]),
            lambda push_lock: push_lock._update_any_state([LockStatus.UNLOCKED]),
        ),
        (
            lambda push_lock: push_lock._operation_write_success(_UNLOCK_OPERATION),
            lambda push_lock: push_lock._operation_result(_UNLOCK_OPERATION, True),
        ),
    ],
    ids=["pushed", "write-success"],
)
async def test_a_transitional_status_starts_no_drain_and_the_settled_one_does(
    transitional: Callable[[PushLock], None], settled: Callable[[PushLock], None]
) -> None:
    """A transitional lock status starts no drain; the settled status after it does."""
    with _patched_clock() as clock:
        push_lock, mock_lock, received = _activity_push_lock([])
        mock_lock.get_log = _log_on_a_clock(clock, [])
        await _update_and_drain(push_lock, mock_lock)

        transitional(push_lock)
        await _drained(push_lock)
        displayed = [push_lock.lock_status]
        assert mock_lock.get_log.await_count == 1

        settled(push_lock)
        await _drained(push_lock)
    displayed.append(push_lock.lock_status)
    assert displayed == [LockStatus.UNLOCKING, LockStatus.UNLOCKED]
    assert received == [(_GET_LOG_ERROR, False)] * (1 + _WINDOW_READS)


@pytest.mark.asyncio
async def test_a_keep_alive_answer_equal_to_the_display_starts_no_drain() -> None:
    """The keep-alive lock_status() answer equal to the display starts no drain."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_GET_LOG_ERROR, _RECORDS[0], _GET_LOG_ERROR], always_connected=True
    )
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    await _update_and_drain(push_lock, mock_lock)

    await _update_and_drain(push_lock, mock_lock)

    assert mock_lock.lock_status.await_count == 2
    assert push_lock.lock_status is LockStatus.LOCKED
    assert received == [(_GET_LOG_ERROR, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("queue", "queued"),
    [
        (lambda push_lock: asyncio.ensure_future(push_lock.lock()), "lock"),
        (lambda push_lock: push_lock._deferred_update(), "lock_status"),
        (lambda push_lock: push_lock._jam_hold_ended(), "lock_status"),
    ],
    ids=["lock_command", "update_cycle", "display_hold_end"],
)
async def test_a_caller_queued_behind_a_drain_read_runs_before_the_next_read(
    queue: Callable[[PushLock], Awaitable[None] | None], queued: str
) -> None:
    """A lock command, cycle, or hold's end during a GetLog runs before the next one."""
    push_lock, mock_lock, _ = _activity_push_lock([], always_connected=True)
    order: list[str] = []
    in_flight = asyncio.Event()
    answer = asyncio.Event()
    replies = iter([_RECORDS[0], _GET_LOG_ERROR])

    async def get_log() -> bytes:
        order.append("get_log")
        in_flight.set()
        await answer.wait()
        return next(replies)

    async def force_lock(**_kwargs: Any) -> None:
        order.append("lock")

    async def lock_status() -> None:
        order.append("lock_status")

    mock_lock.get_log = AsyncMock(side_effect=get_log)
    mock_lock.force_lock = AsyncMock(side_effect=force_lock)
    mock_lock.lock_status = AsyncMock(side_effect=lock_status)
    push_lock._update_any_state([DoorStatus.OPENED])
    await asyncio.wait_for(in_flight.wait(), 1)

    command = queue(push_lock)
    for _ in range(3):
        await asyncio.sleep(0)
    answer.set()
    if command is not None:
        await command
    await _drained(push_lock)
    if push_lock._update_task is not None:
        await push_lock._update_task

    assert order == ["get_log", queued, "get_log"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backlog_remaining", [0, None], ids=["get_log_reply", "unread_count_reply"]
)
async def test_a_cycle_due_in_the_turn_of_a_drain_reply_runs_before_the_next_get_log(
    backlog_remaining: int | None,
) -> None:
    """An update timer firing in a drain reply's turn polls before the next GetLog."""
    first_reply, first_read = (
        (_RECORDS[0], _GET_LOG)
        if backlog_remaining == 0
        else (_count_reply(0), _COUNT_READ)
    )
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:d4", always_connected=True)
    push_lock.register_log_record_callback(_recorder([]))
    push_lock._backlog_remaining = backlog_remaining
    lock, written = _drain_on_a_real_session(push_lock, [])
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    session = lock.session
    assert session is not None
    loop = asyncio.get_running_loop()
    log = iter([first_reply, _GET_LOG_ERROR])

    async def answer(_char: object, command: bytearray, _response: bool) -> None:
        written.append(bytes(command))
        if (command[0x01], command[0x04]) == _LOCK_STATUS_POLL:
            session._notify(0, bytearray(with_checksum(_STATUS_PUSH_LOCKED)))
        elif len(written) == 1:
            # The reply is handled in the next loop turn, as the update timer fires.
            loop.call_soon(session._notify, 0, bytearray(next(log)))
            await push_lock.update()
        else:
            session._notify(0, bytearray(next(log)))

    cast(MagicMock, lock.client).write_gatt_char = AsyncMock(side_effect=answer)

    await _drain_on_a_door_change(push_lock)
    assert push_lock._update_task is not None
    await push_lock._update_task

    assert _commands(written) == [first_read, _LOCK_STATUS_POLL, _GET_LOG]


@pytest.mark.asyncio
async def test_a_cycle_due_mid_operation_after_a_read_that_raised_backs_off() -> None:
    """After a GetLog that raised, a cycle falling due mid-operation backs off."""
    push_lock, mock_lock, _ = _activity_push_lock(
        [TimeoutError("slow")], always_connected=True
    )
    await _drain_on_a_door_change(push_lock)
    mock_lock.get_log.assert_awaited_once()
    # The floor has lapsed, so only the operation lock holds the cycle off.
    push_lock._earliest_update_time = time.monotonic() - 1.0

    await push_lock._operation_lock.acquire()
    try:
        with patch.object(
            push_lock, "_schedule_future_update_with_debounce"
        ) as mock_reschedule:
            push_lock._deferred_update()
    finally:
        push_lock._operation_lock.release()

    assert push_lock._update_task is None
    mock_reschedule.assert_called_once_with(OPERATION_IN_PROGRESS_DEFER_SECONDS)


@pytest.mark.asyncio
async def test_the_callbacks_run_with_the_operation_lock_released() -> None:
    """No callback runs while the drain holds the operation lock."""
    push_lock, mock_lock, _ = _activity_push_lock([_RECORDS[0], _GET_LOG_ERROR])
    held: list[bool] = []

    async def check(_record: LogRecord, _backlog: bool) -> None:
        held.append(push_lock._operation_lock.locked())

    push_lock.register_log_record_callback(check)
    await _update_and_drain(push_lock, mock_lock)

    assert held == [False, False]


@pytest.mark.asyncio
async def test_a_change_during_a_drain_starts_the_next_drain_after_it() -> None:
    """A status change staged during a drain starts a second drain once it ends."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_RECORDS[0], _GET_LOG_ERROR, _GET_LOG_ERROR]
    )
    staged = asyncio.Event()
    release = asyncio.Event()

    async def change_state(record: LogRecord, _backlog: bool) -> None:
        if record.raw == _RECORDS[0]:
            push_lock._update_any_state([DoorStatus.OPENED])
            staged.set()
            await release.wait()

    push_lock._activity_callbacks.insert(0, change_state)
    await _run_update(push_lock, mock_lock)
    await asyncio.wait_for(staged.wait(), 1)
    await asyncio.sleep(0)
    assert mock_lock.get_log.await_count == 1
    release.set()
    await _drained(push_lock)

    assert mock_lock.method_calls == [call.get_log()] * 3
    assert received == [
        (_RECORDS[0], False),
        (_GET_LOG_ERROR, False),
        (_GET_LOG_ERROR, False),
    ]


async def _update_on_a_new_link(push_lock: PushLock, link: MagicMock) -> None:
    """Run an update cycle that connects; its status poll answers LOCKED."""
    answer = publishing_read(push_lock, LockStatus.LOCKED)

    async def lock_status() -> None:
        # A real read waits for its answer, and the drain task runs meanwhile.
        await asyncio.sleep(0)
        await answer()

    for read in ("battery", "door_status"):
        setattr(link, read, AsyncMock())
    link.lock_status = AsyncMock(side_effect=lock_status)
    await push_lock._update()


async def _unlock_on_a_new_link(push_lock: PushLock, link: MagicMock) -> None:
    """Unlock from a displayed LOCKED on a link the command connects."""
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    async def force_unlock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        # A real write waits for the lock, and the drain task runs meanwhile.
        await asyncio.sleep(0)
        write_success_callback()
        result_callback(True)

    link.force_unlock = force_unlock
    await push_lock.unlock()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "displayed"),
    [
        (_update_on_a_new_link, LockStatus.LOCKED),
        (_unlock_on_a_new_link, LockStatus.UNLOCKED),
    ],
    ids=["update-cycle", "unlock"],
)
@pytest.mark.parametrize("count", [None, 0], ids=["singleton", "backlog"])
async def test_a_change_staged_as_the_link_comes_up_starts_no_second_drain(
    command: Callable[[PushLock, MagicMock], Awaitable[None]],
    displayed: LockStatus,
    count: int | None,
) -> None:
    """The drain a new link starts covers a change its connecting caller staged."""
    with _patched_clock() as clock:
        push_lock, link, received = _activity_push_lock([], count=count)
        link.get_log = _log_on_a_clock(clock, [])
        push_lock._client = None
        link.connect = AsyncMock()

        with patch.object(push_lock, "_get_lock_instance", return_value=link):
            await command(push_lock, link)
            await _drained(push_lock)

    assert push_lock.lock_status is displayed
    assert link.unread_event_count.await_count == (0 if count is None else 1)
    assert received == [(_GET_LOG_ERROR, False)] * _WINDOW_READS


@pytest.mark.asyncio
async def test_the_keep_alive_polls_while_a_callback_holds_the_drain() -> None:
    """An always-connected keep-alive cycle polls lock_status() during a callback."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_RECORDS[0], _GET_LOG_ERROR, _GET_LOG_ERROR], always_connected=True
    )
    mock_lock.lock_status = AsyncMock()
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def hold(record: LogRecord, _backlog: bool) -> None:
        if record.raw == _RECORDS[0]:
            # Owes the next drain, so a drain is due while this one waits.
            push_lock._update_any_state([DoorStatus.OPENED])
            waiting.set()
            await release.wait()

    push_lock.register_log_record_callback(hold)
    await _run_update(push_lock, mock_lock)
    await asyncio.wait_for(waiting.wait(), 1)

    push_lock._keep_alive()
    for _ in range(10):
        await asyncio.sleep(0)
    assert push_lock._update_task is not None
    await push_lock._update_task
    assert mock_lock.lock_status.await_count == 2
    release.set()
    await _drained(push_lock)

    assert received == [
        (_RECORDS[0], False),
        (_GET_LOG_ERROR, False),
        (_GET_LOG_ERROR, False),
    ]


@pytest.mark.asyncio
async def test_the_keep_alive_counts_from_the_last_read_of_a_drain() -> None:
    """Each drain read counts as a request, so the keep-alive is due after the last."""
    with _patched_clock() as clock:
        push_lock, mock_lock, received = _activity_push_lock([], always_connected=True)
        # The last request was 24 s ago, so the keep-alive is due in 1 s.
        push_lock._last_operation_complete_time = clock[0] - 24.0
        push_lock._reschedule_next_keep_alive()
        replies = iter([_RECORDS[0], _GET_LOG_ERROR])

        async def get_log() -> bytes:
            clock[0] += 10.0
            return next(replies)

        mock_lock.get_log = AsyncMock(side_effect=get_log)
        await _drain_on_a_door_change(push_lock)

    assert received == [(_RECORDS[0], False), (_GET_LOG_ERROR, False)]
    handle = push_lock._keep_alive_timer
    assert handle is not None
    assert (
        KEEP_ALIVE_TIME - 1 < handle.when() - push_lock.loop.time() <= KEEP_ALIVE_TIME
    )


async def _lock_drops_the_link(push_lock: PushLock) -> None:
    """The lock drops the link, so its client reports no connection."""
    cast(MagicMock, cast(Lock, push_lock._client).client).is_connected = False


async def _disconnect_timer_fires(push_lock: PushLock) -> None:
    """The disconnect timer fires, and the link is closed."""
    push_lock._disconnect_with_timer(DISCONNECT_DELAY)
    await asyncio.wait(set(push_lock._background_tasks))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dropped", "end", "ended", "failed"),
    [
        (
            ACTIVITY_DRAIN_FAILURE_THRESHOLD,
            _GET_LOG_ERROR,
            [(_GET_LOG_ERROR, False)],
            [],
        ),
        (
            ACTIVITY_DRAIN_FAILURE_THRESHOLD - 1,
            TimeoutError("slow"),
            [],
            [
                (
                    logging.DEBUG,
                    "Test Lock: Reading lock activity failed (slow), will retry.",
                )
            ],
        ),
    ],
    ids=["drains", "times-out"],
)
@pytest.mark.parametrize(
    "drop", [_lock_drops_the_link, _disconnect_timer_fires], ids=["lock", "timer"]
)
async def test_a_dropped_link_ends_the_drain_with_no_connection_and_no_failure_counted(
    drop: Callable[[PushLock], Awaitable[None]],
    dropped: int,
    end: bytes | Exception,
    ended: list[tuple[bytes, bool]],
    failed: list[tuple[int, str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A link dropped in a callback ends the drain; only the next connection drains."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c7", always_connected=False)
    received: list[tuple[bytes, bool]] = []
    # The first link's drain reads the backlog's count; the later ones reuse it.
    links = [
        _drain_on_a_real_session(
            push_lock, [_count_reply(5), record] if index == 0 else [record]
        )
        for index, record in enumerate(_RECORDS[:dropped])
    ]

    async def record_and_drop(record: LogRecord, backlog: bool) -> None:
        received.append((record.raw, backlog))
        if len(received) <= len(links):
            await drop(push_lock)

    push_lock._client = None
    push_lock.register_log_record_callback(record_and_drop)
    last = MagicMock(is_connected=True)
    last.connect = AsyncMock()
    for read in ("battery", "door_status", "lock_status"):
        setattr(last, read, AsyncMock())
    last.unread_event_count = AsyncMock(return_value=2)
    last.get_log = AsyncMock(side_effect=[*_RECORDS[dropped:], end, _RECORDS[0]])

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(
            push_lock,
            "_get_lock_instance",
            side_effect=[*(lock for lock, _ in links), last],
        ) as new_link,
    ):
        for lock, _ in links:
            with (
                patch.object(lock, "connect", AsyncMock()),
                patch.object(lock, "disconnect", AsyncMock()),
            ):
                await push_lock._ensure_connected()
                await _drained(push_lock)
            assert push_lock._activity_drain_pending is True
        # The connection this update makes starts the one drain the cycle sees.
        await push_lock._update()
        await _drained(push_lock)

    assert new_link.call_count == len(links) + 1
    assert [_commands(written) for _, written in links] == [
        [_COUNT_READ, _GET_LOG],
        *[[_GET_LOG]] * (len(links) - 1),
    ]
    last.unread_event_count.assert_not_awaited()
    assert last.get_log.await_count == len(_RECORDS) - dropped + 1
    assert received == [*((record, True) for record in _RECORDS), *ended]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if "Reading lock activity" in r.getMessage()
    ] == failed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "after_backoff"),
    [
        (TimeoutError("slow"), []),
        (TimeoutError("slow"), [TimeoutError("slow")]),
        (AttributeError("bug"), []),
    ],
    ids=["drains", "fails-again", "attribute-error"],
)
async def test_a_failed_drain_is_retried_each_cycle_until_the_backoff(
    failure: Exception, after_backoff: list[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    """Each cycle retries a failed drain; three back off, and the count restarts."""
    with (
        _patched_clock() as clock,
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        push_lock, mock_lock, received = _activity_push_lock(
            [
                *[failure] * ACTIVITY_DRAIN_FAILURE_THRESHOLD,
                *after_backoff,
                _RECORDS[0],
                _GET_LOG_ERROR,
            ],
            always_connected=True,
        )
        mock_lock.lock_status = AsyncMock()
        for _ in range(ACTIVITY_DRAIN_FAILURE_THRESHOLD):
            await _update_and_drain(push_lock, mock_lock)
        assert mock_lock.get_log.await_count == ACTIVITY_DRAIN_FAILURE_THRESHOLD

        # Held off by the backoff, then retried by each cycle after it.
        await _update_and_drain(push_lock, mock_lock)
        assert mock_lock.get_log.await_count == ACTIVITY_DRAIN_FAILURE_THRESHOLD
        clock[0] += ACTIVITY_DRAIN_FAILURE_BACKOFF
        await _update_and_drain(push_lock, mock_lock)
        await _update_and_drain(push_lock, mock_lock)

    assert mock_lock.lock_status.await_count == ACTIVITY_DRAIN_FAILURE_THRESHOLD + 3
    assert received == [(_RECORDS[0], False), (_GET_LOG_ERROR, False)]
    lines = [r for r in caplog.records if "Reading lock activity" in r.getMessage()]
    assert [r.levelno for r in lines] == [
        *[logging.DEBUG] * (ACTIVITY_DRAIN_FAILURE_THRESHOLD - 1),
        logging.WARNING,
        *[logging.DEBUG] * len(after_backoff),
    ]
    warning = lines[ACTIVITY_DRAIN_FAILURE_THRESHOLD - 1]
    assert "keeps failing" in warning.getMessage()
    assert warning.exc_info is not None
    assert warning.exc_info[1] is failure
    assert warning.exc_info[2] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("records", "dirty", "warned"),
    [
        (ACTIVITY_DRAIN_MARGIN + 1, False, False),
        (ACTIVITY_DRAIN_MARGIN + 2, False, True),
        (ACTIVITY_DRAIN_MARGIN + 2, True, True),
    ],
    ids=["ends-at-the-margin", "no-end-within-the-margin", "dirty-bit-never-clears"],
)
async def test_a_log_with_no_end_past_the_count_and_margin_backs_off(
    records: int, dirty: bool, warned: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """With no log end past the count and margin, the drain warns and backs off."""
    with _patched_clock() as clock:
        replies = [
            _DIRTY_GET_LOG_ERROR if dirty else _log_record(0x00, index % 256)
            for index in range(records)
        ]
        push_lock, mock_lock, received = _activity_push_lock(
            [*replies, _GET_LOG_ERROR], count=2
        )
        with caplog.at_level(logging.WARNING, logger="yalexs_ble.push"):
            await _update_and_drain(push_lock, mock_lock)
            await _update_and_drain(push_lock, mock_lock)

        # The count, 2, and ACTIVITY_DRAIN_MARGIN bound the reads.
        reads = min(records + 1, ACTIVITY_DRAIN_MARGIN + 2)
        assert mock_lock.get_log.await_count == reads
        assert len(received) == reads
        assert [r.getMessage() for r in caplog.records] == (
            [
                f"Test Lock: Activity log end not reached within {reads} reads; "
                f"not trying again for {ACTIVITY_DRAIN_FAILURE_BACKOFF} seconds"
            ]
            if warned
            else []
        )

        # The first cycle after the backoff drains a log that did not end.
        clock[0] += ACTIVITY_DRAIN_FAILURE_BACKOFF
        await _update_and_drain(push_lock, mock_lock)

    assert received[reads:] == ([(_GET_LOG_ERROR, False)] if warned else [])
    mock_lock.unread_event_count.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_door_change_after_stop_starts_no_drain() -> None:
    """After stop, a door change on a link still up is displayed and starts no drain."""
    push_lock, mock_lock, _ = _activity_push_lock([_GET_LOG_ERROR])

    push_lock._cancel()
    push_lock._update_any_state([DoorStatus.OPENED])
    await asyncio.gather(*push_lock._background_tasks)

    assert push_lock.door_status is DoorStatus.OPENED
    assert push_lock._activity_drain_task is None
    mock_lock.get_log.assert_not_awaited()


def _cancelling(_push_lock: PushLock) -> LogRecordCallback:
    return AsyncMock(side_effect=asyncio.CancelledError())


def _stopping(push_lock: PushLock) -> LogRecordCallback:
    async def stop(_record: LogRecord, _backlog: bool) -> None:
        push_lock._cancel()
        await asyncio.sleep(0)

    return stop


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drain", "extra", "expected"),
    [
        ([asyncio.CancelledError()], None, []),
        (
            [_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR],
            _cancelling,
            [(_RECORDS[0], False)],
        ),
        (
            [_RECORDS[0], _RECORDS[1], _GET_LOG_ERROR],
            _stopping,
            [(_RECORDS[0], False)],
        ),
    ],
    ids=["read", "callback", "stop"],
)
async def test_activity_cancel_during_drain_keeps_the_flag(
    drain: list[Any],
    extra: Callable[[PushLock], LogRecordCallback] | None,
    expected: list[tuple[bytes, bool]],
) -> None:
    """A cancellation in a read or a callback, or a stop, leaves the drain owed."""
    push_lock, mock_lock, received = _activity_push_lock(drain)
    if extra is not None:
        push_lock.register_log_record_callback(extra(push_lock))
    await _update_and_drain(push_lock, mock_lock)
    task = push_lock._activity_drain_task
    assert task is not None
    assert task.cancelled()
    assert push_lock._activity_drain_pending is True
    assert received == expected


@pytest.mark.asyncio
async def test_activity_unregister_stops_delivery_and_reads() -> None:
    """Once the last callback is unregistered nothing is read or delivered."""
    push_lock, mock_lock, received = _activity_push_lock([_GET_LOG_ERROR])
    push_lock._activity_callbacks.clear()
    unregister_received = push_lock.register_log_record_callback(_recorder(received))
    await _drained(push_lock)
    other: list[tuple[bytes, bool]] = []
    unregister_other = push_lock.register_log_record_callback(_recorder(other))
    unregister_other()
    unregister_received()
    assert push_lock._activity_callbacks == []
    push_lock._update_any_state([LockStatus.LOCKED])
    await _update_and_drain(push_lock, mock_lock)
    assert mock_lock.get_log.await_count == 1
    assert received == [(_GET_LOG_ERROR, False)]
    assert other == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        BleakError("bus"),
        TimeoutError("slow"),
        ResponseError("bad frame"),
        EOFError("eof"),
        BrokenPipeError("pipe"),
        AttributeError("attr"),
    ],
)
async def test_activity_records_before_a_failure_are_delivered(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed drain delivers what it read, keeps the flag, and is retried."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_RECORDS[0], error, _RECORDS[1], _GET_LOG_ERROR]
    )
    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        await _update_and_drain(push_lock, mock_lock)
    lines = [r for r in caplog.records if "Reading lock activity" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in lines] == [
        (
            logging.DEBUG,
            f"Test Lock: Reading lock activity failed ({error}), will retry.",
        )
    ]
    assert received == [(_RECORDS[0], False)]
    assert push_lock._activity_drain_pending is True
    await _update_and_drain(push_lock, mock_lock)
    assert received[1:] == [(_RECORDS[1], False), (_GET_LOG_ERROR, False)]
    assert push_lock._activity_drain_failures == 0


@pytest.mark.asyncio
async def test_a_failed_count_read_is_retried_by_the_next_drain() -> None:
    """A count read that fails leaves the backlog armed for the next drain."""
    push_lock, mock_lock, received = _activity_push_lock(
        [_RECORDS[0], _GET_LOG_ERROR], count=1
    )
    mock_lock.unread_event_count.side_effect = [
        TimeoutError("slow"),
        1,
    ]
    await _update_and_drain(push_lock, mock_lock)
    mock_lock.get_log.assert_not_awaited()
    assert push_lock._activity_drain_pending is True
    await _update_and_drain(push_lock, mock_lock)
    assert received == [(_RECORDS[0], True), (_GET_LOG_ERROR, False)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("background_task_failure_expected")
async def test_a_bug_in_a_drain_read_is_logged_and_leaves_the_drain_owed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A bug in a drain read is logged at ERROR, and the drain stays owed."""
    push_lock, mock_lock, _ = _activity_push_lock([ValueError("bad")])
    with caplog.at_level(logging.ERROR, logger="yalexs_ble.push"):
        await _update_and_drain(push_lock, mock_lock)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.ERROR, "Test Lock: Background task failed: bad")
    ]
    assert push_lock._activity_drain_pending is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("background_task_failure_expected")
@pytest.mark.parametrize(
    "target",
    [
        "yalexs_ble.push.parse_log_event_packet",
        "yalexs_ble.push.activity_capture.log_record",
    ],
    ids=["decode", "capture"],
)
async def test_a_bug_in_the_decode_or_capture_is_an_error_not_a_drain_failure(
    target: str, caplog: pytest.LogCaptureFixture
) -> None:
    """An AttributeError in the decode or capture is an ERROR; the drain stays owed."""
    push_lock, mock_lock, received = _activity_push_lock([_RECORDS[0], _GET_LOG_ERROR])
    with (
        patch(target, side_effect=AttributeError("bug")),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        await _update_and_drain(push_lock, mock_lock)

    assert [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.levelno >= logging.WARNING
    ] == [(logging.ERROR, "Test Lock: Background task failed: bug")]
    assert not [r for r in caplog.records if "Reading lock activity" in r.getMessage()]
    assert push_lock._activity_drain_pending is True
    assert received == []


_CAPTURE_LOGGER = "yalexs_ble.activity_capture"
# Upper case, so the tests pin that log_record lower-cases the address.
_CAPTURE_ADDRESS = "AA:BB:CC:DD:EE:E0"
# The capture logger of the lock at _CAPTURE_ADDRESS, written out so a test fails
# if log_record names it differently.
_LOCK_CAPTURE_LOGGER = f"{_CAPTURE_LOGGER}.aabbccddeee0"


@pytest.fixture
def logger_levels() -> Iterator[Callable[[str, int], None]]:
    """Set the levels of named loggers for the test, and restore each after it."""
    # caplog.set_level also sets its handler's level, which would hide the debug
    # lines a row at info must show absent.
    saved: dict[str, int] = {}

    def set_level(name: str, level: int) -> None:
        logger = logging.getLogger(name)
        saved.setdefault(name, logger.level)
        logger.setLevel(level)

    yield set_level
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


def _capture_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """The records logged on the capture's per-lock loggers."""
    return [r for r in caplog.records if r.name.startswith(f"{_CAPTURE_LOGGER}.")]


def _record_lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, str]]:
    """The fields of each capture line, by key."""
    return [
        dict(field.split("=", 1) for field in r.getMessage().split(" ") if "=" in field)
        for r in _capture_records(caplog)
    ]


async def _start(push_lock: PushLock) -> None:
    """Run start() for a lock the host's Bluetooth stack does not know."""
    with patch("yalexs_ble.push.get_device", AsyncMock(return_value=None)):
        await push_lock.start()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "logger",
    ["yalexs_ble", _CAPTURE_LOGGER, _LOCK_CAPTURE_LOGGER],
    ids=["yalexs_ble", "module logger", "lock's logger"],
)
async def test_debug_for_the_capture_logger_prints_each_reply_before_its_callback(
    logger: str,
    logger_levels: Callable[[str, int], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Debug inherited or set on the lock's logger prints each reply first."""
    logger_levels(logger, logging.DEBUG)
    push_lock = _named_push_lock(_CAPTURE_ADDRESS, always_connected=False)
    lines_at_callback: list[int] = []

    async def count_lines(_record: LogRecord, _backlog: bool) -> None:
        lines_at_callback.append(len(_capture_records(caplog)))

    push_lock.register_log_record_callback(count_lines)
    _, written = _drain_on_a_real_session(
        push_lock, [_count_reply(0), _RECORDS[0], _GET_LOG_ERROR]
    )

    await _drain_on_a_door_change(push_lock)

    assert _commands(written) == [_COUNT_READ, _GET_LOG, _GET_LOG]
    assert [
        (r.name, r.levelno, line["log_type"])
        for r, line in zip(_capture_records(caplog), _record_lines(caplog), strict=True)
    ] == [
        (_LOCK_CAPTURE_LOGGER, logging.DEBUG, "0x00"),
        (_LOCK_CAPTURE_LOGGER, logging.DEBUG, "0x80"),
    ]
    assert lines_at_callback == [1, 2]


@pytest.mark.asyncio
async def test_the_capture_with_no_reader_writes_no_command_and_prints_no_line(
    logger_levels: Callable[[str, int], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no reader, a connection and a lock change read nothing and print nothing."""
    logger_levels(_CAPTURE_LOGGER, logging.DEBUG)
    push_lock = _named_push_lock(_CAPTURE_ADDRESS, always_connected=False)
    await _start(push_lock)
    lock, written = _drain_on_a_real_session(
        push_lock, [_count_reply(0), _RECORDS[0], _GET_LOG_ERROR]
    )
    push_lock._client = None

    with (
        patch.object(push_lock, "_get_lock_instance", return_value=lock),
        patch.object(lock, "connect", AsyncMock()),
    ):
        await push_lock._ensure_connected()
    push_lock._update_any_state([LockStatus.LOCKED])
    await _drained(push_lock)

    assert written == []
    assert _capture_records(caplog) == []
    received: list[tuple[bytes, bool]] = []
    push_lock.register_log_record_callback(_recorder(received))
    await _drained(push_lock)
    assert _commands(written) == [_COUNT_READ, _GET_LOG, _GET_LOG]
    assert [line["log_type"] for line in _record_lines(caplog)] == ["0x00", "0x80"]


@pytest.mark.asyncio
async def test_a_reader_registered_after_start_gets_the_backlog_drain_with_its_lines(
    logger_levels: Callable[[str, int], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The first reader after start() arms the backlog; each line holds its reply."""
    logger_levels(_CAPTURE_LOGGER, logging.DEBUG)
    push_lock = _named_push_lock(_CAPTURE_ADDRESS, always_connected=False)
    await _start(push_lock)
    _, written = _drain_on_a_real_session(
        push_lock, [_count_reply(1), _RECORDS[0], _GET_LOG_ERROR]
    )
    received: list[tuple[bytes, bool]] = []

    push_lock.register_log_record_callback(_recorder(received))
    await _drained(push_lock)

    assert _commands(written) == [_COUNT_READ, _GET_LOG, _GET_LOG]
    assert received == [(_RECORDS[0], True), (_GET_LOG_ERROR, False)]
    assert [
        (line["log_type"], line["backlog"], line["raw"])
        for line in _record_lines(caplog)
    ] == [
        ("0x00", "True", _RECORDS[0].hex()),
        ("0x80", "False", _GET_LOG_ERROR.hex()),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "levels",
    [
        {},
        {f"{_CAPTURE_LOGGER}.aabbccddeee9": logging.DEBUG},
        {"yalexs_ble": logging.DEBUG, _CAPTURE_LOGGER: logging.INFO},
    ],
    ids=["no logger at debug", "another lock's logger", "module logger at info"],
)
async def test_without_debug_for_the_capture_logger_no_line_and_no_decode_run(
    levels: dict[str, int],
    logger_levels: Callable[[str, int], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without debug for the lock's logger, the capture prints and decodes nothing."""
    for name, level in levels.items():
        logger_levels(name, level)
    push_lock = _named_push_lock(_CAPTURE_ADDRESS, always_connected=False)
    received: list[tuple[bytes, bool]] = []
    push_lock.register_log_record_callback(_recorder(received))
    _drain_on_a_real_session(push_lock, [_count_reply(0), _RECORDS[0], _GET_LOG_ERROR])

    # Patched in activity_capture only, because the drain decodes every reply for
    # its readers.
    with patch(
        "yalexs_ble.activity_capture.parse_log_event_packet",
        wraps=parse_log_event_packet,
    ) as parse:
        await _drain_on_a_door_change(push_lock)

    assert received == [(_RECORDS[0], False), (_GET_LOG_ERROR, False)]
    assert _capture_records(caplog) == []
    parse.assert_not_called()


@pytest.mark.asyncio
async def test_the_capture_on_a_lock_whose_link_is_down_schedules_nothing_in_an_hour(
    logger_levels: Callable[[str, int], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An hour with the link down schedules no update and makes no connection."""
    logger_levels("yalexs_ble", logging.DEBUG)
    logger_levels(_CAPTURE_LOGGER, logging.DEBUG)
    push_lock = _named_push_lock(_CAPTURE_ADDRESS, always_connected=False)
    push_lock.register_log_record_callback(_recorder([]))
    await _start(push_lock)
    loop = asyncio.get_running_loop()
    an_hour_passed = asyncio.Event()
    loop.call_later(3600, an_hour_passed.set)
    real_time = loop.time

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock()) as connect,
        patch.object(loop, "time", lambda: real_time() + 3601),
    ):
        await asyncio.wait_for(an_hour_passed.wait(), 1)
        for _ in range(3):
            await asyncio.sleep(0)

    assert an_hour_passed.is_set()
    connect.assert_not_awaited()
    assert not [r for r in caplog.records if "Scheduling update" in r.getMessage()]
    assert _capture_records(caplog) == []


@pytest.mark.asyncio
async def test_a_level_raised_during_a_drain_prints_from_the_next_reply(
    logger_levels: Callable[[str, int], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Debug set on the lock's logger between two replies prints the second only."""
    push_lock = _named_push_lock(_CAPTURE_ADDRESS, always_connected=False)
    await _start(push_lock)
    _, written = _drain_on_a_real_session(
        push_lock, [_count_reply(0), _RECORDS[0], _GET_LOG_ERROR]
    )

    async def raise_the_level(_record: LogRecord, _backlog: bool) -> None:
        logger_levels(_LOCK_CAPTURE_LOGGER, logging.DEBUG)

    push_lock.register_log_record_callback(raise_the_level)
    await _drained(push_lock)

    assert _commands(written) == [_COUNT_READ, _GET_LOG, _GET_LOG]
    assert [line["log_type"] for line in _record_lines(caplog)] == ["0x80"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "since_change"),
    [
        (DoorStatus.OPENED, ["-"]),
        (LockStatus.LOCKED, ["0.600", "1.200", "1.800", "2.400", "3.000"]),
    ],
    ids=["no lock change", "lock change"],
)
async def test_since_change_counts_monotonic_seconds_from_the_settled_lock_change(
    change: LockStatus | DoorStatus,
    since_change: list[str],
    logger_levels: Callable[[str, int], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """since_change is "-" with no settled lock change, else the seconds since it."""
    logger_levels(_CAPTURE_LOGGER, logging.DEBUG)
    with _patched_clock() as clock:
        push_lock, _, _ = _drain_on_a_clock(clock, [])
        push_lock._update_any_state([change])
        await _drained(push_lock)

    assert [line["since_change"] for line in _record_lines(caplog)] == since_change


# ---------------------------------------------------------------------------
# Lock operations completed by their own op-response
# ---------------------------------------------------------------------------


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "op_attr", "complete_state"),
    [
        ("lock", "force_lock", LockStatus.LOCKED),
        ("unlock", "force_unlock", LockStatus.UNLOCKED),
        ("securemode", "force_securemode", LockStatus.SECUREMODE),
        ("unlatch", "force_unlatch", LockStatus.UNLATCHED),
    ],
)
async def test_execute_lock_operation_success_stamps_complete_state(
    method: str, op_attr: str, complete_state: LockStatus
) -> None:
    """A completed force_* advances the state to the completed status."""
    push_lock = _operational_push_lock()
    mock_lock = MagicMock()

    async def succeed(write_success_callback, result_callback):
        write_success_callback()
        result_callback(True)

    setattr(mock_lock, op_attr, AsyncMock(side_effect=succeed))

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await getattr(push_lock, method)()

    getattr(mock_lock, op_attr).assert_awaited_once()
    assert push_lock.lock_status == complete_state


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["lock", "unlock", "securemode", "unlatch"])
async def test_a_lock_operation_while_not_running_raises_not_running_unsent(
    method: str,
) -> None:
    """A lock operation on a PushLock that is not running raises NotRunningError
    and connects to nothing."""
    push_lock = _operational_push_lock()
    push_lock._running = False

    with (
        patch.object(
            push_lock, "_ensure_connected", new_callable=AsyncMock
        ) as ensure_connected,
        pytest.raises(
            NotRunningError, match="Lock operation not possible because not running"
        ),
    ):
        await getattr(push_lock, method)()

    ensure_connected.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_lock_operation_stopped_between_attempts_is_not_sent_again() -> None:
    """A stop before the retry ends the operation with its result unknown."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def _stopped_in_flight(write_success_callback, result_callback):
        write_success_callback()
        push_lock._running = False
        raise BleakError("the link dropped")

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(side_effect=_stopped_in_flight)
    ensure_connected = AsyncMock(return_value=mock_lock)
    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(
            ResultUnknownError,
            match="stopped during Lock operation; its result is unknown",
        ),
    ):
        await push_lock.lock()

    ensure_connected.assert_awaited_once()
    mock_lock.force_lock.assert_awaited_once()
    assert push_lock.lock_status == LockStatus.LOCKING


@pytest.mark.asyncio
async def test_a_lock_operation_stopped_after_the_last_write_is_unknown() -> None:
    """A stop after the last attempt's write ends in ResultUnknownError."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:7f")
    writes = 0

    async def _stopped_in_flight_on_the_last_attempt(**_: Any) -> None:
        nonlocal writes
        writes += 1
        if writes < DEFAULT_ATTEMPTS:
            raise BleakError("link dropped after the write")
        push_lock._cancel()
        raise DisconnectedError("stopping")

    mock_lock = MagicMock(
        force_lock=AsyncMock(side_effect=_stopped_in_flight_on_the_last_attempt)
    )
    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(
            ResultUnknownError, match="stopped during Lock operation"
        ) as raised,
    ):
        await push_lock.lock()
    await asyncio.sleep(0)

    assert isinstance(raised.value.__cause__, DisconnectedError)
    assert mock_lock.force_lock.await_count == DEFAULT_ATTEMPTS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "op_attr", "transitional"),
    [
        ("lock", "force_lock", LockStatus.LOCKING),
        ("unlock", "force_unlock", LockStatus.UNLOCKING),
        # From an unknown position securemode may have to lock first.
        ("securemode", "force_securemode", LockStatus.LOCKING),
        ("unlatch", "force_unlatch", LockStatus.UNLATCHING),
    ],
)
async def test_a_failure_op_response_displays_jammed_inside_the_window(
    method: str, op_attr: str, transitional: LockStatus
) -> None:
    """A failure JAMMED fed inside the window is displayed and the error is raised."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:2b")
    events: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: events.append(ls.lock))

    mock_lock = MagicMock()

    async def operation(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts the transitional on the display
        push_lock._state_callback([LockStatus.JAMMED])
        result_callback(False)
        raise OperationFailedError(op_attr, OperationError.MECH_POSITION)

    setattr(mock_lock, op_attr, operation)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationFailedError),
    ):
        await getattr(push_lock, method)()

    assert events == [transitional, LockStatus.JAMMED]
    assert push_lock.secure_status is LockStatus.JAMMED
    assert push_lock._last_operation_complete_time != NEVER_TIME


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "operation", "expected"),
    [
        (
            (LockStatus.UNLOCKED, LockStatus.UNLOCKED),
            "lock",
            [
                (LockStatus.LOCKING, LockStatus.UNLOCKED),
                (LockStatus.LOCKED, LockStatus.UNLOCKED),
            ],
        ),
        (
            (LockStatus.SECUREMODE, LockStatus.LOCKED),
            "lock",
            [
                (LockStatus.LOCKING, LockStatus.UNLOCKED),
                (LockStatus.LOCKED, LockStatus.UNLOCKED),
            ],
        ),
        (
            (LockStatus.LOCKED, LockStatus.UNLOCKED),
            "securemode",
            [
                (LockStatus.LOCKED, LockStatus.LOCKING),
                (LockStatus.SECUREMODE, LockStatus.LOCKED),
            ],
        ),
        (
            (LockStatus.UNLOCKED, LockStatus.UNLOCKED),
            "securemode",
            [
                (LockStatus.LOCKING, LockStatus.LOCKING),
                (LockStatus.SECUREMODE, LockStatus.LOCKED),
            ],
        ),
        (
            (LockStatus.SECUREMODE, LockStatus.LOCKED),
            "securemode",
            [
                (LockStatus.SECUREMODE, LockStatus.LOCKING),
                (LockStatus.SECUREMODE, LockStatus.LOCKED),
            ],
        ),
        (
            (LockStatus.LOCKED, LockStatus.UNLOCKED),
            "unlock",
            [
                (LockStatus.UNLOCKING, LockStatus.UNLOCKED),
                (LockStatus.UNLOCKED, LockStatus.UNLOCKED),
            ],
        ),
        (
            (LockStatus.SECUREMODE, LockStatus.LOCKED),
            "unlock",
            [
                (LockStatus.UNLOCKING, LockStatus.UNLOCKING),
                (LockStatus.UNLOCKED, LockStatus.UNLOCKED),
            ],
        ),
        (
            (LockStatus.SECUREMODE, LockStatus.LOCKED),
            "unlatch",
            [
                (LockStatus.UNLATCHING, LockStatus.UNLOCKING),
                (LockStatus.UNLATCHED, LockStatus.UNLOCKED),
            ],
        ),
        (
            (LockStatus.LOCKED, LockStatus.UNLOCKED),
            "unlatch",
            [
                (LockStatus.UNLATCHING, LockStatus.UNLOCKED),
                (LockStatus.UNLATCHED, LockStatus.UNLOCKED),
            ],
        ),
    ],
    ids=[
        "lock_unlocked_to_locked",
        "lock_secured_to_locked",
        "securemode_locked_to_secured",
        "securemode_unlocked_to_secured",
        "securemode_already_secured_moves_only_secure",
        "unlock_locked_to_unlocked",
        "unlock_secured_to_unlocked",
        "unlatch_secured_to_unlatched",
        "unlatch_locked_to_unlatched",
    ],
)
async def test_secure_projection_invariant_table(
    start: tuple[LockStatus, LockStatus],
    operation: str,
    expected: list[tuple[LockStatus, LockStatus]],
) -> None:
    """Each operation publishes the expected (main, secure) pairs."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:61")
    push_lock._lock_state = _known_state(start[0], secure=start[1])
    emissions: list[tuple[LockStatus, LockStatus]] = []
    push_lock.register_callback(
        lambda ls, li, ci: emissions.append((ls.lock, ls.secure))
    )

    async def force_operation(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()
        push_lock._state_callback([start[0]])
        result_callback(True)

    mock_lock = MagicMock()
    setattr(mock_lock, f"force_{operation}", force_operation)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update"),
    ):
        await getattr(push_lock, operation)()

    assert emissions == expected


@pytest.mark.asyncio
async def test_settled_securemode_push_is_not_a_securing_transitional() -> None:
    """A SECUREMODE push outside an operation is a settled secured position."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:63")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    push_lock._state_callback([LockStatus.SECUREMODE])

    assert push_lock.lock_status is LockStatus.SECUREMODE
    assert push_lock.secure_status is LockStatus.LOCKED


@pytest.mark.asyncio
async def test_the_securing_display_is_not_a_position_the_lock_holds() -> None:
    """A securing display must not suppress the follow-up status poll."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:6a")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    push_lock._operation_write_success(_SECUREMODE_OPERATION)

    assert push_lock.secure_status is LockStatus.LOCKING
    assert LockStatus not in push_lock._seen_this_session


@pytest.mark.asyncio
async def test_retried_unlock_keeps_the_secure_transitional() -> None:
    """A second write-success of a retried unlock keeps secure UNLOCKING."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:65")
    push_lock._lock_state = _known_state(
        LockStatus.SECUREMODE, secure=LockStatus.LOCKED
    )

    # Attempt 1 writes, then fails retryably.
    push_lock._operation_write_success(_UNLOCK_OPERATION)
    push_lock._close_operation_window()
    assert push_lock.secure_status is LockStatus.UNLOCKING

    # Attempt 2 writes and stamps the same pending state.
    push_lock._operation_write_success(_UNLOCK_OPERATION)
    assert (push_lock.lock_status, push_lock.secure_status) == (
        LockStatus.UNLOCKING,
        LockStatus.UNLOCKING,
    )


@pytest.mark.asyncio
async def test_a_cancelled_securemode_keeps_the_pair_and_polls_at_the_debounce():
    """A securemode cancelled mid-motion keeps the pair and polls at the debounce."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:6b")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    pairs: list[tuple[LockStatus, LockStatus]] = []
    push_lock.register_callback(lambda ls, li, ci: pairs.append((ls.lock, ls.secure)))
    lock, session, client = _lock_on_a_real_session(push_lock)
    ack = with_checksum(_ACK_SECUREMODE)
    client.write_gatt_char = AsyncMock(
        side_effect=_write_returning_first(session, [ack])
    )

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
    ):
        op = asyncio.create_task(push_lock.securemode())
        # Let the acknowledgment be handled and the op-response wait begin.
        for _ in range(50):
            await asyncio.sleep(0)
        assert session._ack_future is None
        assert session._notify_future is not None
        op.cancel()
        with pytest.raises(asyncio.CancelledError):
            await op

    assert pairs == [(LockStatus.LOCKED, LockStatus.LOCKING)]
    assert (push_lock.lock_status, push_lock.secure_status) == (
        LockStatus.LOCKED,
        LockStatus.LOCKING,
    )
    schedule.assert_called_once_with(LOCK_STALE_STATE_DEBOUNCE_DELAY)


@pytest.mark.asyncio
async def test_operation_exit_at_the_exact_deadline_schedules_the_poll() -> None:
    """An operation exiting exactly at the hold deadline schedules the poll."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:6d")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    push_lock._jammed_hold_deadline = 1000.0 + JAMMED_HOLD_TIME

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
    ):
        clock[0] = 1000.0 + JAMMED_HOLD_TIME
        push_lock._finalize_operation()

    schedule.assert_called_once_with(KEEP_ALIVE_TIME)


@pytest.mark.asyncio
async def test_deferred_update_defers_inside_the_stale_state_window() -> None:
    """An update inside the floor is re-armed for its remainder, starting no task."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:51")
    push_lock._earliest_update_time = time.monotonic() + LOCK_STALE_STATE_DEBOUNCE_DELAY

    with patch.object(push_lock, "_schedule_future_update") as mock_reschedule:
        push_lock._deferred_update()

    mock_reschedule.assert_called_once()
    assert 0 < mock_reschedule.call_args.args[0] <= LOCK_STALE_STATE_DEBOUNCE_DELAY
    assert push_lock._update_task is None


@pytest.mark.asyncio
async def test_failed_operation_anchors_the_stale_state_debounce() -> None:
    """A failed force_* holds the next cycle off as a completed one does."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:39")
    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(
        side_effect=OperationIncompleteError("no op-response")
    )
    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()
    assert push_lock.lock_status == LockStatus.UNKNOWN

    with patch.object(push_lock, "_schedule_future_update") as mock_reschedule:
        push_lock._deferred_update()

    assert push_lock._update_task is None
    (delay,) = mock_reschedule.call_args.args
    assert 0 < delay <= LOCK_STALE_STATE_DEBOUNCE_DELAY


@pytest.mark.asyncio
async def test_deferred_update_backs_off_while_an_operation_holds_the_lock() -> None:
    """A cycle falling due mid-operation backs off rather than queueing."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:38")
    # The floor has lapsed, so only the operation lock holds the cycle off.
    push_lock._earliest_update_time = time.monotonic() - 1.0

    await push_lock._operation_lock.acquire()
    try:
        with patch.object(
            push_lock, "_schedule_future_update_with_debounce"
        ) as mock_reschedule:
            push_lock._deferred_update()
    finally:
        push_lock._operation_lock.release()

    assert push_lock._update_task is None
    mock_reschedule.assert_called_once_with(OPERATION_IN_PROGRESS_DEFER_SECONDS)


@pytest.mark.asyncio
async def test_a_cycle_queued_behind_an_operation_yields_to_the_exits_poll() -> None:
    """A cycle queued behind an operation leaves the exit's poll standing."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:37")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    push_lock._first_update_future = asyncio.get_running_loop().create_future()
    mock_lock = _answering_lock(push_lock)
    proceed = asyncio.Event()

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()
        await proceed.wait()
        result_callback(True)

    mock_lock.force_lock = force_lock
    finalize = push_lock._finalize_operation
    exit_handles: list[asyncio.TimerHandle | None] = []

    def finalize_and_record() -> None:
        finalize()
        exit_handles.append(push_lock._cancel_deferred_update)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_finalize_operation", side_effect=finalize_and_record),
    ):
        op = asyncio.create_task(push_lock.lock())
        await asyncio.sleep(0)  # the operation holds the lock, past write-success
        cycle = asyncio.create_task(push_lock._execute_deferred_update())
        await asyncio.sleep(0)  # the cycle's task queues on the operation lock
        proceed.set()
        await op
        await cycle

    mock_lock.lock_status.assert_not_awaited()
    (exit_handle,) = exit_handles
    assert exit_handle is not None
    assert push_lock._cancel_deferred_update is exit_handle
    assert (
        KEEP_ALIVE_TIME - 1
        < exit_handle.when() - push_lock.loop.time()
        <= KEEP_ALIVE_TIME
    )
    assert not push_lock._first_update_future.done()


@pytest.mark.asyncio
async def test_a_queued_cycle_with_no_standing_timer_rearms_for_the_floor() -> None:
    """A cycle held by the floor with no timer standing re-arms for the remainder."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:73")
    now = time.monotonic()
    push_lock._earliest_update_time = now + LOCK_STALE_STATE_DEBOUNCE_DELAY

    assert push_lock._wait_for_the_floor(now) is True
    handle = push_lock._cancel_deferred_update
    assert handle is not None
    assert (
        LOCK_STALE_STATE_DEBOUNCE_DELAY - 1
        < handle.when() - push_lock.loop.time()
        <= LOCK_STALE_STATE_DEBOUNCE_DELAY
    )
    push_lock._cancel_future_update()

    push_lock._earliest_update_time = now - 1.0
    assert push_lock._wait_for_the_floor(now) is False
    assert push_lock._cancel_deferred_update is None


@pytest.mark.asyncio
async def test_lock_stamps_transitional_only_at_write_success():
    """LOCKING is stamped exactly once, at write-success, never at issue time."""
    push_lock = _operational_push_lock()
    order: list[tuple[str, LockStatus | None]] = []

    def cb(lock_state, lock_info, connection_info):
        order.append(("state", lock_state.lock))

    push_lock.register_callback(cb)

    mock_lock = MagicMock()

    async def force_lock(write_success_callback, result_callback):
        order.append(("write_success", None))
        write_success_callback()
        result_callback(True)

    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    first_state_index = next(i for i, ev in enumerate(order) if ev[0] == "state")
    assert first_state_index > order.index(("write_success", None))
    assert [ev for ev in order if ev == ("state", LockStatus.LOCKING)] == [
        ("state", LockStatus.LOCKING)
    ]
    assert order[-1] == ("state", LockStatus.LOCKED)
    assert push_lock.lock_status == LockStatus.LOCKED


@pytest.mark.asyncio
async def test_window_filters_foreign_settle_until_close():
    """A position is dropped while the window is open and admitted after."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    push_lock._operation_window_open = True
    push_lock._update_any_state([LockStatus.LOCKED])
    assert push_lock.lock_status == LockStatus.UNLOCKED

    push_lock._close_operation_window()
    push_lock._update_any_state([LockStatus.LOCKED])
    assert push_lock.lock_status == LockStatus.LOCKED


@pytest.mark.asyncio
async def test_window_admits_the_door_member():
    """Only the lock member of a call is filtered mid-window."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    push_lock._operation_window_open = True

    push_lock._update_any_state([DoorStatus.OPENED, LockStatus.LOCKED])

    assert push_lock.door_status == DoorStatus.OPENED
    assert push_lock.lock_status == LockStatus.UNLOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "op_attr", "operation"),
    [
        (DisconnectedError("dropped before write"), "force_lock", "lock"),
        (OperationIncompleteError("errored write"), "force_unlatch", "unlatch"),
    ],
)
async def test_failure_before_write_success_closes_window_displays_unknown(
    exc, op_attr, operation
):
    """A failure before write-success closes the window and displays UNKNOWN."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    mock_lock = MagicMock()
    setattr(mock_lock, op_attr, AsyncMock(side_effect=exc))

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(type(exc)),
    ):
        await getattr(push_lock, operation)()

    assert push_lock._operation_window_open is False
    assert push_lock.lock_status == LockStatus.UNKNOWN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "op_attr", "operation"),
    [
        (OperationIncompleteError("no op-response"), "force_lock", "lock"),
        (OperationIncompleteError("after write"), "force_unlatch", "unlatch"),
        (OperationIncompleteError("no op-response"), "force_securemode", "securemode"),
    ],
)
async def test_nonretryable_after_write_stamps_unknown(exc, op_attr, operation):
    """A non-retryable failure after write-success is not retried and stamps UNKNOWN."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    mock_lock = MagicMock()

    async def force_op(write_success_callback, result_callback):
        write_success_callback()  # puts the transitional on the display
        raise exc

    mock_op = AsyncMock(side_effect=force_op)
    setattr(mock_lock, op_attr, mock_op)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(type(exc)),
    ):
        await getattr(push_lock, operation)()

    assert mock_op.await_count == 1
    assert push_lock._operation_window_open is False
    assert push_lock.lock_status == LockStatus.UNKNOWN
    assert push_lock.secure_status is LockStatus.UNKNOWN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("write_succeeds", "issued_after", "expected"),
    [
        (False, 6.0, LockStatus.JAMMED),
        (True, 6.0, LockStatus.UNKNOWN),
        (False, 3.0, LockStatus.JAMMED),
        (True, 3.0, LockStatus.JAMMED),
    ],
    ids=[
        "no_write_success",
        "write_success",
        "no_write_success_within_the_precedence_time",
        "write_success_within_the_precedence_time",
    ],
)
async def test_a_failed_unlatch_under_a_hold_displays_by_the_write(
    write_succeeds: bool, issued_after: float, expected: LockStatus
) -> None:
    """A held jam survives an unlatch with no write-success, or one under precedence."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:69")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    async def force_unlatch(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        if write_succeeds:
            write_success_callback()
        raise OperationIncompleteError("failed after the write was attempted")

    mock_lock = MagicMock()
    mock_lock.force_unlatch = force_unlatch

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + issued_after
        with pytest.raises(OperationIncompleteError):
            await push_lock.unlatch()

    assert push_lock._operation_outcome == LockStatus.UNKNOWN
    assert push_lock.lock_status == expected


@pytest.mark.asyncio
async def test_queued_second_operation_does_not_reset_the_first_outcome():
    """A second operation queued mid-flight cannot erase the first's outcome."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:5c")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    states: list[LockStatus] = []

    def cb(lock_state, lock_info, connection_info):
        states.append(lock_state.lock)

    push_lock.register_callback(cb)

    proceed = asyncio.Event()
    first_attempt = True

    async def force_lock(write_success_callback, result_callback):
        nonlocal first_attempt
        if first_attempt:
            first_attempt = False
            write_success_callback()  # puts LOCKING on the display
            await proceed.wait()
            raise OperationIncompleteError("no op-response")
        write_success_callback()  # the second operation succeeds
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        first = asyncio.create_task(push_lock.lock())
        await asyncio.sleep(0)  # the first operation is past write-success
        second = asyncio.create_task(push_lock.lock())
        await asyncio.sleep(0)  # the second caller queues on the operation lock
        proceed.set()
        with pytest.raises(OperationIncompleteError):
            await first
        await second

    assert states == [
        LockStatus.LOCKING,
        LockStatus.UNKNOWN,
        LockStatus.LOCKING,
        LockStatus.LOCKED,
    ]


@pytest.mark.asyncio
async def test_cancelled_queued_operation_leaves_the_window_alone():
    """A queued operation cancelled while waiting changes nothing."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:2c")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    proceed = asyncio.Event()

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()  # puts LOCKING on the display
        await proceed.wait()
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        first = asyncio.create_task(push_lock.lock())
        await asyncio.sleep(0)  # the first operation is past write-success
        second = asyncio.create_task(push_lock.lock())
        await asyncio.sleep(0)  # the second caller queues on the operation lock
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        assert push_lock._operation_window_open is True
        proceed.set()
        await first

    assert push_lock.lock_status == LockStatus.LOCKED


@pytest.mark.asyncio
async def test_retry_restamps_at_write_success_without_unknown():
    """A retry after write-success keeps LOCKING on display and emits no UNKNOWN."""
    push_lock = _operational_push_lock()
    events: list[LockStatus] = []

    def cb(lock_state, lock_info, connection_info):
        events.append(lock_state.lock)

    push_lock.register_callback(cb)

    after_each_hook: list[tuple[LockStatus, bool]] = []
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()  # puts LOCKING on the display
        after_each_hook.append(
            (push_lock.lock_status, push_lock._operation_window_open)
        )
        if attempts == 1:
            raise DisconnectedError("dropped before ack")
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
    ):
        await push_lock.lock()

    assert attempts == 2
    assert after_each_hook == [
        (LockStatus.LOCKING, True),
        (LockStatus.LOCKING, True),
    ]
    # The second stamp is a no-op, so LOCKING is emitted once.
    assert LockStatus.UNKNOWN not in events
    assert events == [LockStatus.LOCKING, LockStatus.LOCKED]
    assert push_lock.lock_status == LockStatus.LOCKED


@pytest.mark.asyncio
async def test_a_settled_status_between_attempts_reaches_the_display():
    """A settled reading delivered between attempts reaches the display."""
    push_lock = _operational_push_lock()
    events: list[LockStatus] = []

    def cb(lock_state, lock_info, connection_info):
        events.append(lock_state.lock)

    push_lock.register_callback(cb)

    attempts = 0
    connects = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()  # puts LOCKING on the display
        if attempts == 1:
            raise DisconnectedError("dropped before ack")
        result_callback(True)

    def connect() -> MagicMock:
        nonlocal connects
        connects += 1
        if connects == 2:
            # Delivered as the second attempt connects, where the window is closed.
            push_lock._update_any_state([LockStatus.LOCKED])
        return mock_lock

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(side_effect=connect)),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
    ):
        await push_lock.lock()

    assert attempts == 2
    assert events == [
        LockStatus.LOCKING,
        LockStatus.LOCKED,
        LockStatus.LOCKING,
        LockStatus.LOCKED,
    ]
    assert push_lock.lock_status == LockStatus.LOCKED


@pytest.mark.asyncio
async def test_a_failure_before_any_write_replaces_a_reported_transitional():
    """A non-retryable failure with no write-success leaves UNKNOWN on the display."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKING)

    mock_lock = MagicMock()
    mock_lock.force_unlock = AsyncMock(
        side_effect=OperationIncompleteError("before write")
    )

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.unlock()

    assert push_lock.lock_status == LockStatus.UNKNOWN


@pytest.mark.asyncio
async def test_an_operation_settling_after_the_stop_arms_nothing():
    """An operation ending after the watcher stopped leaves no timer behind."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def _stop_then_fail(write_success_callback, result_callback):
        write_success_callback()
        push_lock._running = False
        raise OperationIncompleteError("no op-response, and we were stopped")

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(side_effect=_stop_then_fail)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert push_lock._operation_window_open is False
    assert push_lock._cancel_deferred_update is None
    # The unknown position _finalize_operation would otherwise have applied.
    assert push_lock.lock_status == LockStatus.LOCKING


@pytest.mark.asyncio
async def test_a_stop_mid_operation_keeps_the_owed_poll_and_the_floor():
    """The stopped exit still stamps the owed poll and the stale-state floor."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def _stop_then_fail(write_success_callback, result_callback):
        write_success_callback()
        push_lock._running = False
        raise OperationIncompleteError("no op-response, and we were stopped")

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(side_effect=_stop_then_fail)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert push_lock._force_lock_status_poll is True
    assert push_lock._earliest_update_time > time.monotonic()


@pytest.mark.asyncio
async def test_an_operation_ending_while_stopped_discards_the_jams_time():
    """An operation that ends while the watcher is stopped discards the jam's time."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:2d")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def _jam_then_stop_then_fail(write_success_callback, result_callback):
        write_success_callback()
        push_lock._update_any_state([LockStatus.JAMMED])
        push_lock._running = False
        raise OperationIncompleteError("no op-response, and we were stopped")

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(side_effect=_jam_then_stop_then_fail)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    # The stopped exit reset the jam's time, so the jam takes no precedence here.
    push_lock._running = True
    with (
        patch.object(
            push_lock,
            "_ensure_connected",
            AsyncMock(side_effect=DisconnectedError("no link")),
        ),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(DisconnectedError),
    ):
        await push_lock.unlock()

    assert push_lock.lock_status == LockStatus.UNKNOWN


@pytest.mark.asyncio
async def test_a_jam_inside_the_window_is_displayed_when_it_arrives() -> None:
    """A jam received while the window is open is displayed when it arrives."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))

    mock_lock = MagicMock()

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()  # puts LOCKING on the display
        push_lock._update_any_state([LockStatus.JAMMED])
        assert push_lock.lock_status is LockStatus.JAMMED
        result_callback(True)

    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    assert emissions == [LockStatus.LOCKING, LockStatus.JAMMED]
    assert push_lock.lock_status == LockStatus.JAMMED


def test_manual_intervention_statuses_is_public_and_complete() -> None:
    """The set is importable from the package and names all three statuses."""
    assert {
        LockStatus.UNKNOWN_01,
        LockStatus.UNKNOWN_06,
        LockStatus.JAMMED,
    } == yalexs_ble.MANUAL_INTERVENTION_STATUSES
    assert "MANUAL_INTERVENTION_STATUSES" in yalexs_ble.__all__


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setup_condition",
    [LockStatus.UNKNOWN_01, LockStatus.UNKNOWN_06],
)
async def test_a_setup_condition_inside_the_window_reaches_the_display(
    setup_condition: LockStatus,
) -> None:
    """Calibration and polarity discovery survive the window as a jam does."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))

    mock_lock = MagicMock()

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()  # puts LOCKING on the display
        push_lock._update_any_state([setup_condition])
        assert push_lock.lock_status is setup_condition
        result_callback(True)

    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    assert emissions == [LockStatus.LOCKING, setup_condition]
    assert push_lock.lock_status is setup_condition


@pytest.mark.asyncio
async def test_jam_inside_the_window_replaces_the_unknown_of_a_lost_result() -> None:
    """A jam reported inside the window replaces the UNKNOWN of a lost result."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    mock_lock = MagicMock()

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()
        push_lock._update_any_state([LockStatus.JAMMED])
        raise OperationIncompleteError("no op-response")

    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert push_lock.lock_status == LockStatus.JAMMED
    assert push_lock._operation_window_open is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        DisconnectedError("dropped after the jam was reported"),
        BleakError("the write failed"),
        TimeoutError("no acknowledgment"),
        ResponseError("a malformed response"),
        AuthError("the attempt failed"),
    ],
    ids=lambda error: type(error).__name__,
)
@pytest.mark.parametrize(
    "jam_before_the_issue",
    [False, True],
    ids=["jam-inside-the-window", "jam-3-s-before-the-issue"],
)
async def test_a_retryable_failure_under_precedence_ends_the_attempts(
    caplog: pytest.LogCaptureFixture, jam_before_the_issue: bool, error: Exception
) -> None:
    """A retryable failure within the precedence time of a jam does not re-send."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b0")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    # Two below the re-auth latch, so the one failure counted stays below it.
    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)
    for _ in range(AUTH_FAILURE_TO_START_REAUTH - 2):
        _AUTH_FAILURE_HISTORY.auth_failed(push_lock.address)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        if not jam_before_the_issue:
            write_success_callback()
            push_lock._update_any_state([LockStatus.JAMMED])
        raise error

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock
    teardown = AsyncMock()
    sleep = AsyncMock()
    caplog.set_level(logging.DEBUG, logger="yalexs_ble.push")

    try:
        with (
            _patched_clock() as clock,
            patch.object(
                push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
            ),
            patch.object(push_lock, "_async_handle_disconnected", teardown),
            patch("yalexs_ble.push.asyncio.sleep", sleep),
        ):
            start = clock[0]
            if jam_before_the_issue:
                push_lock._update_any_state([LockStatus.JAMMED])
                clock[0] = start + 3.0
            with pytest.raises(OperationIncompleteError) as excinfo:
                await push_lock.lock()

        if isinstance(error, AuthError):
            teardown.assert_not_awaited()
            assert not _AUTH_FAILURE_HISTORY.should_raise(push_lock.address)
            _AUTH_FAILURE_HISTORY.auth_failed(push_lock.address)
            assert _AUTH_FAILURE_HISTORY.should_raise(push_lock.address)
        else:
            teardown.assert_awaited_once_with(error)
        assert [r for r in caplog.records if "retrying" in r.getMessage()] == []
        sleep.assert_not_awaited()
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)

    assert excinfo.value.__cause__ is error
    assert attempts == 1
    assert push_lock.lock_status == LockStatus.JAMMED
    assert push_lock._operation_window_open is False
    assert repr(error) in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        BleakNotFoundError("the lock was not found"),
        KeycodeError(Commands.KEYCODE_COMMIT, 0x06),
        TypeError("the attempt failed"),
        AuthError("the attempt failed"),
    ],
    ids=lambda error: type(error).__name__,
)
@pytest.mark.parametrize(
    "jam_before_the_issue",
    [False, True],
    ids=["jam-inside-the-window", "jam-3-s-before-the-issue"],
)
async def test_a_failure_the_wrapper_does_not_retry_propagates_under_precedence(
    jam_before_the_issue: bool, error: Exception
) -> None:
    """A failure the wrapper does not retry propagates as itself under precedence."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b1")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    # One below the re-auth latch, where the wrapper raises an AuthError.
    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)
    for _ in range(AUTH_FAILURE_TO_START_REAUTH - 1):
        _AUTH_FAILURE_HISTORY.auth_failed(push_lock.address)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        if not jam_before_the_issue:
            write_success_callback()
            push_lock._update_any_state([LockStatus.JAMMED])
        raise error

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    try:
        with (
            _patched_clock() as clock,
            patch.object(
                push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
            ),
            patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        ):
            start = clock[0]
            if jam_before_the_issue:
                push_lock._update_any_state([LockStatus.JAMMED])
                clock[0] = start + 3.0
            with pytest.raises(type(error)) as excinfo:
                await push_lock.lock()
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)

    assert excinfo.value is error
    assert attempts == 1
    assert push_lock.lock_status == LockStatus.JAMMED
    assert push_lock._operation_window_open is False
    if isinstance(error, AuthError):
        assert push_lock.auth == AuthState(successful=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (DisconnectedError("dropped after the jam was reported"), DisconnectedError),
        (BleakError("nope"), BleakError),
        (AuthError("the attempt failed"), DisconnectedError),
    ],
    ids=["DisconnectedError", "BleakError", "AuthError"],
)
async def test_the_last_attempt_under_precedence_raises_as_without_a_jam(
    error: Exception, raised: type[Exception]
) -> None:
    """The last attempt raises as it would without a jam, with JAMMED on display."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b2")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        if attempts == DEFAULT_ATTEMPTS:
            write_success_callback()
            push_lock._update_any_state([LockStatus.JAMMED])
        raise error

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    try:
        with (
            patch.object(
                push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
            ),
            patch.object(push_lock, "_async_handle_disconnected", AsyncMock()),
            patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
            pytest.raises(raised) as excinfo,
        ):
            await push_lock.lock()
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)

    if isinstance(error, AuthError):
        assert excinfo.value.__cause__ is error
    else:
        assert excinfo.value is error
    assert attempts == DEFAULT_ATTEMPTS
    assert push_lock.lock_status == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_jam_reported_during_the_teardown_ends_the_attempts() -> None:
    """A jam reported while the link is torn down ends the attempts after one write."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b3")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()
        raise DisconnectedError("dropped before any jam was reported")

    async def teardown_delivering_a_jam(_exc: Exception) -> None:
        push_lock._update_any_state([LockStatus.JAMMED])

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(
            push_lock,
            "_async_handle_disconnected",
            AsyncMock(side_effect=teardown_delivering_a_jam),
        ),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert attempts == 1
    assert push_lock.lock_status == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_jam_reported_while_a_retry_connects_ends_the_attempts() -> None:
    """A jam reported while the retry reconnects ends the attempts before its write."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b8")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    attempts = 0
    connects = 0
    error = DisconnectedError("dropped before any jam was reported")

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()
        raise error

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    async def connect() -> MagicMock:
        nonlocal connects
        connects += 1
        if connects == 2:
            push_lock._update_any_state([LockStatus.JAMMED])
        return mock_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(side_effect=connect)),
        patch.object(push_lock, "_async_handle_disconnected", AsyncMock()),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(OperationIncompleteError) as excinfo,
    ):
        await push_lock.lock()

    assert excinfo.value.__cause__ is error
    assert connects == 2
    assert attempts == 1
    assert push_lock._operation_outcome == LockStatus.UNKNOWN
    assert push_lock.lock_status == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_jam_reported_during_the_backoff_ends_the_attempts() -> None:
    """A jam reported during the backoff ends the attempts before the retry's write."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b9")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)
    attempts = 0
    error = AuthError("the attempt failed")

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()
        # AuthError is the one retried failure whose backoff keeps the link.
        raise error

    async def backoff_delivering_a_jam(_delay: float) -> None:
        push_lock._update_any_state([LockStatus.JAMMED])

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock
    sleep = AsyncMock(side_effect=backoff_delivering_a_jam)
    connect = AsyncMock(return_value=mock_lock)

    try:
        with (
            patch.object(push_lock, "_ensure_connected", connect),
            patch("yalexs_ble.push.asyncio.sleep", sleep),
            pytest.raises(OperationIncompleteError) as excinfo,
        ):
            await push_lock.lock()
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)

    assert excinfo.value.__cause__ is error
    sleep.assert_awaited_once_with(0.25)
    assert connect.await_count == 2
    assert attempts == 1
    assert push_lock._operation_outcome == LockStatus.UNKNOWN
    assert push_lock.lock_status == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_command_within_the_precedence_time_gets_its_first_attempt() -> None:
    """The first attempt of a command issued 3 s after a jam connects and writes."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b6")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    calls = 0
    writes = 0

    async def force_operation(write_success_callback, result_callback):
        nonlocal calls, writes
        calls += 1
        if calls == 1:
            raise DisconnectedError("dropped before the write")
        writes += 1
        write_success_callback()
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_operation
    mock_lock.force_unlock = force_operation

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_async_handle_disconnected", AsyncMock()),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
    ):
        start = clock[0]
        await push_lock.lock()
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 3.0
        await push_lock.unlock()

    assert calls == 3
    assert writes == 2
    assert push_lock.lock_status == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_failure_under_precedence_tears_the_link_down_before_the_exit() -> None:
    """An always-connected lock's link is torn down before the exit's debounce poll."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:b7")
    push_lock._always_connected = True
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    client = MagicMock(is_connected=True, disconnect=AsyncMock())
    push_lock._client = client

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()
        push_lock._update_any_state([LockStatus.JAMMED])
        raise BleakError("the write failed")

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock
    client_at_the_exit: list[object] = []

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(
            push_lock,
            "_schedule_future_update_with_debounce",
            side_effect=lambda _: client_at_the_exit.append(push_lock._client),
        ) as scheduled,
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert client_at_the_exit == [None]
    client.disconnect.assert_awaited_once()
    scheduled.assert_called_once_with(LOCK_STALE_STATE_DEBOUNCE_DELAY)
    assert push_lock.lock_status == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_failure_under_precedence_drops_the_idle_timer_and_the_link() -> None:
    """A demand lock loses its idle timer and link; a live hold leaves no exit poll."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:ba")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    attempts = 0
    timer_during_the_attempt: list[object] = []

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        timer_during_the_attempt.append(push_lock._disconnect_timer)
        write_success_callback()
        push_lock._update_any_state([LockStatus.JAMMED])
        raise TimeoutError("no acknowledgment")

    client = MagicMock(is_connected=True, disconnect=AsyncMock())
    client.force_lock = force_lock
    push_lock._client = client

    with (
        patch.object(push_lock, "_schedule_future_update_with_debounce") as scheduled,
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert attempts == 1
    assert timer_during_the_attempt[0] is not None
    assert (push_lock._disconnect_timer, push_lock._client) == (None, None)
    client.disconnect.assert_awaited_once()
    assert push_lock.lock_status == LockStatus.JAMMED
    assert push_lock._jam_hold_live()
    scheduled.assert_not_called()


@pytest.mark.asyncio
async def test_a_retryable_failure_after_the_precedence_time_re_sends() -> None:
    """A retryable failure re-sends when the jam is older than the precedence time."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:80")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise DisconnectedError("write failed")
        write_success_callback()
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 6.0
        await push_lock.lock()

    assert attempts == 2
    assert push_lock.lock_status is LockStatus.LOCKED


# Lock-opcode acks for a plain lock and a securemode, op-responses, and
# LOCK_ONLY status pushes carrying a jam, Unlocked, and Locked.
_ACK_LOCK = "aa0b00000000000000000000000000000200"
_ACK_SECUREMODE = "aa0b00000400000000000000000000000200"
_OP_RESPONSE_OK = "bb0b00000000000000000000000000000200"
_OP_RESPONSE_JAMMED = "bb0b000000000000000000000000001f0200"
_STATUS_PUSH_JAMMED = "bb0200000200000007000000000000000000"
_STATUS_PUSH_UNLOCKED = "bb0200000200000003000000000000000000"
_STATUS_PUSH_LOCKED = "bb0200000200000005000000000000000000"


@contextmanager
def _patched_clock() -> Iterator[list[float]]:
    """Patch push.py's clock and return the cell that holds it.

    Started from the real clock so a time left at NEVER_TIME never reads as recent.
    """
    clock = [time.monotonic()]
    with patch("yalexs_ble.push.time", SimpleNamespace(monotonic=lambda: clock[0])):
        yield clock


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


def _lock_on_a_real_session(push_lock: PushLock) -> tuple[Lock, Session, MagicMock]:
    """A connected Lock on a real Session whose frames reach push_lock unencrypted.

    Built as the push lock builds it, so every hook it wires is live.
    """
    push_lock._ble_device = MagicMock(address=push_lock.address)
    lock = push_lock._get_lock_instance()
    client = MagicMock(is_connected=True, disconnect=AsyncMock())
    session = Session(
        client,
        push_lock.name,
        asyncio.Lock(),
        set(),
        lock._failed_write_disconnects,
        lock._internal_state_callback,
    )
    session.cipher_encrypt = Cipher(
        algorithms.AES(bytes(16)),
        modes.CBC(bytes(16)),
    ).encryptor()
    lock.client = client
    lock.session = session
    lock.secure_session = MagicMock()
    return lock, session, client


@pytest.mark.asyncio
async def test_a_failed_battery_write_leaves_the_next_command_a_fresh_connection() -> (
    None
):
    """The battery poll swallows the failed write; the next command reconnects."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:f2")
    lock, _, client = _lock_on_a_real_session(push_lock)
    push_lock._client = lock

    async def drop_the_link() -> None:
        client.is_connected = False
        lock.disconnected()

    client.write_gatt_char = AsyncMock(side_effect=BleakError("write failed"))
    client.disconnect = AsyncMock(side_effect=drop_the_link)
    fresh = AsyncMock(is_connected=True)

    with patch.object(push_lock, "_get_lock_instance", return_value=fresh):
        await push_lock._locked_update()

    assert client.write_gatt_char.await_count == 1
    fresh.connect.assert_awaited_once()
    fresh.lock_status.assert_awaited_once()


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("report", "raised"),
    [
        ([_OP_RESPONSE_JAMMED], OperationFailedError),
        ([_STATUS_PUSH_JAMMED, _OP_RESPONSE_OK], None),
    ],
    ids=["failure-op-response", "status-push"],
)
async def test_a_jam_reported_before_the_write_returns_never_leaves_the_display(
    report: list[str], raised: type[Exception] | None
) -> None:
    """A jam the lock reports before the write call returns never leaves the display."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:70")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, *report)]
    client.write_gatt_char = AsyncMock(side_effect=_write_delivering(session, frames))

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        pytest.raises(raised) if raised is not None else nullcontext(),
    ):
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert emissions == [LockStatus.JAMMED]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("write_error", "raised"),
    [
        (BleakError("write failed"), OperationIncompleteError),
        (TypeError("write failed"), TypeError),
    ],
    ids=["retried-error", "error-not-retried"],
)
async def test_a_jam_reported_before_the_write_returns_ends_the_attempts(
    write_error: Exception, raised: type[Exception]
) -> None:
    """A jam reported before the write returns ends the attempt ladder."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:71")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    lock, session, client = _lock_on_a_real_session(push_lock)
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(
            session,
            [with_checksum(_STATUS_PUSH_JAMMED)],
            write_error,
        )
    )

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(raised),
    ):
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_command_issued_within_the_precedence_time_keeps_the_jam_on_display():
    """A command issued within the precedence time leaves the jam on display."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:81")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    client.write_gatt_char = AsyncMock(side_effect=_write_delivering(session, frames))

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 3.0
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert emissions == [LockStatus.JAMMED]
    assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_command_issued_after_the_precedence_time_shows_its_result():
    """A command issued after the precedence time shows its transitional and result."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:82")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    client.write_gatt_char = AsyncMock(
        side_effect=_write_returning_first(session, frames)
    )

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 6.0
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert emissions == [LockStatus.JAMMED, LockStatus.LOCKING, LockStatus.LOCKED]
    assert push_lock.lock_status is LockStatus.LOCKED


@pytest.mark.asyncio
async def test_a_jam_pushed_during_the_connect_keeps_the_display() -> None:
    """A jam pushed while the command connects keeps the display."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:83")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    client.write_gatt_char = AsyncMock(side_effect=_write_delivering(session, frames))

    def connect_with_a_jam_pushed() -> Lock:
        session._notify(0, bytearray(with_checksum(_STATUS_PUSH_JAMMED)))
        return lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(side_effect=connect_with_a_jam_pushed)
    ):
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert emissions == [LockStatus.JAMMED]
    assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("write", "emitted"),
    [
        (
            _write_returning_first,
            [LockStatus.JAMMED, LockStatus.LOCKING, LockStatus.JAMMED],
        ),
        (_write_delivering, [LockStatus.JAMMED]),
    ],
    ids=["handled-after-the-write-returned", "handled-before-the-write-returned"],
)
async def test_a_re_jam_after_the_precedence_time_shows_the_attempt(
    write: Callable[[Session, Sequence[bytes | bytearray]], Callable[..., None]],
    emitted: list[LockStatus],
) -> None:
    """A re-jam against a command past the precedence time leaves JAMMED on display."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:84")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_JAMMED)]
    client.write_gatt_char = AsyncMock(side_effect=write(session, frames))

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 6.0
        with pytest.raises(OperationFailedError):
            await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert emissions == emitted
    assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
async def test_an_op_response_before_write_success_shows_no_transitional() -> None:
    """An op-response handled before the write returns leaves no transitional."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:a0")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    client.write_gatt_char = AsyncMock(side_effect=_write_delivering(session, frames))
    write_success = push_lock._operation_write_success
    window_after_write_success: list[bool] = []

    def record_the_window(*args: Any) -> None:
        write_success(*args)
        window_after_write_success.append(push_lock._operation_window_open)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch.object(
            push_lock, "_operation_write_success", side_effect=record_the_window
        ),
    ):
        await push_lock.lock()

    assert emissions == [LockStatus.LOCKED]
    assert window_after_write_success == [False]


@pytest.mark.asyncio
async def test_a_jam_reported_after_the_op_response_follows_the_end_state() -> None:
    """A jam the lock reports after the op-response follows the end state."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:a1")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [
        with_checksum(frame)
        for frame in (_ACK_LOCK, _OP_RESPONSE_OK, _STATUS_PUSH_JAMMED)
    ]
    client.write_gatt_char = AsyncMock(
        side_effect=_write_returning_first(session, frames)
    )

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.lock()

    assert emissions == [LockStatus.LOCKING, LockStatus.LOCKED, LockStatus.JAMMED]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before_the_exit",
    [True, False],
    ids=["handled-before-the-exit", "handled-after-the-exit"],
)
async def test_the_push_after_the_op_response_is_admitted_before_or_after_the_exit(
    before_the_exit: bool,
) -> None:
    """A push handled after the op-response is admitted wherever the exit falls."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:a2")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    push = with_checksum(_STATUS_PUSH_UNLOCKED)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    if before_the_exit:
        frames.append(push)
    client.write_gatt_char = AsyncMock(
        side_effect=_write_returning_first(session, frames)
    )

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.lock()
        if not before_the_exit:
            session._notify(0, bytearray(push))

    assert emissions == [LockStatus.LOCKING, LockStatus.LOCKED, LockStatus.UNLOCKED]


@pytest.mark.asyncio
async def test_an_op_response_after_a_stop_leaves_the_display_alone() -> None:
    """An op-response after a stop closes the window and updates nothing."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:a3")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    window_after_the_op_response: list[bool] = []

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()
        push_lock._running = False
        result_callback(True)
        window_after_the_op_response.append(push_lock._operation_window_open)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    assert window_after_the_op_response == [False]
    assert push_lock.lock_status is LockStatus.LOCKING


@pytest.mark.asyncio
async def test_the_window_opens_as_the_command_is_sent() -> None:
    """The window opens as the command is sent and the transitional is displayed."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:a4")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    seen: list[tuple[bool, LockStatus]] = []

    async def force_lock(write_success_callback, result_callback):
        seen.append((push_lock._operation_window_open, push_lock.lock_status))
        write_success_callback()
        seen.append((push_lock._operation_window_open, push_lock.lock_status))
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    assert seen == [(True, LockStatus.UNLOCKED), (True, LockStatus.LOCKING)]
    assert push_lock.lock_status is LockStatus.LOCKED


@pytest.mark.asyncio
async def test_a_status_handled_before_write_success_is_refused() -> None:
    """A status handled during the write, before write-success, is refused."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:a5")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    inside = _write_delivering(session, [with_checksum(_STATUS_PUSH_LOCKED)])
    after = _write_returning_first(
        session,
        [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)],
    )

    def write(*args: object) -> None:
        inside(*args)
        after(*args)

    client.write_gatt_char = AsyncMock(side_effect=write)

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.lock()

    assert emissions == [LockStatus.LOCKING, LockStatus.LOCKED]


@pytest.mark.asyncio
async def test_precedence_is_read_from_the_issue_time_not_the_stamp() -> None:
    """Precedence is read from the command's issue time, not from its write's return."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:85")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    deliver = _write_delivering(session, frames)

    def write_returning_late(*args: object) -> None:
        clock[0] = start + 6.0
        deliver(*args)

    client.write_gatt_char = AsyncMock(side_effect=write_returning_late)

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 4.0
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert emissions == [LockStatus.JAMMED]
    assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_stop_ends_the_precedence_of_a_reported_jam() -> None:
    """A jam reported before a stop takes no precedence after a restart."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:86")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        push_lock._cancel()
        await asyncio.gather(*push_lock._background_tasks)
        push_lock._running = True
        emissions: list[LockStatus] = []
        push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
        clock[0] = start + 3.0
        await push_lock.lock()

    assert push_lock._last_jam_event_time == NEVER_TIME
    assert emissions == [LockStatus.LOCKING, LockStatus.LOCKED]


@pytest.mark.asyncio
async def test_a_stop_during_a_command_keeps_the_jams_precedence() -> None:
    """A stop and restart during a command leave the jam's precedence in place."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:8a")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()
        # Stopped and restarted while the command is in flight, so _cancel leaves
        # the jam's time alone.
        push_lock._update_any_state([LockStatus.JAMMED])
        push_lock._cancel()
        push_lock._running = True
        raise DisconnectedError("dropped after the jam was reported")

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert attempts == 1
    assert push_lock.lock_status is LockStatus.JAMMED
    await asyncio.gather(*push_lock._background_tasks)


@pytest.mark.asyncio
async def test_a_repeated_jam_report_restarts_the_precedence_time() -> None:
    """A repeated jam report restarts the precedence time."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:8b")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        emissions: list[LockStatus] = []
        push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
        clock[0] = start + 20.0
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 23.0
        await push_lock.lock()

    assert emissions == []
    assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
async def test_a_jam_displayed_during_a_command_counts_from_its_report() -> None:
    """The precedence time runs from the lock's report, not from the exit."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:8c")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))

    async def jam_then_lose_the_result(write_success_callback, result_callback):
        write_success_callback()
        clock[0] = start + 1.0
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 12.0
        raise OperationIncompleteError("acknowledged, and no op-response")

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = jam_then_lose_the_result

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
    ):
        start = clock[0]
        with pytest.raises(OperationIncompleteError):
            await push_lock.lock()

        assert emissions == [LockStatus.LOCKING, LockStatus.JAMMED]
        assert push_lock._last_jam_event_time == start + 1.0

        clock[0] = start + 14.0
        mock_lock.force_lock = force_lock
        await push_lock.lock()

    assert emissions == [
        LockStatus.LOCKING,
        LockStatus.JAMMED,
        LockStatus.LOCKING,
        LockStatus.LOCKED,
    ]
    assert push_lock.lock_status is LockStatus.LOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "emitted", "poll_delay"),
    [
        (None, [LockStatus.LOCKING, LockStatus.LOCKED], KEEP_ALIVE_TIME),
        (
            OperationIncompleteError("acknowledged, and no op-response"),
            [LockStatus.LOCKING, LockStatus.UNKNOWN],
            LOCK_STALE_STATE_DEBOUNCE_DELAY,
        ),
    ],
    ids=["success", "op-response-lost"],
)
async def test_a_command_over_a_position_admitted_after_a_jam_shows_its_result(
    failure: Exception | None, emitted: list[LockStatus], poll_delay: float
) -> None:
    """A command over a position admitted after the jam shows its own result."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:88")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def force_lock(write_success_callback, result_callback):
        write_success_callback()
        if failure is not None:
            raise failure
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update") as scheduled,
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        # The hold has lapsed when the lock reports the jam again, so the
        # position that follows is admitted.
        clock[0] = start + 31.0
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 32.0
        push_lock._update_any_state([LockStatus.UNLOCKED])
        emissions: list[LockStatus] = []
        push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
        clock[0] = start + 34.0
        if failure is None:
            await push_lock.lock()
        else:
            with pytest.raises(OperationIncompleteError):
                await push_lock.lock()

    assert emissions == emitted
    scheduled.assert_called_once_with(poll_delay)


@pytest.mark.asyncio
async def test_a_failure_over_a_position_admitted_after_a_jam_is_not_retried() -> None:
    """A failure over a position admitted after a jam is not retried."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:8d")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()
        raise DisconnectedError("dropped after the write")

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update") as scheduled,
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        # The hold has lapsed when the lock reports the jam again, so the
        # position that follows is admitted.
        clock[0] = start + 31.0
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 32.0
        push_lock._update_any_state([LockStatus.UNLOCKED])
        emissions: list[LockStatus] = []
        push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
        clock[0] = start + 34.0
        with pytest.raises(OperationIncompleteError):
            await push_lock.lock()

    assert attempts == 1
    assert emissions == [LockStatus.LOCKING, LockStatus.UNKNOWN]
    scheduled.assert_called_once_with(LOCK_STALE_STATE_DEBOUNCE_DELAY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("issued_after", "displayed", "hold_stands"),
    [(3.0, LockStatus.JAMMED, True), (6.0, LockStatus.LOCKED, False)],
    ids=["within-the-precedence-time", "after-the-precedence-time"],
)
async def test_a_new_operation_writes_through_a_live_jam_hold(
    issued_after: float, displayed: LockStatus, hold_stands: bool
) -> None:
    """A command issued while a jam is on display reaches the lock."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    attempts = 0

    async def force_lock(write_success_callback, result_callback):
        nonlocal attempts
        attempts += 1
        write_success_callback()
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        held_deadline = push_lock._jammed_hold_deadline
        clock[0] = start + issued_after
        await push_lock.lock()

    assert attempts == 1
    assert push_lock.lock_status is displayed
    assert push_lock._jammed_hold_deadline == (
        held_deadline if hold_stands else NEVER_TIME
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("report", "issued_after", "displayed", "hold_stands"),
    [
        ([_OP_RESPONSE_OK], 6.0, LockStatus.LOCKED, False),
        ([_OP_RESPONSE_OK], 3.0, LockStatus.JAMMED, True),
        ([_STATUS_PUSH_JAMMED, _OP_RESPONSE_OK], 6.0, LockStatus.JAMMED, True),
        ([_STATUS_PUSH_JAMMED, _OP_RESPONSE_OK], 3.0, LockStatus.JAMMED, True),
    ],
    ids=[
        "answer-after-the-precedence-time",
        "answer-within-the-precedence-time",
        "jam-reported-with-the-answer-after-the-precedence-time",
        "jam-reported-with-the-answer-within-the-precedence-time",
    ],
)
async def test_the_locks_answer_releases_the_hold_when_the_write_then_fails(
    report: list[str], issued_after: float, displayed: LockStatus, hold_stands: bool
) -> None:
    """The answer releases the hold if the write fails and no jam takes precedence."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:75")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, *report)]
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, frames, BleakError("write failed"))
    )

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        held_deadline = push_lock._jammed_hold_deadline
        clock[0] = start + issued_after
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert push_lock.lock_status is displayed
    if _STATUS_PUSH_JAMMED in report:
        assert push_lock._jammed_hold_deadline == clock[0] + JAMMED_HOLD_TIME
    else:
        assert push_lock._jammed_hold_deadline == (
            held_deadline if hold_stands else NEVER_TIME
        )


@pytest.mark.asyncio
async def test_a_jam_reported_during_a_command_under_a_hold_does_not_flap() -> None:
    """A jam reported during a command issued under a hold never leaves the display."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:90")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    client.write_gatt_char = AsyncMock(side_effect=_write_delivering(session, frames))

    def connect_with_a_jam_pushed() -> Lock:
        session._notify(0, bytearray(with_checksum(_STATUS_PUSH_JAMMED)))
        return lock

    with (
        _patched_clock() as clock,
        patch.object(
            push_lock,
            "_ensure_connected",
            AsyncMock(side_effect=connect_with_a_jam_pushed),
        ),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.UNKNOWN_01])
        emissions: list[LockStatus] = []
        push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
        clock[0] = start + 6.0
        await push_lock.lock()

    assert client.write_gatt_char.await_count == 1
    assert LockStatus.LOCKING not in emissions
    assert LockStatus.LOCKED not in emissions
    assert push_lock.lock_status is LockStatus.JAMMED
    assert push_lock._jammed_hold_deadline == clock[0] + JAMMED_HOLD_TIME


@pytest.mark.asyncio
async def test_settled_push_after_a_command_under_precedence_is_refused_by_the_hold():
    """A push after a command under precedence is refused until the hold ends."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:92")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_OK)]
    client.write_gatt_char = AsyncMock(side_effect=_write_delivering(session, frames))

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 3.0
        await push_lock.lock()

        clock[0] = start + 4.0
        push_lock._update_any_state([LockStatus.LOCKED])
        within_the_hold = push_lock.lock_status

        clock[0] = start + 31.0
        push_lock._update_any_state([LockStatus.LOCKED])
        past_the_hold = push_lock.lock_status

    assert within_the_hold is LockStatus.JAMMED
    assert past_the_hold is LockStatus.LOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("write", "issued_after"),
    [
        (_write_returning_first, 6.0),
        (_write_delivering, 6.0),
        (_write_delivering, 3.0),
    ],
    ids=[
        "handled-after-the-write-returned",
        "handled-before-the-write-returned",
        "within-the-precedence-time",
    ],
)
async def test_a_reported_failure_re_arms_the_hold_at_its_op_response(
    write: Callable[[Session, Sequence[bytes | bytearray]], Callable[..., None]],
    issued_after: float,
) -> None:
    """A reported failure arms the hold from the frame carrying its op-response."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:93")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    lock, session, client = _lock_on_a_real_session(push_lock)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_JAMMED)]
    client.write_gatt_char = AsyncMock(side_effect=write(session, frames))

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + issued_after
        with pytest.raises(OperationFailedError):
            await push_lock.lock()

    assert push_lock.lock_status is LockStatus.JAMMED
    assert push_lock._jammed_hold_deadline == clock[0] + JAMMED_HOLD_TIME
    assert not _update_scheduled(push_lock)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before_the_exit",
    [True, False],
    ids=["handled-before-the-exit", "handled-after-the-exit"],
)
async def test_a_push_after_a_failed_command_meets_the_hold_wherever_the_exit_falls(
    before_the_exit: bool,
) -> None:
    """A push after a failure op-response is refused wherever the exit falls."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:c0")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    lock, session, client = _lock_on_a_real_session(push_lock)
    push = with_checksum(_STATUS_PUSH_UNLOCKED)
    frames = [with_checksum(frame) for frame in (_ACK_LOCK, _OP_RESPONSE_JAMMED)]
    if before_the_exit:
        frames.append(push)
    client.write_gatt_char = AsyncMock(
        side_effect=_write_returning_first(session, frames)
    )

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + JAMMED_HOLD_TIME + 1.0
        push_lock._update_any_state([LockStatus.JAMMED])
        assert clock[0] >= push_lock._jammed_hold_deadline
        clock[0] += 3.0
        with pytest.raises(OperationFailedError):
            await push_lock.lock()
        if not before_the_exit:
            session._notify(0, bytearray(push))

        assert push_lock.lock_status is LockStatus.JAMMED
        assert push_lock._jammed_hold_deadline == clock[0] + JAMMED_HOLD_TIME


@pytest.mark.asyncio
@pytest.mark.parametrize("hold", ["held", "lapsed"], ids=["hold-live", "hold-lapsed"])
@pytest.mark.parametrize(
    "order",
    ["before-ws", "after-ws"],
    ids=["jam-before-write-success", "jam-after-write-success"],
)
@pytest.mark.parametrize("answer", ["success", "none"], ids=["answered", "unanswered"])
async def test_a_jam_reported_during_a_command_is_held_from_its_report(
    hold: str, order: str, answer: str
) -> None:
    """A jam reported during a command is held from its report, hold live or lapsed."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:f1")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    seen: dict[str, float] = {}

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        clock[0] += 1.0
        if order == "before-ws":
            push_lock._update_any_state([LockStatus.JAMMED])
            seen["jam"] = clock[0]
            clock[0] += 0.5
            write_success_callback()
        else:
            write_success_callback()
            clock[0] += 0.5
            push_lock._update_any_state([LockStatus.JAMMED])
            seen["jam"] = clock[0]
        clock[0] += 0.5
        if answer == "success":
            result_callback(True)
        else:
            raise OperationIncompleteError("no op-response")

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
    ):
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        if hold == "lapsed":
            clock[0] = start + JAMMED_HOLD_TIME + 1.0
            push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] += 6.0
        if answer == "success":
            await push_lock.lock()
        else:
            with pytest.raises(OperationIncompleteError):
                await push_lock.lock()
        assert push_lock._jammed_hold_deadline == seen["jam"] + JAMMED_HOLD_TIME
        assert not _update_scheduled(push_lock)
        push_lock._update_any_state([LockStatus.LOCKED])
        assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
async def test_queued_operation_emits_no_transitional_until_dequeued() -> None:
    """An operation queued behind another emits no transitional until it runs."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:3a")
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))

    gate = asyncio.Event()
    calls = 0

    async def gated_force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        nonlocal calls
        calls += 1
        write_success_callback()
        if calls == 1:
            await gate.wait()  # hold op1 open while op2 queues behind it
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = gated_force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update"),
    ):
        op1 = asyncio.create_task(push_lock.lock())
        for _ in range(50):
            await asyncio.sleep(0)
            if emissions:
                break
        assert emissions == [LockStatus.LOCKING]

        op2 = asyncio.create_task(push_lock.lock())
        for _ in range(10):
            await asyncio.sleep(0)
        assert emissions == [LockStatus.LOCKING]

        gate.set()
        await op1
        await op2

    assert emissions == [
        LockStatus.LOCKING,
        LockStatus.LOCKED,
        LockStatus.LOCKING,
        LockStatus.LOCKED,
    ]


@pytest.mark.asyncio
async def test_the_window_refuses_a_position_and_passes_a_jam_and_the_door_member():
    """The window refuses a position and passes a jam and the door member."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:3b")

    with _patched_clock() as clock:
        start = clock[0]
        # As the operation sets them before its write.
        push_lock._operation_in_flight = True
        push_lock._operation_issued_at = start
        push_lock._operation_window_open = True

        push_lock._operation_write_success(_LOCK_OPERATION)
        assert push_lock.lock_status is LockStatus.LOCKING
        assert push_lock._operation_window_open is True

        push_lock._update_any_state([LockStatus.LOCKED])
        assert push_lock.lock_status is LockStatus.LOCKING

        clock[0] = start + 0.5
        push_lock._update_any_state([LockStatus.JAMMED, DoorStatus.OPENED])
        # Read _lock_state directly: mypy narrows lock_status to LOCKING after the
        # assert above and marks the lines below unreachable.
        displayed = push_lock._lock_state
        assert displayed is not None
        assert displayed.lock is LockStatus.JAMMED
        assert push_lock._last_jam_event_time == start + 0.5
        # The report arms the hold, inside the window too.
        assert push_lock._jammed_hold_deadline == start + 0.5 + JAMMED_HOLD_TIME

    assert push_lock.door_status is DoorStatus.OPENED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(DisconnectedError("boom"), "boom"), (TimeoutError(), "TimeoutError")],
)
async def test_early_failure_retries_to_exhaustion_then_stamps_unknown(
    error: Exception, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A failure before write-success retries to exhaustion, emitting UNKNOWN."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:3c")
    # The fixture starts at UNKNOWN, where the stamp would emit nothing.
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(side_effect=error)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update"),
        patch.object(push_lock, "_async_handle_disconnected", AsyncMock()),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(type(error)),
    ):
        await push_lock.lock()

    assert mock_lock.force_lock.await_count == DEFAULT_ATTEMPTS
    assert emissions == [LockStatus.UNKNOWN]
    assert push_lock.lock_status is LockStatus.UNKNOWN
    assert push_lock._operation_window_open is False
    assert [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if "Failed to execute lock operation" in r.getMessage()
    ] == [
        (logging.DEBUG, f"Test Lock: Failed to execute lock operation due to {cause}")
    ] * DEFAULT_ATTEMPTS


@pytest.mark.asyncio
async def test_operation_incomplete_after_write_success_stamps_unknown_once() -> None:
    """OperationIncompleteError after write-success emits LOCKING, UNKNOWN; no retry."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:3d")
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))

    def force_lock_side_effect(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()
        raise OperationIncompleteError("no op-response")

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(side_effect=force_lock_side_effect)

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update"),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert mock_lock.force_lock.await_count == 1
    assert emissions == [LockStatus.LOCKING, LockStatus.UNKNOWN]
    assert push_lock.lock_status is LockStatus.UNKNOWN
    assert push_lock._operation_window_open is False


@pytest.mark.asyncio
async def test_a_retryable_failure_disconnects_before_the_retry() -> None:
    """A retryable failure tears the session down before the backoff sleep."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:68")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    attempts = 0
    order: list[str] = []

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        nonlocal attempts
        attempts += 1
        order.append(f"attempt {attempts}")
        if attempts == 1:
            write_success_callback()
            raise DisconnectedError("dropped after the write")
        raise OperationIncompleteError("no op-response")

    async def record_teardown(_exc: Exception) -> None:
        order.append("teardown")

    async def record_backoff(_delay: float) -> None:
        order.append("backoff")

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update"),
        patch.object(
            push_lock,
            "_async_handle_disconnected",
            AsyncMock(side_effect=record_teardown),
        ),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock(side_effect=record_backoff)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert order == ["attempt 1", "teardown", "backoff", "attempt 2"]


@pytest.mark.asyncio
async def test_cancelled_mid_operation_closes_window_without_unknown() -> None:
    """A cancel mid-operation closes the window and stamps no UNKNOWN."""
    push_lock = _operational_push_lock()
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        raise asyncio.CancelledError

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(asyncio.CancelledError),
    ):
        await push_lock.lock()

    assert push_lock._operation_window_open is False
    assert LockStatus.UNKNOWN not in emissions
    assert push_lock.lock_status == LockStatus.LOCKING


@pytest.mark.asyncio
async def test_a_cancel_leaves_a_reported_jam_on_display() -> None:
    """A cancel leaves a jam the lock reported during the command on display."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:4f")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        push_lock._update_any_state([LockStatus.JAMMED])
        assert push_lock.lock_status is LockStatus.JAMMED
        raise asyncio.CancelledError

    mock_lock = _answering_lock(push_lock)
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(asyncio.CancelledError),
    ):
        await push_lock.lock()

    assert push_lock.lock_status == LockStatus.JAMMED
    assert push_lock._operation_window_open is False
    assert push_lock._jammed_hold_deadline != NEVER_TIME

    # The hold masks the position the follow-up poll reads.
    with patch.object(push_lock, "_poll_battery", AsyncMock(return_value=False)):
        await _run_update(push_lock, mock_lock)

    mock_lock.lock_status.assert_awaited_once()
    assert push_lock.lock_status == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_operation_outside_the_gate_cannot_open_the_window():
    """A force_* issued straight at the Lock leaves the operation window shut."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:52")
    push_lock._ble_device = MagicMock()
    lock = push_lock._get_lock_instance()
    lock.session = MagicMock()
    lock.secure_session = MagicMock()
    lock.client = MagicMock(is_connected=True)

    handed: list[object] = []

    async def _capture(
        opcode: int,
        operation_byte: int,
        command_name: str,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bool], None] | None = None,
        retry_after_write: bool = True,
    ) -> None:
        handed.append(write_success_callback)
        if write_success_callback is not None:
            write_success_callback()

    lock._execute_operation = _capture  # type: ignore[method-assign]

    await lock.force_lock()

    assert handed == [None]
    assert push_lock._operation_window_open is False


@pytest.mark.asyncio
async def test_execute_lock_operation_hands_the_hooks_to_the_operation():
    """The gated path passes its own write-success and result hooks to the operation."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:53")
    received: list[tuple[Callable[[], None], Callable[[bool], None]]] = []

    async def force_lock(write_success_callback, result_callback):
        received.append((write_success_callback, result_callback))

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    ((hook, result_hook),) = received
    after_each_hook: list[tuple[LockStatus, bool]] = []
    hook()
    after_each_hook.append((push_lock.lock_status, push_lock._operation_window_open))
    result_hook(True)
    after_each_hook.append((push_lock.lock_status, push_lock._operation_window_open))
    assert after_each_hook == [
        (LockStatus.LOCKING, False),
        (LockStatus.LOCKED, False),
    ]


def _answering_lock(push_lock: PushLock) -> MagicMock:
    """A mock Lock whose reads publish through the state callback before returning."""
    mock_lock = MagicMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    mock_lock.door_status = publishing_read(push_lock, DoorStatus.CLOSED)
    mock_lock.battery = publishing_read(
        push_lock, BatteryState(voltage=6.0, percentage=80)
    )
    return mock_lock


@pytest.mark.asyncio
async def test_failed_operation_leaves_the_status_poll_armed() -> None:
    """A failed operation must not count as having polled the lock status."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:40")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    mock_lock = _answering_lock(push_lock)

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        raise OperationIncompleteError("no op-response")

    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update"),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    assert push_lock.lock_status == LockStatus.UNKNOWN
    assert LockStatus not in push_lock._seen_this_session

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock._update()

    mock_lock.lock_status.assert_awaited_once()
    # Read _lock_state: mypy narrowed lock_status from the earlier assert.
    final_state = push_lock._lock_state
    assert final_state is not None
    assert final_state.lock == LockStatus.LOCKED


@pytest.mark.asyncio
async def test_cancelled_operation_leaves_the_status_poll_armed() -> None:
    """A cancelled operation's transitional is replaced by the next cycle's poll."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:41")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    mock_lock = _answering_lock(push_lock)
    gate = asyncio.Event()

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        await gate.wait()

    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update"),
    ):
        op = asyncio.create_task(push_lock.lock())
        for _ in range(50):
            await asyncio.sleep(0)
            if push_lock.lock_status == LockStatus.LOCKING:
                break
        op.cancel()
        with pytest.raises(asyncio.CancelledError):
            await op

        assert push_lock.lock_status == LockStatus.LOCKING
        assert push_lock._operation_window_open is False
        assert LockStatus not in push_lock._seen_this_session

        await push_lock._update()

    mock_lock.lock_status.assert_awaited_once()
    # Read _lock_state: mypy narrowed lock_status from the earlier assert.
    final_state = push_lock._lock_state
    assert final_state is not None
    assert final_state.lock == LockStatus.LOCKED


@pytest.mark.asyncio
async def test_a_refused_reading_leaves_the_status_poll_owed() -> None:
    """A refusal over a transitional leaves LockStatus out of _seen_this_session."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:6c")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    with _patched_clock() as clock:
        # As the operation sets them before its write.
        push_lock._operation_issued_at = clock[0]
        push_lock._operation_window_open = True
        push_lock._operation_write_success(_UNLOCK_OPERATION)
        push_lock._update_any_state([LockStatus.UNLOCKED])

    assert push_lock.lock_status is LockStatus.UNLOCKING
    assert LockStatus not in push_lock._seen_this_session


@pytest.mark.asyncio
async def test_exhausted_retries_after_write_success_stamp_unknown() -> None:
    """Retries exhausted after write-success emit one LOCKING, then UNKNOWN."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:42")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    calls = 0

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        nonlocal calls
        calls += 1
        write_success_callback()  # puts LOCKING on the display
        raise DisconnectedError("dropped after the write, before the ack")

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_async_handle_disconnected", AsyncMock()),
        patch.object(push_lock, "_schedule_future_update"),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(DisconnectedError),
    ):
        await push_lock.lock()

    assert calls == DEFAULT_ATTEMPTS
    assert emissions == [LockStatus.LOCKING, LockStatus.UNKNOWN]
    assert push_lock._operation_window_open is False
    assert LockStatus not in push_lock._seen_this_session
    assert push_lock._force_lock_status_poll is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resting_state",
    [LockStatus.UNLOCKED, LockStatus.LOCKED],
    ids=["unlocked", "locked"],
)
async def test_unlatch_stamps_unlatching_then_unlatched(
    resting_state: LockStatus,
) -> None:
    """unlatch() stamps UNLATCHING at write-success and UNLATCHED on success.

    The resting state the lock reports afterwards replaces UNLATCHED.
    """
    push_lock = _operational_push_lock()
    order: list[str | LockStatus] = []

    def cb(lock_state, lock_info, connection_info):
        order.append(lock_state.lock)

    push_lock.register_callback(cb)

    mock_lock = MagicMock()

    async def force_unlatch(write_success_callback, result_callback):
        order.append("write_success")
        write_success_callback()
        result_callback(True)

    mock_lock.force_unlatch = force_unlatch

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update_with_debounce") as schedule,
    ):
        await push_lock.unlatch()

    assert order == ["write_success", LockStatus.UNLATCHING, LockStatus.UNLATCHED]
    assert push_lock.lock_status == LockStatus.UNLATCHED
    # UNLATCHED is a held position, so the follow-up poll waits the keep-alive.
    assert LockStatus in push_lock._seen_this_session
    schedule.assert_called_once_with(KEEP_ALIVE_TIME)
    push_lock._state_callback([resting_state])
    assert push_lock.lock_status == resting_state


@pytest.mark.asyncio
async def test_no_update_cycle_is_armed_inside_an_operation() -> None:
    """Nothing the operation applies arms a cycle while the operation runs."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:43")
    # A known prior status, so the transitional changes the display.
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    armed_during: list[float] = []

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        result_callback(True)
        if push_lock._cancel_deferred_update is not None:
            armed_during.append(
                push_lock._cancel_deferred_update.when() - push_lock.loop.time()
            )

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    assert armed_during == []
    assert push_lock._update_task is None
    assert push_lock.lock_status == LockStatus.LOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reported",
    [LockStatus.UNLOCKED, LockStatus.JAMMED],
    ids=["unlocked-over-locked", "jammed-over-locked"],
)
async def test_a_status_the_lock_reports_arms_no_cycle(reported: LockStatus) -> None:
    """A status the lock reports arms no update cycle of ours."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:89")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    assert push_lock._cancel_deferred_update is None

    with patch.object(push_lock, "_schedule_future_update") as scheduled:
        push_lock._update_any_state([reported])

    assert push_lock.lock_status is reported
    assert push_lock._cancel_deferred_update is None
    scheduled.assert_not_called()


@pytest.mark.asyncio
async def test_the_operation_cancels_the_pending_update_on_the_way_in() -> None:
    """A deferred update armed before the operation is cancelled before it connects."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:63")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    push_lock._schedule_future_update(30.0)
    assert push_lock._cancel_deferred_update is not None

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock()
    pending_at_connect: list[bool] = []

    async def connected() -> MagicMock:
        pending_at_connect.append(push_lock._cancel_deferred_update is not None)
        return mock_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(side_effect=connected)),
        patch.object(push_lock, "_schedule_future_update"),
    ):
        await push_lock.lock()

    assert pending_at_connect == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "jam", "delay"),
    [
        (None, False, KEEP_ALIVE_TIME),
        (
            OperationFailedError("force_lock", OperationError.MECH_POSITION),
            False,
            None,
        ),
        (
            OperationIncompleteError("no op-response"),
            False,
            LOCK_STALE_STATE_DEBOUNCE_DELAY,
        ),
        (
            DisconnectedError("dropped after the jam was reported"),
            True,
            None,
        ),
    ],
    ids=["success", "reported-failure", "no-result", "jam-ends-the-ladder"],
)
async def test_every_operation_exit_owes_the_status_poll(
    error: Exception | None, jam: bool, delay: float | None
) -> None:
    """Every exit owes the status poll; under a live hold it schedules nothing."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:44")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        if jam:
            push_lock._update_any_state([LockStatus.JAMMED])
        if isinstance(error, OperationFailedError):
            # The parser emits JAMMED before the session resolves the waiter.
            push_lock._state_callback([LockStatus.JAMMED])
            result_callback(False)
        if error is not None:
            raise error
        result_callback(True)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update") as scheduled,
    ):
        if error is None:
            await push_lock.lock()
        else:
            with pytest.raises(OperationIncompleteError if jam else type(error)):
                await push_lock.lock()

    assert push_lock._force_lock_status_poll is True
    if delay is None:
        assert push_lock.lock_status is LockStatus.JAMMED
        assert push_lock._jam_hold_live()
        scheduled.assert_not_called()
    else:
        scheduled.assert_called_once_with(delay)


@pytest.mark.asyncio
async def test_a_collapsed_schedule_still_waits_for_the_floor() -> None:
    """_schedule_future_update never arms a cycle before the floor."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:65")
    push_lock._schedule_future_update(0.01)
    push_lock._earliest_update_time = time.monotonic() + LOCK_STALE_STATE_DEBOUNCE_DELAY

    push_lock._schedule_future_update_with_debounce(KEEP_ALIVE_TIME)

    handle = push_lock._cancel_deferred_update
    assert handle is not None
    assert (
        LOCK_STALE_STATE_DEBOUNCE_DELAY - 0.5
        < handle.when() - push_lock.loop.time()
        <= LOCK_STALE_STATE_DEBOUNCE_DELAY
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transitional",
    [
        LockStatus.LOCKING,
        LockStatus.UNLOCKING,
        LockStatus.UNLATCHING,
    ],
)
async def test_a_transitional_the_lock_reports_holds_the_next_read_off(
    transitional: LockStatus,
) -> None:
    """Each transitional the lock reports holds the next read off."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:62")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    assert push_lock._earliest_update_time == NEVER_TIME
    before = time.monotonic()

    push_lock._update_any_state([transitional])

    assert push_lock.lock_status == transitional
    assert push_lock._cancel_deferred_update is None
    assert push_lock._earliest_update_time >= before + LOCK_STALE_STATE_DEBOUNCE_DELAY


@pytest.mark.asyncio
async def test_a_transitional_refused_by_the_hold_still_holds_the_next_read_off() -> (
    None
):
    """A transitional refused by a jam hold still holds the next read off."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:63")
    push_lock._lock_state = _known_state(LockStatus.JAMMED)
    push_lock._jammed_hold_deadline = time.monotonic() + JAMMED_HOLD_TIME
    assert push_lock._earliest_update_time == NEVER_TIME
    before = time.monotonic()

    push_lock._update_any_state([LockStatus.UNLATCHING])

    assert push_lock.lock_status == LockStatus.JAMMED
    assert push_lock._earliest_update_time >= before + LOCK_STALE_STATE_DEBOUNCE_DELAY


@pytest.mark.asyncio
async def test_a_repeated_motion_report_moves_the_floor_on() -> None:
    """A later motion report holds the next read off from its own arrival."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:64")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    with _patched_clock() as clock:
        push_lock._update_any_state([LockStatus.LOCKING])
        clock[0] += 5.0
        push_lock._update_any_state([LockStatus.LOCKING])
        assert push_lock._earliest_update_time == (
            clock[0] + LOCK_STALE_STATE_DEBOUNCE_DELAY
        )


@pytest.mark.asyncio
async def test_the_operations_exit_replaces_a_cycle_armed_mid_operation() -> None:
    """The operation's exit clears a cycle armed while it ran and schedules its own."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:69")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    mock_lock = _answering_lock(push_lock)
    armed_mid_operation: list[asyncio.TimerHandle | None] = []

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()
        # Stands in for a cycle armed while the operation runs.
        push_lock._schedule_future_update(0)
        armed_mid_operation.append(push_lock._cancel_deferred_update)
        result_callback(True)

    mock_lock.force_lock = force_lock

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock.lock()

    assert push_lock.lock_status == LockStatus.LOCKED
    handle = push_lock._cancel_deferred_update
    assert handle is not None
    assert armed_mid_operation[0] is not None
    assert handle is not armed_mid_operation[0]
    assert (
        KEEP_ALIVE_TIME - 1 < handle.when() - push_lock.loop.time() <= KEEP_ALIVE_TIME
    )
    mock_lock.lock_status.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("link_drops", "held", "delay"),
    [
        (True, False, LOCK_STALE_STATE_DEBOUNCE_DELAY),
        (False, False, KEEP_ALIVE_TIME),
        (True, True, LOCK_STALE_STATE_DEBOUNCE_DELAY),
    ],
    ids=["link-dropped", "link-up", "link-dropped-under-a-hold"],
)
async def test_the_exit_keeps_the_reconnect_an_always_connected_lock_owes(
    link_drops: bool, held: bool, delay: float
) -> None:
    """An always-connected lock whose link dropped reconnects at the floor."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:74", always_connected=True)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._running = True
    push_lock._advertisement_data = _advertisement({})
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    if held:
        push_lock._update_any_state([LockStatus.JAMMED])
    push_lock._ble_device = MagicMock()
    lock = push_lock._get_lock_instance()
    lock.client = MagicMock(is_connected=True)
    lock.session = MagicMock()
    lock.secure_session = MagicMock()
    push_lock._client = lock

    async def force_lock(
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bool], None] | None = None,
    ) -> None:
        assert write_success_callback is not None
        assert result_callback is not None
        if held:
            # The link drops after the lock acknowledged but before the write
            # returned, so the write-success release never runs.
            lock.disconnected()
            raise OperationIncompleteError("link dropped before the write returned")
        write_success_callback()
        result_callback(True)
        if link_drops:
            lock.disconnected()

    lock.force_lock = force_lock  # type: ignore[method-assign]

    with pytest.raises(OperationIncompleteError) if held else nullcontext():
        await push_lock.lock()

    handle = push_lock._cancel_deferred_update
    assert handle is not None
    assert delay - 1 < handle.when() - push_lock.loop.time() <= delay
    assert push_lock._jam_hold_live() is held


@pytest.mark.asyncio
async def test_cancellation_polls_sooner_than_the_keep_alive() -> None:
    """A cancelled operation schedules its status poll at the stale-state debounce."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:45")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        raise asyncio.CancelledError

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_schedule_future_update") as scheduled,
        pytest.raises(asyncio.CancelledError),
    ):
        await push_lock.lock()

    assert push_lock._force_lock_status_poll is True
    scheduled.assert_called_once_with(LOCK_STALE_STATE_DEBOUNCE_DELAY)


@pytest.mark.asyncio
async def test_force_lock_status_poll_reads_past_seen_this_session() -> None:
    """The scheduled status poll asks the lock with LockStatus in _seen_this_session."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:46")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    push_lock._seen_this_session.add(LockStatus)
    push_lock._force_lock_status_poll = True
    mock_lock = _answering_lock(push_lock)

    with patch.object(
        push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)
    ):
        await push_lock._update()

    mock_lock.lock_status.assert_awaited_once()
    assert push_lock.lock_status == LockStatus.LOCKED
    assert push_lock._force_lock_status_poll is False


@pytest.mark.asyncio
async def test_a_failed_status_read_leaves_the_poll_obligation_armed() -> None:
    """A lock_status read that raises leaves the forced poll flag set."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:66")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    push_lock._seen_this_session.add(LockStatus)
    push_lock._force_lock_status_poll = True
    mock_lock = _answering_lock(push_lock)
    mock_lock.lock_status = AsyncMock(side_effect=DisconnectedError("dropped mid-read"))

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        patch.object(push_lock, "_async_handle_disconnected", AsyncMock()),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(DisconnectedError),
    ):
        await push_lock._update()

    # Only the flag can be asking, so each attempt proves it was still set.
    assert mock_lock.lock_status.await_count == DEFAULT_ATTEMPTS
    assert push_lock._force_lock_status_poll is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        LockStatus.LOCKING,
        LockStatus.UNLOCKING,
        LockStatus.UNLATCHING,
        LockStatus.UNKNOWN,
    ],
)
async def test_a_value_the_lock_is_not_holding_is_not_a_status_reading(
    status: LockStatus,
) -> None:
    """A status the lock does not hold leaves the follow-up poll unsuppressed."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:47")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    push_lock._update_any_state([status])

    assert push_lock.lock_status == status
    assert LockStatus not in push_lock._seen_this_session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "position",
    [
        LockStatus.LOCKED,
        LockStatus.UNLOCKED,
        LockStatus.UNLATCHED,
        LockStatus.SECUREMODE,
        LockStatus.JAMMED,
        LockStatus.UNKNOWN_01,
        LockStatus.UNKNOWN_06,
    ],
)
async def test_a_position_the_lock_holds_counts_as_a_status_reading(
    position: LockStatus,
) -> None:
    """A position the lock holds marks LockStatus as seen, suppressing the poll."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:67")
    push_lock._lock_state = _known_state(LockStatus.UNKNOWN)

    push_lock._update_any_state([position])

    assert push_lock.lock_status == position
    assert LockStatus in push_lock._seen_this_session


# ---------------------------------------------------------------------------
# Hold JAMMED on display
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_admitted_jam_arms_the_timer_and_the_holds_end_polls_the_lock():
    """An admitted jam arms the hold timer; its fire forces a fresh status poll."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:48")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    with _patched_clock() as clock:
        clock[0] = 1000.0
        push_lock._update_any_state([LockStatus.JAMMED])

    assert push_lock._jammed_hold_deadline == 1000.0 + JAMMED_HOLD_TIME
    assert push_lock._jam_hold_timer is not None
    # The jam counts as a status reading, so the hold's end must owe the poll itself.
    assert LockStatus in push_lock._seen_this_session
    # The hold's timer is all the jam arms; no update cycle is armed.
    assert not _update_scheduled(push_lock)

    push_lock._cancel_jam_hold_timer()
    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_schedule_future_update_with_debounce") as debounced,
    ):
        clock[0] = 1031.0
        push_lock._jam_hold_ended()

    assert push_lock._force_lock_status_poll is True
    debounced.assert_called_once_with(0)

    # The poll reads the lock, and the hold has lapsed so the answer is admitted.
    push_lock._seen_this_session.update({BatteryState, DoorStatus})
    mock_lock = MagicMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)

    with _patched_clock() as clock:
        clock[0] = 1031.1
        await _run_update(push_lock, mock_lock)

    mock_lock.lock_status.assert_awaited_once()
    final_state = push_lock._lock_state
    assert final_state is not None
    assert final_state.lock is LockStatus.LOCKED


@pytest.mark.asyncio
async def test_a_position_admitted_after_the_holds_end_does_not_skip_the_poll() -> None:
    """A position admitted between the hold's end and its cycle leaves the poll owed."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:94")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    with _patched_clock() as clock:
        clock[0] = 1000.0
        push_lock._update_any_state([LockStatus.JAMMED])
    push_lock._cancel_jam_hold_timer()
    with _patched_clock() as clock:
        clock[0] = 1031.0
        push_lock._jam_hold_ended()
        push_lock._update_any_state([LockStatus.LOCKED])
    push_lock._cancel_future_update()
    assert LockStatus in push_lock._seen_this_session

    push_lock._seen_this_session.update({BatteryState, DoorStatus})
    mock_lock = MagicMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.LOCKED)
    with _patched_clock() as clock:
        clock[0] = 1031.1
        await _run_update(push_lock, mock_lock)

    mock_lock.lock_status.assert_awaited_once()
    assert push_lock._force_lock_status_poll is False


@pytest.mark.asyncio
async def test_a_reported_failure_leaves_the_status_poll_to_the_holds_timer() -> None:
    """The JAMMED of a reported failure is polled once, by the hold's timer."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:68")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()  # puts LOCKING on the display
        # The parser emits JAMMED for the failure op-response, inside the
        # window, before the session resolves the waiter.
        push_lock._state_callback([LockStatus.JAMMED])
        result_callback(False)
        # op-response byte[15] != 0
        raise OperationFailedError("force_lock", OperationError.MECH_POSITION)

    mock_lock = MagicMock()
    mock_lock.force_lock = force_lock

    with (
        _patched_clock() as clock,
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationFailedError),
    ):
        await push_lock.lock()

    assert push_lock.lock_status is LockStatus.JAMMED
    assert push_lock._jammed_hold_deadline == clock[0] + JAMMED_HOLD_TIME
    assert not _update_scheduled(push_lock)
    assert push_lock._force_lock_status_poll is True

    push_lock._cancel_jam_hold_timer()
    with _patched_clock() as clock:
        clock[0] = push_lock._jammed_hold_deadline + 1.0
        push_lock._jam_hold_ended()

    assert push_lock._force_lock_status_poll is True
    assert _update_scheduled(push_lock)


@pytest.mark.asyncio
async def test_a_timer_fire_during_an_operation_re_arms_and_creates_no_update():
    """A timer firing while an operation runs schedules no cycle and re-arms."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:4a")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    with _patched_clock() as clock:
        clock[0] = 1000.0
        push_lock._update_any_state([LockStatus.JAMMED])
    push_lock._cancel_future_update()

    await push_lock._operation_lock.acquire()
    try:
        push_lock._cancel_jam_hold_timer()
        with (
            _patched_clock() as clock,
            patch.object(
                push_lock, "_schedule_future_update_with_debounce"
            ) as debounced,
        ):
            clock[0] = 1031.0
            push_lock._jam_hold_ended()
            timer = push_lock._jam_hold_timer
            assert timer is not None
            assert timer.when() - push_lock.loop.time() == pytest.approx(
                OPERATION_IN_PROGRESS_DEFER_SECONDS, abs=0.1
            )
    finally:
        push_lock._operation_lock.release()

    debounced.assert_not_called()
    assert push_lock._update_task is None
    # A fire deferred behind an operation sets no flag; the re-armed timer's fire does.
    assert push_lock._force_lock_status_poll is False


_UNSET = object()

# Reset at every operation start, so a stale value between operations is harmless.
_RESET_AT_OPERATION_START = frozenset(
    {
        "_operation_outcome",
        "_operation_issued_at",
        "_operation_answered",
        "_operation_failure",
        "_command_may_have_reached_lock",
    }
)


def _carrier_defaults() -> dict[str, Any]:
    """Return the fields the two initializers install, with their values.

    Discovered rather than listed, so a field added to either joins the test.
    """
    probe = _operational_push_lock("aa:bb:cc:dd:ee:5f")
    built = dict(vars(probe))
    for name in built:
        setattr(probe, name, _UNSET)
    probe._init_operation_state()
    probe._init_jam_state()
    defaults = {n: v for n, v in vars(probe).items() if v is not _UNSET}
    vars(probe).update(built)  # the teardown fixture cancels the probe's timers
    return defaults


@pytest.mark.asyncio
async def test_a_teardown_returns_every_cross_operation_carrier_to_its_initial_value():
    """Cross-operation carriers return to default at a stopped exit and at a stop."""
    defaults = _carrier_defaults()
    carriers = {
        name: value
        for name, value in defaults.items()
        if name not in _RESET_AT_OPERATION_START
    }

    # An operation that displays a jam and then ends after the watcher stopped.
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:5e")
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)

    async def _jam_then_stop_then_fail(write_success_callback, result_callback):
        write_success_callback()
        push_lock._update_any_state([LockStatus.JAMMED])
        push_lock._running = False
        raise OperationIncompleteError("no op-response, and we were stopped")

    mock_lock = MagicMock()
    mock_lock.force_lock = AsyncMock(side_effect=_jam_then_stop_then_fail)
    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=mock_lock)),
        pytest.raises(OperationIncompleteError),
    ):
        await push_lock.lock()

    for name, value in carriers.items():
        assert getattr(push_lock, name) == value, f"{name} survived _finalize_operation"
    push_lock._cancel_disconnect_timer()

    # A stop taken with a jam hold armed.
    stopped = _operational_push_lock("aa:bb:cc:dd:ee:5d")
    stopped._lock_state = _known_state(LockStatus.LOCKED)
    stopped._update_any_state([LockStatus.JAMMED])
    armed_timer = stopped._jam_hold_timer
    assert armed_timer is not None

    stopped._cancel()

    for name, value in carriers.items():
        assert getattr(stopped, name) == value, f"{name} survived the stop"
    assert stopped._jam_hold_timer is None
    assert armed_timer.cancelled()
    await asyncio.gather(*stopped._background_tasks)


@pytest.mark.asyncio
async def test_the_hold_does_not_keep_the_link_up_on_a_demand_lock():
    """The idle disconnect proceeds during a hold, since no update is pending."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:4d")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    with _patched_clock() as clock:
        clock[0] = 1000.0
        push_lock._update_any_state([LockStatus.JAMMED])
    push_lock._cancel_future_update()

    # A reading masked mid-hold schedules nothing into the deferred-update slot.
    with _patched_clock() as clock:
        clock[0] = 1010.0
        push_lock._update_any_state([LockStatus.LOCKED])
    assert push_lock.lock_status is LockStatus.JAMMED
    assert not _update_scheduled(push_lock)

    # Mid-hold, so the deadline poll is not what the disconnect timer runs.
    with (
        _patched_clock() as clock,
        patch.object(
            push_lock, "_execute_timed_disconnect", AsyncMock()
        ) as timed_disconnect,
        patch.object(push_lock, "_deferred_update") as deferred,
    ):
        clock[0] = 1010.0
        push_lock._disconnect_with_timer(DISCONNECT_DELAY)
        await asyncio.gather(*push_lock._background_tasks)

    deferred.assert_not_called()
    timed_disconnect.assert_awaited_once_with(DISCONNECT_DELAY)


@pytest.mark.asyncio
async def test_a_polled_unknown_mid_hold_does_not_extend_the_jam_hold():
    """A polled UNKNOWN mid-hold keeps JAMMED without moving the hold."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:4e")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    with _patched_clock() as clock:
        clock[0] = 1000.0
        push_lock._update_any_state([LockStatus.JAMMED])
    push_lock._cancel_future_update()

    # A reconnect cleared the session, so the cycle polls the status again.
    push_lock._seen_this_session.clear()
    push_lock._seen_this_session.update({BatteryState, DoorStatus})
    mock_lock = MagicMock()
    mock_lock.lock_status = publishing_read(push_lock, LockStatus.UNKNOWN)

    with _patched_clock() as clock:
        clock[0] = 1015.0
        await _run_update(push_lock, mock_lock)

    mock_lock.lock_status.assert_awaited_once()
    final_state = push_lock._lock_state
    assert final_state is not None
    assert final_state.lock is LockStatus.JAMMED
    # The deadline is still the admission's, not 1015.0 + JAMMED_HOLD_TIME.
    assert push_lock._jammed_hold_deadline == 1000.0 + JAMMED_HOLD_TIME


@pytest.mark.asyncio
async def test_a_settle_after_the_deadline_clears_a_repeated_jam() -> None:
    """A settle past the deadline clears a jam re-reported mid-hold."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:3e")

    with _patched_clock() as clock:
        clock[0] = 1000.0
        push_lock._update_any_state([LockStatus.JAMMED])
        assert push_lock._jammed_hold_deadline == 1000.0 + JAMMED_HOLD_TIME

    with _patched_clock() as clock:
        clock[0] = 1020.0
        push_lock._update_any_state([LockStatus.JAMMED])
        assert push_lock.lock_status is LockStatus.JAMMED
        assert push_lock._jammed_hold_deadline == 1000.0 + JAMMED_HOLD_TIME

    with _patched_clock() as clock:
        clock[0] = 1025.0
        push_lock._update_any_state([LockStatus.LOCKED])
        assert push_lock.lock_status is LockStatus.JAMMED

    # Past the deadline it is admitted, despite the mid-hold repeat.
    with _patched_clock() as clock:
        clock[0] = 1031.0
        push_lock._update_any_state([LockStatus.LOCKED])
        assert push_lock.lock_status is LockStatus.LOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reading",
    [LockStatus.LOCKING, LockStatus.UNLOCKING, LockStatus.UNLATCHING],
    ids=["locking", "unlocking", "unlatching"],
)
async def test_a_transitional_reported_under_the_hold_is_refused(
    reading: LockStatus,
) -> None:
    """A transitional reported while the hold runs is refused, as a position is."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:f2")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    with _patched_clock() as clock:
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        clock[0] = start + 10.0
        push_lock._update_any_state([reading])
        held_after_transitional = push_lock.lock_status
        push_lock._update_any_state([LockStatus.UNLOCKED])
    assert held_after_transitional is LockStatus.JAMMED
    assert push_lock.lock_status is LockStatus.JAMMED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("issued_after", "released"),
    [(6.0, True), (3.0, False)],
    ids=["after", "within"],
)
async def test_write_success_releases_the_hold_past_the_precedence_time_only(
    issued_after: float, released: bool
) -> None:
    """Write-success past the precedence time releases the hold and its timer and
    shows the transitional; within it the hold, its timer, and the jam stand."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:56")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    with _patched_clock() as clock:
        start = clock[0]
        push_lock._update_any_state([LockStatus.JAMMED])
        armed_timer = push_lock._jam_hold_timer
        assert armed_timer is not None
        clock[0] = start + issued_after
        # As _run_lock_operation sets it when the command is issued.
        push_lock._operation_issued_at = clock[0]
        push_lock._operation_write_success(_LOCK_OPERATION)

    assert push_lock._jammed_hold_deadline == (
        NEVER_TIME if released else start + JAMMED_HOLD_TIME
    )
    assert armed_timer.cancelled() is released
    assert push_lock.lock_status is (
        LockStatus.LOCKING if released else LockStatus.JAMMED
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [LockStatus.JAMMED, LockStatus.UNKNOWN_01, LockStatus.UNKNOWN_06],
)
async def test_a_status_needing_attention_arms_the_hold_and_pins_the_display(
    status: LockStatus,
) -> None:
    """A jam, calibration, and polarity discovery each arm the hold and stay on
    display through the position that follows."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:60")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)

    with _patched_clock() as clock:
        push_lock._state_callback([status])

        assert push_lock.lock_status is status
        assert push_lock._jammed_hold_deadline == clock[0] + JAMMED_HOLD_TIME

        push_lock._state_callback([LockStatus.LOCKED])
        assert push_lock.lock_status is status


@pytest.mark.asyncio
async def test_battery_only_cycle_does_not_move_hold_deadline():
    """A cycle that polls battery but not lock status leaves the hold alone."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:57")
    push_lock._lock_state = _known_state(LockStatus.JAMMED)
    deadline = time.monotonic() + JAMMED_HOLD_TIME
    push_lock._jammed_hold_deadline = deadline
    # Lock status already seen (skipped; not always_connected); battery due.
    push_lock._seen_this_session.update({LockStatus, DoorStatus})

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock(return_value=BatteryState(voltage=6.0, percentage=80))

    await _run_update(push_lock, mock_lock)

    mock_lock.battery.assert_awaited_once()
    mock_lock.lock_status.assert_not_called()
    assert push_lock._jammed_hold_deadline == deadline
    assert push_lock._lock_state is not None
    assert push_lock._lock_state.lock == LockStatus.JAMMED


@pytest.mark.asyncio
async def test_an_op_response_the_lock_parses_holds_the_next_read_off():
    """An op-response parsed by this PushLock's Lock holds the next read off."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:59")
    push_lock._ble_device = MagicMock()
    lock = push_lock._get_lock_instance()
    assert push_lock._earliest_update_time == NEVER_TIME
    before = time.monotonic()

    lock._parse_state(with_checksum(_OP_RESPONSE_OK))

    assert push_lock._earliest_update_time >= before + LOCK_STALE_STATE_DEBOUNCE_DELAY


def _answer_frame(opcode: int, byte_4: int, payload: bytes) -> bytes:
    """Build a 0xBB frame with the opcode, byte 4, and the payload from byte 8."""
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04] = byte_4
    frame[0x08 : 0x08 + len(payload)] = payload
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


def _parameter_answer(opcode: int, parameter: int, value: int) -> bytes:
    """Build a 0xBB parameter answer with the opcode, the id, and the value."""
    return _answer_frame(opcode, parameter, value.to_bytes(4, "little"))


def _unity_answer(opcode: int, parameter: int, value: int, error: int = 0) -> bytes:
    """Build a 0xBB Unity reply with entry 0 set and entries 1 to 3 zero."""
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04:0x07] = bytes((parameter, value, error))
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


# The battery answer holds 5.241 V, above the 3.0 V floor in _update_any_state.
_STATUS_ANSWERS = {
    (Commands.GETSTATUS.value, subtype.value): bb_frame(
        Commands.GETSTATUS.value, subtype.value, value
    )
    for subtype, value in (
        (StatusType.BATTERY, 0x1479),
        (StatusType.DOOR_ONLY, DoorStatus.CLOSED.value),
        (StatusType.LOCK_ONLY, LockStatus.LOCKED.value),
    )
}


_CLOCK_TIME_BYTE_4 = CLOCK_WRITE_TIME & 0xFF
# A host time for _patched_host_clock to start at, from which a clock write at host
# time writes CLOCK_WRITE_TIME.
_HOST_TIME = CLOCK_WRITE_TIME - 0.5


def _record_and_answer(
    session: Session, client: MagicMock, answers: dict[tuple[int, int], bytes]
) -> list[bytes]:
    """Record each command written to client and answer it by its bytes 1 and 4.

    An answer of several frames is given as their concatenation.
    """
    # Pass-through encryption, so write_gatt_char receives each command unencrypted
    # and can read its bytes 1 and 4.
    session.cipher_encrypt = MagicMock(update=bytes)
    written: list[bytes] = []

    async def write_gatt_char(_char: Any, command: bytearray, _response: bool) -> None:
        written.append(bytes(command))
        answer = answers.get((command[0x01], command[0x04]), b"")
        for start in range(0, len(answer), RESPONSE_FRAME_LEN):
            session._notify(0, bytearray(answer[start : start + RESPONSE_FRAME_LEN]))

    client.write_gatt_char = AsyncMock(side_effect=write_gatt_char)
    return written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "name"),
    [
        ("get_status", (0x0A,), "get_status 0x0A"),
        ("sync_rtc", (), "sync_rtc"),
        ("set_rtc", (CLOCK_WRITE_TIME,), "set_rtc"),
        ("set_timezone_info", (ZONE_PAYLOAD,), "set_timezone_info"),
    ],
)
async def test_push_commands_that_move_no_motor_log_once_on_no_answer(
    method: str,
    args: tuple[object, ...],
    name: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One debug line names the command and says it was not answered."""
    push_lock, lock, _session, client = _keycode_real_session("aa:bb:cc:dd:ee:37")
    client.write_gatt_char = AsyncMock()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.01)),
        _patched_host_clock(_HOST_TIME),
        pytest.raises(TimeoutError) as raised,
    ):
        await getattr(push_lock, method)(*args)

    error = f"Test Lock: lock did not answer {name}"
    assert str(raised.value) == error
    assert _failure_lines(caplog) == [
        (logging.DEBUG, f"Test Lock: {name} failed: TimeoutError: {error}")
    ]


@pytest.mark.asyncio
async def test_push_answers_without_lock_state_publish_no_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An answer without a lock state publishes nothing and keeps lock_state."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:39")
    lock, session, client = _lock_on_a_real_session(push_lock)
    before = LockState(
        lock=LockStatus.LOCKED,
        door=DoorStatus.CLOSED,
        battery=None,
        auth=AuthState(successful=True),
    )
    push_lock._lock_state = before
    published: list[LockState] = []
    push_lock.register_callback(lambda state, info, conn: published.append(state))
    _record_and_answer(
        session,
        client,
        {
            (Commands.GETSTATUS.value, StatusType.RTC.value): bb_frame(
                Commands.GETSTATUS.value, StatusType.RTC.value, 1793448000
            ),
            (Commands.SETRTC.value, _CLOCK_TIME_BYTE_4): CLOCK_WRITE_ACK,
            (Commands.TIMEZONE_INFO.value, ZONE_PAYLOAD[0]): ZONE_ACK + ZONE_REPLY,
        },
    )

    with (
        caplog.at_level(logging.INFO, logger="yalexs_ble.lock"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        _patched_host_clock(_HOST_TIME),
    ):
        assert (await push_lock.get_status(StatusType.RTC)).value == 1793448000
        await push_lock.sync_rtc()
        await push_lock.set_rtc(CLOCK_WRITE_TIME)
        assert await push_lock.set_timezone_info(ZONE_PAYLOAD) == ZONE_REPLY[0x04:0x10]

    assert published == []
    assert push_lock.lock_state == before
    assert "Unknown state" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "sent", "answer", "returned"),
    [
        pytest.param(
            "get_status",
            (StatusType.RTC.value,),
            (Commands.GETSTATUS, StatusType.RTC.value),
            bb_frame(Commands.GETSTATUS.value, StatusType.RTC.value, 1793448000),
            StatusReply(1793448000, ExchangeTimes(_HOST_TIME, _HOST_TIME)),
            id="status-poll-during-a-cycle",
        ),
        pytest.param(
            "sync_rtc",
            (),
            (Commands.SETRTC, _CLOCK_TIME_BYTE_4),
            CLOCK_WRITE_ACK,
            RtcWrite(
                CLOCK_WRITE_TIME, ExchangeTimes(CLOCK_WRITE_TIME, CLOCK_WRITE_TIME)
            ),
            id="clock-write-during-a-cycle",
        ),
        pytest.param(
            "sync_rtc",
            {"offset": 0.25},
            (Commands.SETRTC, _CLOCK_TIME_BYTE_4),
            CLOCK_WRITE_ACK,
            RtcWrite(
                CLOCK_WRITE_TIME,
                ExchangeTimes(CLOCK_WRITE_TIME - 0.25, CLOCK_WRITE_TIME - 0.25),
            ),
            id="clock-write-with-an-offset-during-a-cycle",
        ),
        pytest.param(
            "set_rtc",
            (CLOCK_WRITE_TIME,),
            (Commands.SETRTC, _CLOCK_TIME_BYTE_4),
            CLOCK_WRITE_ACK,
            RtcWrite(CLOCK_WRITE_TIME, ExchangeTimes(_HOST_TIME, _HOST_TIME)),
            id="clock-write-of-a-timestamp-during-a-cycle",
        ),
        pytest.param(
            "set_timezone_info",
            (ZONE_PAYLOAD,),
            (Commands.TIMEZONE_INFO, ZONE_PAYLOAD[0]),
            ZONE_REPLY,
            ZONE_REPLY[0x04:0x10],
            id="zone-write-during-a-cycle",
        ),
    ],
)
async def test_the_cycle_after_a_command_that_moves_no_motor_writes_no_command(
    method: str,
    args: tuple[object, ...] | dict[str, object],
    sent: tuple[Commands, int],
    answer: bytes,
    returned: object,
) -> None:
    """The update cycle that follows a command that moves no motor writes no command."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:3f")
    lock, session, client = _lock_on_a_real_session(push_lock)
    answers = dict(_STATUS_ANSWERS)
    answers[(sent[0].value, sent[1])] = answer
    written = _record_and_answer(session, client, answers)
    published: list[LockState] = []
    cycle_connecting = asyncio.Event()
    cycle_released = asyncio.Event()

    async def ensure_connected() -> Lock:
        cycle_connecting.set()
        await cycle_released.wait()
        return lock

    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
        _patched_host_clock(_HOST_TIME),
    ):
        # The first cycle polls the lock status, so the cycle under test has a reading.
        cycle = asyncio.create_task(push_lock._update())
        await cycle_connecting.wait()
        # The command queues on the operation lock the first cycle holds, so a flag
        # set before the command would be cleared by that cycle's poll.
        command = asyncio.create_task(call_method(push_lock, method, args))
        await asyncio.sleep(0)
        cycle_released.set()
        await cycle
        push_lock.register_callback(lambda state, info, conn: published.append(state))
        assert await command == returned
        await push_lock._update()

    push_lock._running = False

    assert [(Commands(command[0x01]), command[0x04]) for command in written] == [
        (Commands.GETSTATUS, StatusType.BATTERY.value),
        (Commands.GETSTATUS, StatusType.DOOR_ONLY.value),
        (Commands.GETSTATUS, StatusType.LOCK_ONLY.value),
        sent,
    ]
    # The cycle under test publishes its state on completion, in every row.
    assert [state.lock for state in published] == [LockStatus.LOCKED]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "reply_at", "second", "written_at"),
    [
        # The cooldown ends past 1001, so the second is 1002.
        pytest.param(
            "sync_rtc", {}, 1000.8, 1002, 1002.0, id="cooldown-past-the-second"
        ),
        # The cooldown ends less than RTC_SEND_LEAD before 1001.
        pytest.param(
            "sync_rtc",
            {},
            1001.0 - RTC_SEND_LEAD / 2 - COOLDOWN_TIME,
            1002,
            1002.0,
            id="cooldown-within-the-lead-of-the-second",
        ),
        pytest.param(
            "set_rtc",
            {"timestamp": 1000},
            1000.8,
            1000,
            1000.8 + COOLDOWN_TIME,
            id="a-timestamp-when-the-cooldown-ends",
        ),
    ],
)
async def test_a_clock_write_behind_a_get_log_runs_once_the_cooldown_ends(
    method: str,
    args: tuple[int, ...] | dict[str, int],
    reply_at: float,
    second: int,
    written_at: float,
) -> None:
    """sync_rtc chooses its second, and set_rtc writes, when the cooldown ends."""
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:4c")
    session.enable_cooldown()
    session.cipher_encrypt = MagicMock(update=bytes)
    writes: list[tuple[float, bytes]] = []

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        _patched_host_clock(1000.3) as clock,
    ):

        async def write_gatt_char(_char: Any, frame: bytes, _response: bool) -> None:
            writes.append((clock[0], bytes(frame)))
            session._notify(0, bytearray(CLOCK_WRITE_ACK))

        client.write_gatt_char = write_gatt_char
        # An update cycle holds the operation lock through its drain, which ends on
        # the GetLogError reply.
        async with push_lock._operation_lock:
            clock_write = asyncio.create_task(call_method(push_lock, method, args))
            await asyncio.sleep(0)
            clock[0] = reply_at
            session._notify(0, bytearray(_GET_LOG_ERROR))
        rtc_write = await clock_write

    push_lock._running = False

    ((at, frame),) = writes
    assert at == pytest.approx(written_at)
    assert frame[0x04:0x08] == second.to_bytes(4, "little")
    assert rtc_write.second == second
    assert (
        rtc_write.times.request_written,
        rtc_write.times.reply_received,
    ) == pytest.approx((written_at, written_at))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "args", "error", "match"),
    [
        (
            "get_status",
            (0x100,),
            ValueError,
            "Status type is not an unsigned one-byte value",
        ),
        (
            "get_status",
            (-1,),
            ValueError,
            "Status type is not an unsigned one-byte value",
        ),
        pytest.param("sync_rtc", (0.5,), TypeError, None, id="an-offset-by-position"),
        pytest.param(
            "sync_rtc",
            {"timestamp": CLOCK_WRITE_TIME},
            TypeError,
            None,
            id="a-timestamp-to-sync-rtc",
        ),
        *CLOCK_OFFSET_BAD_ARGUMENTS,
        pytest.param("set_rtc", (), TypeError, None, id="no-timestamp"),
        pytest.param(
            "set_rtc",
            {"timestamp": CLOCK_WRITE_TIME, "offset": 0.5},
            TypeError,
            None,
            id="an-offset-to-set-rtc",
        ),
        pytest.param(
            "set_rtc",
            (float(CLOCK_WRITE_TIME),),
            TypeError,
            "Clock timestamp has type float, not int",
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
            "Clock time is not an unsigned four-byte value",
            id="a-timestamp-below-zero",
        ),
        pytest.param(
            "set_rtc",
            (0x100000000,),
            ValueError,
            "Clock time is not an unsigned four-byte value",
            id="a-timestamp-past-four-bytes",
        ),
        (
            "set_timezone_info",
            (bytes(11),),
            ValueError,
            "Time zone payload is not 12 bytes: 11",
        ),
        (
            "set_timezone_info",
            (bytes(13),),
            ValueError,
            "Time zone payload is not 12 bytes: 13",
        ),
        *ZONE_PAYLOAD_BAD_ARGUMENTS,
    ],
)
async def test_push_commands_refuse_a_bad_argument(
    name: str,
    args: tuple[object, ...] | dict[str, object],
    error: type[Exception],
    match: str | None,
) -> None:
    """A bad argument raises without taking the operation lock."""
    push_lock, _lock, _session, _client = _keycode_real_session("aa:bb:cc:dd:ee:42")

    with pytest.raises(error, match=match):
        # Held, so a command that took the operation lock would time out here.
        async with push_lock._operation_lock, asyncio.timeout(1):
            await call_method(push_lock, name, args)

    push_lock._running = False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("always_connected", "second_cycle"),
    [
        (False, []),
        (True, [(Commands.GETSTATUS.value, StatusType.LOCK_ONLY.value)]),
    ],
    ids=["demand", "always-connected"],
)
async def test_update_sends_no_settings_command(
    always_connected: bool, second_cycle: list[tuple[int, int]]
) -> None:
    """No update cycle writes a settings command, on either connection policy."""
    push_lock = _operational_push_lock(
        "aa:bb:cc:dd:ee:34", always_connected=always_connected
    )
    lock, session, client = _lock_on_a_real_session(push_lock)
    client.set_connection_params = AsyncMock()
    # Captured at the client, so a command from any poll site is seen.
    written = _record_and_answer(session, client, _STATUS_ANSWERS)

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock._update()
        second_cycle_start = len(written)
        await push_lock._update()

    push_lock._running = False

    # The cycles wrote commands, so the check below is over real traffic.
    assert written
    settings_opcodes = {Commands.READSETTING.value, Commands.WRITESETTING.value}
    assert [command for command in written if command[0x01] in settings_opcodes] == []
    # The first cycle polls the battery, door, and lock status, so a
    # second-cycle poll can only be the lock status poll that keeps an
    # always-connected lock's connection alive.
    assert [
        (command[0x01], command[0x04]) for command in written[second_cycle_start:]
    ] == second_cycle
    assert push_lock.lock_status is LockStatus.LOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "name"),
    [
        ("get_parameter", (0xB2,), "get_parameter 0xB2"),
        ("set_parameter", (0xB2, 30), "set_parameter 0xB2"),
    ],
)
async def test_push_parameter_commands_log_once_on_no_answer(
    method: str,
    args: tuple[int, ...],
    name: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One debug line names the command, without a value, and says it was not
    answered."""
    push_lock, lock, _session, client = _keycode_real_session("aa:bb:cc:dd:ee:37")
    client.write_gatt_char = AsyncMock()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.01)),
        pytest.raises(TimeoutError) as raised,
    ):
        await getattr(push_lock, method)(*args)

    error = f"Test Lock: lock did not answer {name}"
    assert str(raised.value) == error
    assert _failure_lines(caplog) == [
        (logging.DEBUG, f"Test Lock: {name} failed: TimeoutError: {error}")
    ]


@pytest.mark.asyncio
async def test_push_parameter_commands_publish_no_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A parameter answer publishes nothing and leaves the lock state as it was."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:39")
    lock, session, client = _lock_on_a_real_session(push_lock)
    before = LockState(
        lock=LockStatus.LOCKED,
        door=DoorStatus.CLOSED,
        battery=None,
        auth=AuthState(successful=True),
    )
    push_lock._lock_state = before
    published: list[LockState] = []
    push_lock.register_callback(lambda state, info, conn: published.append(state))
    _record_and_answer(
        session,
        client,
        {
            **{
                (opcode, 0xB2): _parameter_answer(opcode, 0xB2, 30)
                for opcode in (Commands.READSETTING.value, Commands.WRITESETTING.value)
            },
            **{
                (opcode, 0x0D): _unity_answer(opcode, 0x0D, 0xFF)
                for opcode in (Commands.GETUNITY.value, Commands.SETUNITY.value)
            },
        },
    )

    with (
        caplog.at_level(logging.INFO, logger="yalexs_ble.lock"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
    ):
        assert await push_lock.get_parameter(0xB2) == 30
        assert await push_lock.set_parameter(0xB2, 30) == 30
        assert await push_lock.get_unity_parameter(0x0D) == 0xFF
        assert await push_lock.set_unity_parameter(0x0D, 0xFF) == 0xFF

    assert published == []
    assert push_lock.lock_state == before
    assert "Unknown state" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "opcode", "answer", "returned"),
    [
        pytest.param(
            "set_parameter",
            (0xB2, 30),
            Commands.WRITESETTING,
            _parameter_answer(Commands.WRITESETTING.value, 0xB2, 30),
            30,
            id="answered-write",
        ),
        pytest.param(
            "set_parameter",
            (0xB2, 30),
            Commands.WRITESETTING,
            None,
            None,
            id="unanswered-write",
        ),
        pytest.param(
            "get_parameter",
            (0xB2,),
            Commands.READSETTING,
            _parameter_answer(Commands.READSETTING.value, 0xB2, 30),
            30,
            id="answered-read",
        ),
        pytest.param(
            "set_unity_parameter",
            (0x0D, 0xFF),
            Commands.SETUNITY,
            _unity_answer(Commands.SETUNITY.value, 0x0D, 0xFF),
            0xFF,
            id="answered-unity-write",
        ),
        pytest.param(
            "set_unity_parameter",
            (0x0D, 0xFF),
            Commands.SETUNITY,
            None,
            None,
            id="unanswered-unity-write",
        ),
        pytest.param(
            "get_unity_parameter",
            (0x0D,),
            Commands.GETUNITY,
            _unity_answer(Commands.GETUNITY.value, 0x0D, 0xFF),
            0xFF,
            id="answered-unity-read",
        ),
    ],
)
async def test_a_parameter_command_does_not_make_the_next_cycle_poll_the_lock_status(
    method: str,
    args: tuple[int, ...],
    opcode: Commands,
    answer: bytes | None,
    returned: int | None,
) -> None:
    """A parameter read or write adds no lock status poll to the next update cycle."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:3f")
    lock, session, client = _lock_on_a_real_session(push_lock)
    # The link is up, so the cycle under test runs on the first cycle's connection.
    push_lock._client = lock
    answers = dict(_STATUS_ANSWERS)
    if answer is not None:
        answers[(opcode.value, args[0])] = answer
    written = _record_and_answer(session, client, answers)
    published: list[LockState] = []

    with patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.01)):
        # The first cycle polls the lock status, so the cycle under test has a reading.
        await push_lock._update()
        push_lock.register_callback(lambda state, info, conn: published.append(state))
        with (
            nullcontext()
            if answer is not None
            else pytest.raises(TimeoutError, match="did not answer")
        ):
            assert await getattr(push_lock, method)(*args) == returned
        await push_lock._update()

    push_lock._running = False

    assert [(Commands(command[0x01]), command[0x04]) for command in written] == [
        (Commands.GETSTATUS, StatusType.BATTERY.value),
        (Commands.GETSTATUS, StatusType.DOOR_ONLY.value),
        (Commands.GETSTATUS, StatusType.LOCK_ONLY.value),
        (opcode, args[0]),
    ]
    # The cycle under test publishes its state on completion, in every row.
    assert [state.lock for state in published] == [LockStatus.LOCKED]


@pytest.mark.asyncio
async def test_keep_alive_after_an_answered_write_polls_the_lock_status() -> None:
    """An answered write reschedules the keep-alive; its cycle polls the lock status."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:2f", always_connected=True)
    lock, session, client = _lock_on_a_real_session(push_lock)
    push_lock._client = lock
    client.set_connection_params = AsyncMock()
    answers = dict(_STATUS_ANSWERS)
    answers[(Commands.WRITESETTING.value, 0xB2)] = _parameter_answer(
        Commands.WRITESETTING.value, 0xB2, 30
    )
    written = _record_and_answer(session, client, answers)
    published: list[LockState] = []

    # The first cycle polls the lock status, so the keep-alive's cycle has a reading.
    await push_lock._update()
    first_cycle = len(written)
    after_the_first_cycle = push_lock._keep_alive_timer
    push_lock.register_callback(lambda state, info, conn: published.append(state))
    assert await push_lock.set_parameter(0xB2, 30) == 30

    keep_alive = push_lock._keep_alive_timer
    assert keep_alive is not None
    assert keep_alive is not after_the_first_cycle
    assert (
        KEEP_ALIVE_TIME - 1
        < keep_alive.when() - push_lock.loop.time()
        <= KEEP_ALIVE_TIME
    )
    # The call stands in for the timer firing; the cycle it schedules runs on the loop.
    push_lock._keep_alive()
    # Two yields: _deferred_update, the timer callback that creates the update
    # task, runs after this test resumes from the first.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert push_lock._update_task is not None
    await push_lock._update_task

    push_lock._running = False

    assert [
        (Commands(command[0x01]), command[0x04]) for command in written[first_cycle:]
    ] == [
        (Commands.WRITESETTING, 0xB2),
        (Commands.GETSTATUS, StatusType.LOCK_ONLY.value),
    ]
    assert [state.lock for state in published] == [LockStatus.LOCKED]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "first", "second", "late", "own", "returned"),
    [
        pytest.param(
            "set_parameter",
            (0xB2, 30),
            (0xB2, 3),
            _parameter_answer(Commands.WRITESETTING.value, 0xB2, 30),
            _parameter_answer(Commands.WRITESETTING.value, 0xB2, 3),
            30,
            id="parameter-write",
        ),
        pytest.param(
            "set_unity_parameter",
            (0x0D, 0xFF),
            (0x0D, 0x00),
            _unity_answer(Commands.SETUNITY.value, 0x0D, 0xFF),
            _unity_answer(Commands.SETUNITY.value, 0x0D, 0x00),
            0xFF,
            id="unity-write",
        ),
        pytest.param(
            "get_unity_parameter",
            (0x01,),
            (0x01,),
            _unity_answer(Commands.GETUNITY.value, 0x01, 2),
            _unity_answer(Commands.GETUNITY.value, 0x01, 3),
            2,
            id="unity-read",
        ),
    ],
)
async def test_push_parameter_late_answer_is_taken_by_the_next_command_it_matches(
    method: str,
    first: tuple[int, ...],
    second: tuple[int, ...],
    late: bytes,
    own: bytes,
    returned: int,
) -> None:
    """Known limit: a waiting command takes a late answer matching its opcode and id."""
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:36")
    writes = 0

    async def write_gatt_char(*_: object) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            session._notify(0, bytearray(late))
            session._notify(0, bytearray(own))

    client.write_gatt_char = write_gatt_char

    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.01)),
    ):
        with pytest.raises(
            TimeoutError, match=f"did not answer {method} 0x{first[0]:02X}"
        ):
            await getattr(push_lock, method)(*first)
        assert await getattr(push_lock, method)(*second) == returned

    assert writes == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "args", "match"),
    [
        ("get_parameter", (0x100,), "not an unsigned one-byte value"),
        ("set_parameter", (0x100, 30), "not an unsigned one-byte value"),
        ("set_parameter", (0xB2, 0x100000000), "not an unsigned four-byte value"),
        ("get_unity_parameter", (0x100,), "Parameter id is not an unsigned one-byte"),
        ("set_unity_parameter", (-1, 2), "Parameter id is not an unsigned one-byte"),
        ("set_unity_parameter", (0x01, 0x100), "value is not an unsigned one-byte"),
        ("set_unity_parameter", (0x01, -1), "value is not an unsigned one-byte"),
    ],
)
async def test_push_parameter_commands_refuse_a_bad_argument_without_connecting(
    name: str,
    args: tuple[int, ...],
    match: str,
) -> None:
    """A bad argument raises ValueError without taking the operation lock."""
    push_lock, _lock, _session, _client = _keycode_real_session("aa:bb:cc:dd:ee:42")

    with pytest.raises(ValueError, match=match):
        # Held, so a command that took the operation lock would time out here.
        async with push_lock._operation_lock, asyncio.timeout(1):
            await getattr(push_lock, name)(*args)

    push_lock._running = False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "answer", "command", "returned"),
    [
        pytest.param(
            "get_unity_parameter",
            (0x01,),
            _unity_answer(Commands.GETUNITY.value, 0x01, 2),
            # Constructed GetUnity: id 0x01 in entry 0, entries 1 to 3 zero.
            "ee3500da0100000000000000000000000200",
            2,
            id="read",
        ),
        pytest.param(
            "set_unity_parameter",
            (0x0D, 0xFF),
            _unity_answer(Commands.SETUNITY.value, 0x0D, 0xFF),
            # Constructed SetUnity: id 0x0D and value 0xFF in entry 0.
            "ee3400d00dff000000000000000000000200",
            0xFF,
            id="write",
        ),
    ],
)
async def test_a_unity_parameter_command_returns_the_value_in_the_reply(
    method: str,
    args: tuple[int, ...],
    answer: bytes,
    command: str,
    returned: int,
) -> None:
    """The call sends one entry and returns the value the reply holds for it."""
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:43")
    written = _record_and_answer(
        session, client, {(answer[0x01], answer[0x04]): answer}
    )

    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        assert await getattr(push_lock, method)(*args) == returned

    push_lock._running = False
    assert written == [bytes.fromhex(command)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "opcode"),
    [
        ("get_unity_parameter", (0x01,), Commands.GETUNITY),
        ("set_unity_parameter", (0x0D, 0xFF), Commands.SETUNITY),
    ],
)
@pytest.mark.parametrize("error", [0x01, 0xFF], ids=["error-0x01", "error-0xFF"])
async def test_a_unity_parameter_error_byte_raises_unity_parameter_error(
    method: str,
    args: tuple[int, ...],
    opcode: Commands,
    error: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-zero error byte raises UnityParameterError with command, id, and byte."""
    push_lock, lock, session, client = _keycode_real_session("aa:bb:cc:dd:ee:44")
    parameter = args[0]
    written = _record_and_answer(
        session,
        client,
        {
            (opcode.value, parameter): _unity_answer(
                opcode.value, parameter, 0, error=error
            )
        },
    )

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        pytest.raises(UnityParameterError) as raised,
    ):
        await getattr(push_lock, method)(*args)

    push_lock._running = False
    assert raised.value.command is opcode
    assert raised.value.parameter == parameter
    assert raised.value.error == error
    message = (
        f"{opcode.name} failed: error 0x{error:02X} "
        f"for Unity parameter 0x{parameter:02X}"
    )
    assert str(raised.value) == message
    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            f"Test Lock: {method} 0x{parameter:02X} failed: "
            f"UnityParameterError: {message}",
        )
    ]
    assert [(command[0x01], command[0x04]) for command in written] == [
        (opcode.value, parameter)
    ]


@pytest.mark.asyncio
async def test_every_supported_option_is_accepted_by_configure() -> None:
    """Every name supported_options() returns is accepted, and options then holds the
    value given."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:89", always_connected=False)
    keys = PushLock.supported_options()
    assert keys

    for value in (True, False):
        report = push_lock.configure(dict.fromkeys(keys, value))

        assert report.accepted == keys
        assert report.ignored == frozenset()
        for key in report.accepted:
            assert push_lock.options[key] is value


@pytest.mark.asyncio
async def test_supported_options_names_exactly_the_option_keys() -> None:
    """The names are listed here, so a key added or removed fails this test."""
    assert PushLock.supported_options() == frozenset(
        {
            "always_connected",
            "battery_reporting",
            "clock",
            "door_sense",
            "lease",
            "parameters",
            "secure_mode",
            "status",
            "unity_parameters",
            "unlatch",
        }
    )


# The keys whose value no library code acts on.
_STORED_KEYS = (
    "clock",
    "lease",
    "parameters",
    "secure_mode",
    "status",
    "unity_parameters",
    "unlatch",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _STORED_KEYS)
async def test_each_stored_key_sets_its_own_field(key: str) -> None:
    """Each stored key is accepted and sets its own field."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:a2", always_connected=False)

    report = push_lock.configure({key: True})

    assert report.accepted == frozenset({key})
    assert {name: push_lock.options[name] for name in _STORED_KEYS} == {
        name: True if name == key else None for name in _STORED_KEYS
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, False])
async def test_the_stored_keys_change_nothing_an_update_cycle_sends(
    value: bool,
) -> None:
    """An update cycle makes the same calls with the stored keys set as with none."""
    calls = []
    for options in ({}, dict.fromkeys(_STORED_KEYS, value)):
        push_lock = _named_push_lock("aa:bb:cc:dd:ee:a4", always_connected=False)
        push_lock.configure(options)
        push_lock._lock_info = TEST_LOCK_INFO
        mock_lock = _answering_lock(push_lock)

        await _run_one_cycle(push_lock, mock_lock)

        calls.append(mock_lock.mock_calls)

    assert calls[0]
    assert calls[1] == calls[0]


@pytest.mark.asyncio
async def test_configure_accepts_known_keys_and_reports_unknown_ones() -> None:
    """A known key sets its field; an unknown one is reported, not refused."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:80", always_connected=False)

    report = push_lock.configure(
        {"always_connected": True, "keypad_backlight": True, "chime_volume": False}
    )

    assert report.accepted == frozenset({"always_connected"})
    assert report.ignored == frozenset({"chime_volume", "keypad_backlight"})
    assert push_lock._always_connected is True


@pytest.mark.asyncio
async def test_configure_with_nothing_to_apply_reports_two_empty_sets() -> None:
    """An empty mapping changes no field and returns two empty sets."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:81", always_connected=False)

    report = push_lock.configure({})

    assert report == ConfigureReport(frozenset(), frozenset())
    assert push_lock._always_connected is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        *((key, 1) for key in sorted(PushLock.supported_options())),
        ("door_sense", "yes"),
    ],
)
async def test_configure_rejects_a_wrong_type_naming_the_key(
    key: str, value: Any
) -> None:
    """A wrong type raises TypeError naming the key and the type it takes."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:82", always_connected=False)
    expected = f"option '{key}' must be bool or None, got {type(value).__name__}"

    with pytest.raises(TypeError, match=expected):
        push_lock.configure({key: value})


@pytest.mark.asyncio
async def test_configure_refuses_a_name_that_is_not_a_string() -> None:
    """A name that is not a str raises TypeError naming the type it has."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:65", always_connected=False)
    options: dict[Any, Any] = {1: True}

    with pytest.raises(TypeError, match="option name must be str, got int"):
        push_lock.configure(options)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("always_connected", "first", "second", "key", "expected"),
    [
        pytest.param(
            False,
            {"always_connected": True},
            {"always_connected": None},
            "always_connected",
            False,
            id="none-after-true",
        ),
        pytest.param(
            True,
            {"always_connected": False},
            {"always_connected": None},
            "always_connected",
            True,
            id="none-after-false",
        ),
        pytest.param(
            False,
            {"always_connected": True},
            {},
            "always_connected",
            True,
            id="key-left-out",
        ),
        pytest.param(
            False,
            {"battery_reporting": True},
            {"battery_reporting": None},
            "battery_reporting",
            None,
            id="none-restores-a-default-of-none",
        ),
    ],
)
async def test_configure_restores_the_default_for_none(
    always_connected: bool,
    first: dict[str, bool],
    second: dict[str, bool | None],
    key: str,
    expected: bool | None,
) -> None:
    """None restores the value before the first call; a key left out keeps its value."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:88", always_connected=always_connected)
    push_lock.configure(first)

    report = push_lock.configure(second)

    assert report.accepted == frozenset(second)
    assert report.ignored == frozenset()
    assert push_lock.options[key] is expected


@pytest.mark.asyncio
async def test_configure_refuses_while_running() -> None:
    """configure() on a running PushLock raises RuntimeError and changes nothing."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:85", always_connected=False)
    push_lock._running = True

    with pytest.raises(
        RuntimeError, match="configure\\(\\) must run before start\\(\\)"
    ):
        push_lock.configure({"always_connected": True})

    push_lock._running = False
    assert push_lock._always_connected is False


@pytest.mark.asyncio
async def test_configure_and_the_constructor_set_the_same_always_connected_field() -> (
    None
):
    """The always_connected keyword and key set the same field."""
    from_keyword = _named_push_lock("aa:bb:cc:dd:ee:86", always_connected=True)

    from_configure = _named_push_lock("aa:bb:cc:dd:ee:87", always_connected=False)
    from_configure.configure({"always_connected": True})

    assert from_keyword._always_connected == from_configure._always_connected is True


@pytest.mark.asyncio
async def test_configure_report_is_reachable_from_the_package_root() -> None:
    """ConfigureReport is exported from the package root."""
    assert yalexs_ble.ConfigureReport is ConfigureReport
    assert "ConfigureReport" in yalexs_ble.__all__


@pytest.mark.asyncio
async def test_configure_report_is_none_before_any_call() -> None:
    """A new PushLock has no configure report."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e0", always_connected=False)

    assert push_lock.configure_report is None


@pytest.mark.asyncio
async def test_configure_report_is_the_report_of_the_last_call() -> None:
    """The property returns the report the last configure() call returned."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e1", always_connected=False)

    first = push_lock.configure({"always_connected": True})
    assert push_lock.configure_report is first

    second = push_lock.configure({"keypad_backlight": True})
    assert push_lock.configure_report is second


@pytest.mark.asyncio
async def test_configure_report_cannot_be_changed() -> None:
    """Assigning to a field of a ConfigureReport raises FrozenInstanceError."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e5", always_connected=False)
    report = push_lock.configure({"always_connected": True})

    with pytest.raises(FrozenInstanceError):
        report.accepted = frozenset()  # type: ignore[misc]


# A configure() call that raises: its options, its exception, and whether the
# PushLock is started before it.
_RAISING_CONFIGURE_CALLS = [
    pytest.param({"always_connected": 1}, TypeError, False, id="wrong-type"),
    pytest.param({1: True}, TypeError, False, id="name-not-a-string"),
    pytest.param(
        {"always_connected": True, 1: True},
        TypeError,
        False,
        id="a-name-not-a-string-after-a-value",
    ),
    pytest.param(
        {"battery_reporting": True, "door_sense": "yes"},
        TypeError,
        False,
        id="a-wrong-type-after-a-value",
    ),
    pytest.param(
        {"keypad_backlight": 1, "door_sense": "yes"},
        TypeError,
        False,
        id="an-unknown-key-before-a-wrong-type",
    ),
    pytest.param({"always_connected": True}, RuntimeError, True, id="after-start"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("options", "error", "started"), _RAISING_CONFIGURE_CALLS)
async def test_configure_report_is_unchanged_by_a_call_that_raises(
    options: dict[Any, Any], error: type[Exception], started: bool
) -> None:
    """A call that raises leaves the report of the call before it."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e2", always_connected=False)
    report = push_lock.configure({"always_connected": True})
    if started:
        await _start(push_lock)

    with pytest.raises(error):
        push_lock.configure(options)

    assert push_lock.configure_report is report


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "line"),
    [
        pytest.param(
            {"always_connected": True, "keypad_backlight": True, "chime_volume": False},
            "always_connected=True; ignored chime_volume, keypad_backlight",
            id="accepted-and-ignored",
        ),
        pytest.param(
            {"always_connected": None},
            "always_connected=None; ignored none",
            id="none",
        ),
        pytest.param(
            {"door_sense": True, "always_connected": False, "battery_reporting": None},
            "always_connected=False, battery_reporting=None, door_sense=True; "
            "ignored none",
            id="several-in-name-order",
        ),
        pytest.param(
            {"unlatch": None, "keypad_backlight": True, "status": False, "clock": True},
            "clock=True, status=False, unlatch=None; ignored keypad_backlight",
            id="each-value-and-an-ignored-name",
        ),
        pytest.param({}, "none; ignored none", id="empty"),
    ],
)
async def test_configure_logs_each_accepted_value_and_the_ignored_names(
    caplog: pytest.LogCaptureFixture, options: dict[str, bool | None], line: str
) -> None:
    """One INFO line gives each accepted key with its value, then the ignored names."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e3", always_connected=False)

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        push_lock.configure(options)

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.INFO, f"Test Lock: Configured options: {line}")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("options", "error", "started"), _RAISING_CONFIGURE_CALLS)
async def test_configure_logs_no_configuration_line_when_it_raises(
    caplog: pytest.LogCaptureFixture,
    options: dict[Any, Any],
    error: type[Exception],
    started: bool,
) -> None:
    """A call that raises logs no configuration line."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e4", always_connected=False)
    if started:
        await _start(push_lock)

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"), suppress(error):
        push_lock.configure(options)

    assert "Configured options" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("always_connected", [True, False])
async def test_options_before_any_call_holds_each_supported_key_at_its_default(
    always_connected: bool,
) -> None:
    """always_connected holds the constructor's value and every other key None."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e6", always_connected=always_connected)

    assert push_lock.options == {
        key: always_connected if key == "always_connected" else None
        for key in PushLock.supported_options()
    }


@pytest.mark.asyncio
async def test_options_holds_each_given_value_and_keeps_a_key_left_out() -> None:
    """A key a call gives holds its value; a key a later call leaves out keeps it."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e7", always_connected=False)
    push_lock.configure({"door_sense": True, "clock": False, "keypad_backlight": 3})

    push_lock.configure({"always_connected": True, "clock": True})

    assert push_lock.options == dict.fromkeys(PushLock.supported_options()) | {
        "always_connected": True,
        "clock": True,
        "door_sense": True,
        "keypad_backlight": 3,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("options", "error", "started"), _RAISING_CONFIGURE_CALLS)
async def test_options_is_unchanged_by_a_call_that_raises(
    options: dict[Any, Any], error: type[Exception], started: bool
) -> None:
    """A call that raises leaves every value the call before it set."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:e9", always_connected=False)
    push_lock.configure({"door_sense": True, "clock": False, "keypad_backlight": 3})
    before = push_lock.options
    if started:
        await _start(push_lock)

    with pytest.raises(error):
        push_lock.configure(options)

    assert push_lock.options == before


@pytest.mark.asyncio
async def test_changing_the_returned_options_changes_nothing_in_the_push_lock() -> None:
    """Adding, replacing and removing keys in the returned dict leaves options as it
    was."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:f0", always_connected=False)
    push_lock.configure({"door_sense": True, "keypad_backlight": 3, "chime_volume": 2})
    returned = push_lock.options

    returned["new_key"] = True
    returned["door_sense"] = False
    returned["chime_volume"] = 5
    del returned["keypad_backlight"]
    del returned["always_connected"]

    assert push_lock.options == dict.fromkeys(PushLock.supported_options()) | {
        "always_connected": False,
        "door_sense": True,
        "keypad_backlight": 3,
        "chime_volume": 2,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value", ["off", 3, [1, 2], None], ids=["str", "int", "list", "none"]
)
async def test_options_holds_an_unknown_key_with_the_last_value_given(
    value: Any,
) -> None:
    """An unknown key holds the object the last call gave it, None included."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:f3", always_connected=False)
    push_lock.configure({"keypad_backlight": "on"})

    push_lock.configure({"keypad_backlight": value})

    assert push_lock.options["keypad_backlight"] is value


# The battery_reporting option, the model, and the answer the poll follows.
_BATTERY_REPORTING_ANSWERS = [
    pytest.param(False, "SL-103", False, id="off-listed"),
    pytest.param(True, "SL-103", True, id="on-listed"),
    pytest.param(None, "SL-103", False, id="unset-listed"),
    pytest.param(False, "ASL-03", False, id="off-unlisted"),
    pytest.param(True, "ASL-03", True, id="on-unlisted"),
    pytest.param(None, "ASL-03", True, id="unset-unlisted"),
]


async def _run_one_cycle(push_lock: PushLock, mock_lock: MagicMock) -> None:
    """Run one update cycle against mock_lock with the PushLock marked running."""
    push_lock._running = True
    await _run_update(push_lock, mock_lock)
    push_lock._cancel_future_update()
    push_lock._running = False
    push_lock._cancel_disconnect_timer()


@pytest.mark.asyncio
@pytest.mark.parametrize(("option", "model", "answer"), _BATTERY_REPORTING_ANSWERS)
async def test_a_due_battery_poll_asks_exactly_when_battery_reporting_is_true(
    option: bool | None, model: str, answer: bool
) -> None:
    """An update cycle sends the battery request only when battery_reporting is True."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:54", always_connected=False)
    push_lock.configure({"battery_reporting": option})
    push_lock._lock_info = _lock_info(model)
    mock_lock = _answering_lock(push_lock)

    await _run_one_cycle(push_lock, mock_lock)

    assert push_lock.battery_reporting is answer
    assert mock_lock.battery.await_count == int(answer)


@pytest.mark.asyncio
@pytest.mark.parametrize(("option", "answer"), [(None, False), (True, True)])
async def test_battery_reporting_before_the_first_update_answers_from_the_option(
    option: bool | None, answer: bool
) -> None:
    """With no LockInfo, the answer is the option when set and False when unset."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:55", always_connected=False)
    push_lock.configure({"battery_reporting": option})

    assert push_lock._lock_info is None
    assert push_lock.battery_reporting is answer


@pytest.mark.asyncio
async def test_battery_reporting_off_skips_the_battery_poll() -> None:
    """Off sends no request and moves no deadline, on a model polled when unset."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:50", always_connected=True)
    push_lock.configure({"battery_reporting": False})
    push_lock._lock_info = TEST_LOCK_INFO

    mock_lock = MagicMock()
    mock_lock.battery = AsyncMock()

    assert await push_lock._poll_battery(mock_lock) is False

    mock_lock.battery.assert_not_awaited()
    # The gate returns before the cooldown and the refresh eviction, so a
    # later call with the option back on starts from an untouched deadline.
    assert push_lock._earliest_battery_attempt_time == NEVER_TIME
    assert push_lock._next_battery_refresh_time == NEVER_TIME
    assert BatteryState not in push_lock._seen_this_session


@pytest.mark.asyncio
@pytest.mark.parametrize(("option", "logged"), [(None, True), (False, False)])
async def test_the_battery_model_line_is_logged_only_with_the_option_unset(
    caplog: pytest.LogCaptureFixture, option: bool | None, logged: bool
) -> None:
    """The model line is for a listed model with the option unset, not for off."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:4f", always_connected=False)
    push_lock.configure({"battery_reporting": option})
    push_lock._lock_info = _lock_info("SL-103")

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        await push_lock._poll_battery(MagicMock())

    assert ("Needs battery workaround model SL-103" in caplog.text) is logged


# The door_sense option, the model, and the answer the door request follows.
# An empty model string is not on the deny list, so the option decides there.
_DOOR_SENSE_ANSWERS = [
    pytest.param(False, "ASL-03", False, id="off-unlisted"),
    pytest.param(True, "ASL-03", True, id="on-unlisted"),
    pytest.param(None, "ASL-03", True, id="unset-unlisted"),
    pytest.param(False, "ASL-02", False, id="off-listed"),
    pytest.param(True, "ASL-02", False, id="on-listed"),
    pytest.param(None, "ASL-02", False, id="unset-listed"),
    pytest.param(True, "", True, id="on-empty-model"),
    pytest.param(None, "", False, id="unset-empty-model"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("option", "model", "answer"), _DOOR_SENSE_ANSWERS)
async def test_an_update_cycle_asks_the_door_exactly_when_door_sense_is_true(
    option: bool | None, model: str, answer: bool
) -> None:
    """An update cycle sends the door status request only when door_sense is True."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:56", always_connected=False)
    push_lock.configure({"door_sense": option})
    push_lock._lock_info = _lock_info(model)
    mock_lock = _answering_lock(push_lock)

    await _run_one_cycle(push_lock, mock_lock)

    assert push_lock.door_sense is answer
    assert mock_lock.door_status.await_count == int(answer)


@pytest.mark.asyncio
async def test_battery_reporting_off_still_applies_a_pushed_reading() -> None:
    """battery_reporting False turns the request off, not the receive path."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:59", always_connected=False)
    push_lock.configure({"battery_reporting": False})
    push_lock._lock_info = TEST_LOCK_INFO

    push_lock._state_callback([BatteryState(4.0, 100)])

    assert push_lock.battery == BatteryState(4.0, 100)

    push_lock._cancel_disconnect_timer()


@pytest.mark.asyncio
async def test_door_sense_off_still_applies_a_pushed_door_status() -> None:
    """door_sense False turns the request off, not the receive path."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:5a", always_connected=False)
    push_lock.configure({"door_sense": False})
    push_lock._lock_info = TEST_LOCK_INFO

    push_lock._state_callback([DoorStatus.OPENED])

    assert push_lock.door_status is DoorStatus.OPENED
    assert push_lock.door_sense is False

    push_lock._cancel_disconnect_timer()


@pytest.mark.asyncio
@pytest.mark.parametrize(("option", "resolved"), [(None, False), (True, True)])
async def test_door_sense_before_the_first_update_answers_from_the_option(
    option: bool | None, resolved: bool
) -> None:
    """With no LockInfo, the answer is the option when set and False when unset."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:75", always_connected=False)
    push_lock.configure({"door_sense": option})

    assert push_lock._lock_info is None
    assert push_lock.door_sense is resolved


@pytest.mark.asyncio
async def test_door_sense_matches_a_suffixed_variant_on_the_deny_list() -> None:
    """The deny list matches a suffixed variant of a named model, such as ASL-02-EU."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:76", always_connected=False)
    push_lock.configure({"door_sense": True})
    push_lock._lock_info = _lock_info("ASL-02-EU")

    assert push_lock.door_sense is False
    assert push_lock._lock_info.door_sense is False


async def _started_on_a_real_lock(
    address: str, disconnect: Callable[[], Awaitable[None]]
) -> PushLock:
    """A started PushLock whose real Lock has a mock BLE client running disconnect."""
    push_lock = _named_push_lock(address, always_connected=False)
    await _start(push_lock)
    lock = _real_decoder(push_lock)
    lock.client = MagicMock(
        is_connected=True, disconnect=AsyncMock(side_effect=disconnect)
    )
    push_lock._client = lock
    return push_lock


async def _stopped_in_its_disconnect(
    address: str, events: list[str]
) -> tuple[PushLock, asyncio.Event]:
    """A stopped PushLock whose teardown is in its disconnect until the event is set."""
    closing = asyncio.Event()
    disconnecting = asyncio.Event()

    async def disconnect() -> None:
        disconnecting.set()
        await closing.wait()
        events.append("disconnected")

    stopped = await _started_on_a_real_lock(address, disconnect)
    stopped._cancel()
    await disconnecting.wait()
    return stopped, closing


async def _start_on_a_known_device(push_lock: PushLock) -> None:
    """Run start() with get_device returning a device, so an update is scheduled."""
    device = BLEDevice(push_lock.address, "Test Lock", None)
    with patch("yalexs_ble.push.get_device", AsyncMock(return_value=device)):
        await push_lock.start()


async def _start_and_record(start: Awaitable[None], events: list[str]) -> None:
    """Await a start() call, then append "started" to events."""
    await start
    events.append("started")


def _link_held_in_connect() -> tuple[MagicMock, asyncio.Event]:
    """A mock Lock whose connect sets the event and never returns."""
    connecting = asyncio.Event()

    async def connect(_max_attempts: int) -> None:
        connecting.set()
        await asyncio.Event().wait()

    link = MagicMock(spec=Lock, is_connected=False)
    link.connect = AsyncMock(side_effect=connect)
    return link, connecting


def _first_link(push_lock: PushLock, connected: Callable[[], None]) -> MagicMock:
    """A mock Lock for push_lock's next connect that answers a first update cycle."""
    link = _answering_lock(push_lock)
    link.is_connected = True
    link.connect = AsyncMock(side_effect=lambda _max_attempts: connected())
    link.lock_info = AsyncMock(return_value=TEST_LOCK_INFO)
    link.battery = AsyncMock()
    return link


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stopped_address", "restarted"),
    [
        ("AA:BB:CC:DD:EE:D2", "AA:BB:CC:DD:EE:D2"),
        ("AA:BB:CC:DD:EE:D2", "aa:bb:cc:dd:ee:d2"),
        ("aa:bb:cc:dd:ee:d2", "AA:BB:CC:DD:EE:D2"),
        ("AA:BB:CC:DD:EE:D2", None),
    ],
    ids=[
        "another-instance",
        "another-instance-lower-case",
        "a-stopped-instance-lower-case",
        "the-same-instance",
    ],
)
async def test_start_waits_for_the_disconnect_of_the_last_stop(
    caplog: pytest.LogCaptureFixture, stopped_address: str, restarted: str | None
) -> None:
    """start() returns once its address's teardown ends, before the first connect."""
    events: list[str] = []
    stopped, closing = await _stopped_in_its_disconnect(stopped_address, events)
    started = (
        stopped
        if restarted is None
        else _named_push_lock(restarted, always_connected=False)
    )
    link = _first_link(started, lambda: events.append("connected"))

    with (
        patch.object(started, "_get_lock_instance", return_value=link),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        starting = asyncio.create_task(
            _start_and_record(_start_on_a_known_device(started), events)
        )
        await asyncio.sleep(0)
        closing.set()
        await starting
        await _loop_clock_moves_on(ADV_UPDATE_COALESCE_SECONDS)
        await started.wait_for_first_update(1)

    assert events == ["disconnected", "started", "connected"]
    assert (
        "yalexs_ble.push",
        logging.DEBUG,
        "Test Lock: Waiting for the running teardowns of the address",
    ) in caplog.record_tuples


@pytest.mark.asyncio
async def test_validate_connects_after_the_disconnect_of_the_last_stop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """validate() on a new lock connects once its address's teardown ends."""
    address = "AA:BB:CC:DD:EE:EE"
    events: list[str] = []
    _stopped, closing = await _stopped_in_its_disconnect(address, events)
    validated = _named_push_lock(address, always_connected=False)
    validated.set_ble_device(BLEDevice(address, "Test Lock", None))
    link = _first_link(validated, lambda: events.append("connected"))
    link.disconnect = AsyncMock()

    with (
        patch.object(validated, "_get_lock_instance", return_value=link),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        validating = asyncio.create_task(validated.validate())
        await asyncio.sleep(0)
        closing.set()
        await validating

    assert events == ["disconnected", "connected"]
    assert (
        "yalexs_ble.push",
        logging.DEBUG,
        "Test Lock: Waiting for the running teardowns of the address",
    ) in caplog.record_tuples


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stopped_address",
    [None, "AA:BB:CC:DD:EE:D4"],
    ids=["no-stop", "a-stop-of-another-address"],
)
async def test_start_does_not_wait_without_a_stop_of_its_address(
    stopped_address: str | None,
) -> None:
    """start() does not wait when no teardown of its address is running."""
    events: list[str] = []
    if stopped_address is not None:
        stopped, closing = await _stopped_in_its_disconnect(stopped_address, events)
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:D3", always_connected=False)

    await asyncio.wait_for(_start_on_a_known_device(push_lock), 1)

    assert _update_scheduled(push_lock)
    assert events == []
    if stopped_address is not None:
        closing.set()
        await asyncio.gather(*stopped._background_tasks)


@pytest.mark.asyncio
async def test_after_two_stops_of_one_address_start_waits_for_both_teardowns() -> None:
    """Of two stops of one address, start() waits for both stops' teardowns."""
    address = "AA:BB:CC:DD:EE:D5"
    events: list[str] = []
    closing = {"first": asyncio.Event(), "second": asyncio.Event()}

    def disconnect(name: str) -> Callable[[], Awaitable[None]]:
        async def _disconnect() -> None:
            await closing[name].wait()
            events.append(f"{name} disconnected")

        return _disconnect

    first = await _started_on_a_real_lock(address, disconnect("first"))
    second = await _started_on_a_real_lock(address, disconnect("second"))
    first._cancel()
    second._cancel()
    started = _named_push_lock(address, always_connected=False)

    starting = asyncio.create_task(_start_and_record(_start(started), events))
    await asyncio.sleep(0)
    closing["second"].set()
    await asyncio.wait({starting}, timeout=0.05)
    closing["first"].set()
    await starting

    assert events == ["second disconnected", "first disconnected", "started"]
    assert _PENDING_TEARDOWNS.pending(address) == set()


@pytest.mark.asyncio
async def test_a_start_cancelled_while_it_waits_leaves_the_teardown_to_finish() -> None:
    """A start() canceled while it waits leaves the teardown to finish."""
    address = "AA:BB:CC:DD:EE:D6"
    events: list[str] = []
    stopped, closing = await _stopped_in_its_disconnect(address, events)
    (teardown,) = stopped._background_tasks
    starting = asyncio.create_task(
        _start(_named_push_lock(address, always_connected=False))
    )
    await asyncio.sleep(0)

    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    closing.set()
    await asyncio.wait({teardown})

    assert events == ["disconnected"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "events_seen"),
    [
        ("raised", ["disconnect raised", "started", "connected"]),
        ("cancelled", ["started", "disconnect raised", "connected"]),
    ],
    ids=["raised", "cancelled"],
)
async def test_start_goes_on_after_a_teardown_whose_disconnect_failed_or_was_canceled(
    caplog: pytest.LogCaptureFixture, ending: str, events_seen: list[str]
) -> None:
    """start() goes on after a canceled teardown or one whose disconnect raised."""
    address = "AA:BB:CC:DD:EE:D7"
    events: list[str] = []
    closing = asyncio.Event()
    disconnecting = asyncio.Event()

    async def disconnect() -> None:
        disconnecting.set()
        await closing.wait()
        events.append("disconnect raised")
        raise RuntimeError("backend fault")

    stopped = await _started_on_a_real_lock(address, disconnect)
    stopped._cancel()
    (teardown,) = stopped._background_tasks
    await disconnecting.wait()
    started = _named_push_lock(address, always_connected=False)
    link = _first_link(started, lambda: events.append("connected"))

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        starting = asyncio.create_task(_start_and_record(_start(started), events))
        await asyncio.sleep(0)
        if ending == "raised":
            closing.set()
        else:
            teardown.cancel()
        await starting
        with patch.object(started, "_get_lock_instance", return_value=link):
            connecting = asyncio.create_task(started._ensure_connected())
            await asyncio.wait({connecting}, timeout=0.05)
            closing.set()
            await connecting

    assert events == events_seen
    assert [
        (r.levelno, type(r.exc_info[1]))
        for r in caplog.records
        if r.getMessage() == "Test Lock: Disconnect raised"
    ] == [(logging.ERROR, RuntimeError)]


@pytest.mark.asyncio
async def test_a_restart_after_a_stop_during_a_connect_keeps_the_next_link() -> None:
    """A lock stopped mid-connect and restarted keeps the link its lock() connects."""
    push_lock = _backoff_lock("AA:BB:CC:DD:EE:D8")
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock._lock_state = _known_state(LockStatus.UNLOCKED)
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))
    events: list[str] = []
    closing = asyncio.Event()
    old, connecting = _link_held_in_connect()

    async def close_old() -> None:
        await closing.wait()
        events.append("old closed")

    old.disconnect = AsyncMock(side_effect=close_old)
    new = MagicMock(spec=Lock, is_connected=True)
    new.connect = AsyncMock(side_effect=lambda _max_attempts: events.append("connect"))

    async def force_lock(
        write_success_callback: Callable[[], None],
        result_callback: Callable[[bool], None],
    ) -> None:
        write_success_callback()
        result_callback(True)

    new.force_lock = force_lock

    async def restart_and_lock() -> None:
        await _start_on_a_known_device(push_lock)
        await push_lock.lock()

    with patch.object(push_lock, "_get_lock_instance", side_effect=[old, new]):
        push_lock._deferred_update()
        await asyncio.wait_for(connecting.wait(), 1)
        push_lock._cancel()
        restarting = asyncio.create_task(restart_and_lock())
        for _ in range(3):
            await asyncio.sleep(0)
        closing.set()
        await restarting

    assert push_lock.lock_status is LockStatus.LOCKED
    assert events == ["old closed", "connect"]
    new.disconnect.assert_not_awaited()
    old.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_restart_during_the_first_update_gets_its_own_first_update() -> None:
    """A lock restarted during its first update gets the restart's own first update."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EE:DD", always_connected=False)
    old, connecting = _link_held_in_connect()
    new = _first_link(push_lock, lambda: None)

    with patch.object(push_lock, "_get_lock_instance", side_effect=[old, new]):
        await _start_on_a_known_device(push_lock)
        first_wait = asyncio.create_task(push_lock.wait_for_first_update(5))
        await _loop_clock_moves_on(ADV_UPDATE_COALESCE_SECONDS)
        await asyncio.wait_for(connecting.wait(), 1)
        push_lock._cancel()
        await _start_on_a_known_device(push_lock)
        await _loop_clock_moves_on(ADV_UPDATE_COALESCE_SECONDS)
        await push_lock.wait_for_first_update(1)

    new.connect.assert_awaited_once()
    with pytest.raises(NotRunningError, match="stopped before the first update"):
        await first_wait


@pytest.mark.asyncio
async def test_start_waits_for_the_disconnect_a_stopped_drain_write_started() -> None:
    """start() waits for the disconnect the drain's canceled GetLog write started."""
    address = "AA:BB:CC:DD:EE:D9"
    events: list[str] = []
    writing = asyncio.Event()
    closing = asyncio.Event()
    stopped = _named_push_lock(address, always_connected=False)
    lock, _ = _drain_on_a_real_session(stopped, [_count_reply(0)])
    stopped.set_ble_device(BLEDevice(address, "Test Lock", None))
    assert lock.session is not None
    lock.session._notifications_started = True
    client = cast(MagicMock, lock.client)
    answer = client.write_gatt_char.side_effect

    async def write(char: object, command: bytearray, response: bool) -> None:
        if command[0x01] != Commands.GETLOG.value:
            await answer(char, command, response)
            return
        writing.set()
        await asyncio.Event().wait()

    async def stop_notify(*_: object) -> None:
        await asyncio.sleep(0)  # a GATT request, so other tasks run meanwhile

    async def disconnect() -> None:
        if not client.is_connected:
            return
        client.is_connected = False
        await closing.wait()
        events.append("disconnected")

    client.write_gatt_char = AsyncMock(side_effect=write)
    client.stop_notify = AsyncMock(side_effect=stop_notify)
    client.disconnect = AsyncMock(side_effect=disconnect)
    stopped.register_log_record_callback(_recorder([]))
    await asyncio.wait_for(writing.wait(), 1)
    stopped._cancel()
    started = _named_push_lock(address, always_connected=False)

    starting = asyncio.create_task(_start_and_record(_start(started), events))
    await asyncio.wait({starting}, timeout=0.05)
    closing.set()
    await starting

    assert events == ["disconnected", "started"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disconnect_error", "logged"),
    [
        (None, []),
        (
            TimeoutError(),
            [(logging.DEBUG, "Test Lock: Failed to disconnect from lock")],
        ),
        (
            RuntimeError("backend fault"),
            [(logging.ERROR, "Test Lock: Disconnect raised")],
        ),
    ],
    ids=["disconnected", "disconnect-timed-out", "disconnect-runtime-error"],
)
async def test_start_waits_for_a_stopped_drain_to_end(
    caplog: pytest.LogCaptureFixture,
    disconnect_error: Exception | None,
    logged: list[tuple[int, str]],
) -> None:
    """start() waits for a canceled drain whose log record callback is still ending."""
    address = "AA:BB:CC:DD:EE:DA"
    events: list[str] = []
    delivering = asyncio.Event()
    finishing = asyncio.Event()
    stopped = _named_push_lock(address, always_connected=False)
    lock, _ = _drain_on_a_real_session(
        stopped, [_count_reply(0), _RECORDS[0], _GET_LOG_ERROR]
    )
    cast(MagicMock, lock.client).disconnect.side_effect = disconnect_error
    stopped.set_ble_device(BLEDevice(address, "Test Lock", None))

    async def deliver(_record: LogRecord, _backlog: bool) -> None:
        delivering.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await finishing.wait()
            events.append("callback ended")
            raise

    stopped.register_log_record_callback(deliver)
    await asyncio.wait_for(delivering.wait(), 1)
    with caplog.at_level(logging.DEBUG, logger="yalexs_ble"):
        stopped._cancel()
        started = _named_push_lock(address, always_connected=False)

        starting = asyncio.create_task(_start_and_record(_start(started), events))
        await asyncio.wait({starting}, timeout=0.05)
        finishing.set()
        await starting

    assert events == ["callback ended", "started"]
    assert [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.getMessage()
        in {"Test Lock: Disconnect raised", "Test Lock: Failed to disconnect from lock"}
    ] == logged


@pytest.mark.asyncio
async def test_no_keep_alive_runs_after_a_stop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The keep-alive timer armed before a stop does not fire after it."""
    push_lock = _connected_always_on_lock("AA:BB:CC:DD:EE:DB")
    push_lock._client = MagicMock(spec=Lock, is_connected=True)
    push_lock._schedule_next_keep_alive(0)

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"):
        push_lock._cancel()
        await asyncio.gather(*push_lock._background_tasks)
        await asyncio.sleep(0)

    messages = [record.getMessage() for record in caplog.records]
    assert "Test Lock: Executing forced disconnect: stopping" in messages
    assert "Test Lock: Executing keep alive" not in messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [None, AuthError("Authentication error: key or slot (key index) is incorrect")],
    ids=["answered", "raised-after-the-connect"],
)
async def test_validate_disconnects_its_client_before_it_returns(
    error: Exception | None,
) -> None:
    """validate() returns or raises with its link closed and no disconnect timer."""
    address = "AA:BB:CC:DD:EE:DC"
    push_lock = _named_push_lock(address, always_connected=False)
    push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
    link = _first_link(push_lock, lambda: None)
    link.disconnect = AsyncMock()
    if error is not None:
        link.lock_info = AsyncMock(side_effect=error)

    with (
        patch.object(push_lock, "_get_lock_instance", return_value=link),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(DisconnectedError) if error is not None else nullcontext(),
    ):
        await push_lock.validate()

    link.connect.assert_awaited_once()
    link.disconnect.assert_awaited_once()
    assert push_lock._disconnect_timer is None
    _AUTH_FAILURE_HISTORY.auth_success(address)


_GATT_ERROR = BleakError("Bluetooth GATT Error handle=18 error=2 description=Error")
_GATT_ERROR_133 = BleakError(
    "Bluetooth GATT Error handle=18 error=133 description=Error"
)


async def _running_on_the_proxy(address: str) -> PushLock:
    """A running, always-connected lock.

    Its first update connected through the caller's esp_backend().
    """
    push_lock = _backoff_lock(address)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
    await push_lock._update()
    return push_lock


async def _lock_on_the_proxy(proxy: EspProxy, address: str) -> tuple[Lock, EspClient]:
    """A Lock connected through proxy, and its client."""
    push_lock = _named_push_lock(address, always_connected=False)
    push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
    lock = push_lock._get_lock_instance()
    with esp_backend(proxy):
        await lock.connect()
    return lock, proxy.clients[0]


def _failures_above_debug(
    caplog: pytest.LogCaptureFixture,
) -> list[tuple[str, int, str]]:
    """The yalexs_ble records above DEBUG that hold a traceback."""
    return [
        (r.name, r.levelno, r.getMessage())
        for r in caplog.records
        if r.name.startswith("yalexs_ble") and r.levelno > logging.DEBUG and r.exc_info
    ]


def _request_failures(caplog: pytest.LogCaptureFixture) -> list[tuple[int, type]]:
    """The level and error type of each logged disconnect request that raised."""
    return [
        (r.levelno, type(r.exc_info[1]))
        for r in caplog.records
        if r.getMessage() == "Test Lock: Failed to disconnect from lock"
    ]


_DISCONNECT_RAISED = ("yalexs_ble.push", logging.ERROR, "Test Lock: Disconnect raised")
_FAILED_WRITE_DISCONNECT_RAISED = (
    "yalexs_ble.session",
    logging.ERROR,
    "Test Lock: Disconnect after a failed write raised",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [_GATT_ERROR, _GATT_ERROR_133], ids=["no-backoff", "backoff"]
)
async def test_a_failed_write_sends_one_disconnect_before_the_retry_connects(
    error: BleakError,
) -> None:
    """A write that fails with the link up ends it with one disconnect request."""
    proxy = EspProxy()
    with esp_backend(proxy):
        push_lock = await _running_on_the_proxy("AA:BB:CC:DD:EE:E2")
        proxy.clients[0].next_write_error[WRITE_CHARACTERISTIC] = error
        with patch("yalexs_ble.push.asyncio.sleep", new=AsyncMock()):
            await push_lock._update()

    assert proxy.log == ["connect", "disconnect request", "connected=False", "connect"]


@pytest.mark.asyncio
async def test_a_retry_connects_again_after_a_known_cleanup_disconnect_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A retry connects again after an unanswered poll and a timed-out disconnect."""
    proxy = EspProxy()
    with esp_backend(proxy):
        push_lock = await _running_on_the_proxy("AA:BB:CC:DD:EF:06")
        first = proxy.clients[0]
        real_write = first.write_gatt_char

        async def write(char: Any, data: bytes, response: bool) -> None:
            if (
                data[0x01] == Commands.GETSTATUS.value
                and data[0x04] == StatusType.LOCK_ONLY.value
            ):
                return
            await real_write(char, data, response)

        with (
            patch.object(first, "write_gatt_char", write),
            patch.object(first, "disconnect", side_effect=TimeoutError),
            patch("yalexs_ble.util.asyncio_timeout", _timeout_of(0.05)),
            caplog.at_level(logging.DEBUG, logger="yalexs_ble"),
        ):
            await push_lock._update()

    assert proxy.log == ["connect", "the lock ends the link", "connect"]
    assert push_lock.is_connected
    assert "Test Lock: Disconnecting after a failed write" not in [
        r.getMessage() for r in caplog.records
    ]
    assert _request_failures(caplog) == [(logging.DEBUG, TimeoutError)]
    assert _failures_above_debug(caplog) == []


@pytest.mark.asyncio
async def test_a_timed_disconnect_whose_request_times_out_logs_no_task_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The idle timer's disconnect logs a request that times out at DEBUG only."""
    address = "AA:BB:CC:DD:EF:08"
    proxy = EspProxy()
    push_lock = _named_push_lock(address, always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
    with esp_backend(proxy):
        await push_lock._update()

    with (
        patch.object(proxy.clients[0], "disconnect", side_effect=TimeoutError),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble"),
    ):
        push_lock._disconnect_with_timer(DISCONNECT_DELAY)
        await asyncio.gather(*push_lock._background_tasks)
        await asyncio.sleep(0)

    assert push_lock._client is None
    assert push_lock._disconnect_timer is None
    assert _request_failures(caplog) == [(logging.DEBUG, TimeoutError)]
    assert _failures_above_debug(caplog) == []


async def _status_poll_held_in_its_write(
    lock: Lock, client: EspClient, failing: asyncio.Event
) -> asyncio.Task[LockStatus]:
    """Start a status poll whose write fails with _GATT_ERROR once failing is set."""
    real_write = client.write_gatt_char
    writing = asyncio.Event()

    async def write(char: Any, data: bytes, _response: bool) -> None:
        if char.uuid != WRITE_CHARACTERISTIC:
            await real_write(char, data, _response)
            return
        writing.set()
        await failing.wait()
        raise _GATT_ERROR

    client.write_gatt_char = write  # type: ignore[method-assign]
    polling = asyncio.create_task(lock.lock_status())
    await asyncio.wait_for(writing.wait(), 1)
    return polling


async def _shutdown_write_raises(
    _lock: Lock, client: EspClient, error: Exception
) -> None:
    """Make the shutdown write raise error."""
    client.next_write_error[SECURE_WRITE_CHARACTERISTIC] = error


async def _request_raises(lock: Lock, client: EspClient, error: Exception) -> None:
    """Make the disconnect request fail a poll begun before it, then raise error."""
    lock.is_secure = False
    failing = asyncio.Event()
    polling = await _status_poll_held_in_its_write(lock, client, failing)
    real_disconnect = client.disconnect
    calls = 0

    async def disconnect() -> None:
        nonlocal calls
        calls += 1
        if calls > 1:
            await real_disconnect()
            return
        failing.set()
        with pytest.raises(BleakError):
            await polling
        raise error

    client.disconnect = disconnect  # type: ignore[method-assign]


async def _shutdown_write_and_its_disconnect_raise(
    _lock: Lock, client: EspClient, error: Exception
) -> None:
    """Make the shutdown write raise error and its disconnect leave the link up."""
    client.next_write_error[SECURE_WRITE_CHARACTERISTIC] = error
    real_disconnect = client.disconnect
    calls = 0

    async def disconnect() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError
        await real_disconnect()

    client.disconnect = disconnect  # type: ignore[method-assign]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arrange", "error", "raised"),
    [
        (_shutdown_write_raises, _GATT_ERROR_133, False),
        (_shutdown_write_raises, BrokenPipeError("pipe"), True),
        (_shutdown_write_raises, AttributeError("no attribute"), True),
        (_request_raises, TimeoutError(), False),
        (_request_raises, RuntimeError("backend fault"), True),
        (_shutdown_write_and_its_disconnect_raise, BrokenPipeError("pipe"), True),
    ],
    ids=[
        "bleak-error",
        "broken-pipe",
        "attribute-error",
        "request-timeout",
        "request-runtime-error",
        "failed-write-disconnect-timeout",
    ],
)
async def test_a_stop_whose_disconnect_fails_sends_one_request_before_the_next_start(
    caplog: pytest.LogCaptureFixture,
    arrange: Callable[[Lock, EspClient, Exception], Awaitable[None]],
    error: Exception,
    raised: bool,
) -> None:
    """A stop whose shutdown or request fails sends one request before a restart."""
    address = "AA:BB:CC:DD:EE:E3"
    proxy = EspProxy()
    started = _named_push_lock(address, always_connected=False)
    started._lock_info = TEST_LOCK_INFO
    with (
        esp_backend(proxy),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        stopped = await _running_on_the_proxy(address)
        assert stopped._client is not None
        await arrange(stopped._client, proxy.clients[0], error)
        stopped._cancel()
        await asyncio.wait_for(_start(started), 1)
        proxy.log.append("started")
        started.set_ble_device(BLEDevice(address, "Test Lock", None))
        await started._update()
        await _loop_clock_moves_on(0.01)

    assert proxy.log == [
        "connect",
        "disconnect request",
        "connected=False",
        "started",
        "connect",
    ]
    assert started.is_connected
    assert [
        (r.levelno, r.exc_info[1])
        for r in caplog.records
        if r.getMessage() == "Test Lock: Disconnect raised"
    ] == ([(logging.ERROR, error)] if raised else [])


@pytest.mark.asyncio
async def test_a_disconnect_cancelled_in_its_shutdown_ends_without_waiting() -> None:
    """Lock.disconnect() canceled in its shutdown write ends with the link up."""
    proxy = EspProxy()
    lock, client = await _lock_on_the_proxy(proxy, "AA:BB:CC:DD:EF:05")
    writing = asyncio.Event()

    async def held_write(_char: Any, _data: bytes, _response: bool) -> None:
        writing.set()
        await asyncio.Event().wait()

    with patch.object(client, "write_gatt_char", held_write):
        closing = asyncio.create_task(lock.disconnect())
        await asyncio.wait_for(writing.wait(), 1)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert client.is_connected
        await asyncio.wait_for(client.down.wait(), 1)

    assert proxy.log == ["connect", "disconnect request", "connected=False"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_write", "log"),
    [
        (
            True,
            [
                "connect",
                "disconnect request",
                "connected=False",
                "released",
                "returned",
            ],
        ),
        (False, ["connect", "the lock ends the link", "returned", "released"]),
    ],
    ids=["failed-write-disconnect", "no-failed-write-disconnect"],
)
async def test_disconnect_of_a_down_link_sends_no_request(
    failed_write: bool, log: list[str]
) -> None:
    """Lock.disconnect() of a down link sends no request and waits for a running one."""
    proxy = EspProxy()
    lock, client = await _lock_on_the_proxy(proxy, "AA:BB:CC:DD:EE:E4")
    client.hold_after_answer = asyncio.Event()
    if failed_write:
        client.next_write_error[WRITE_CHARACTERISTIC] = _GATT_ERROR
        with pytest.raises(BleakError):
            await lock.lock_status()
        await asyncio.wait_for(client.down.wait(), 1)
    else:
        proxy.send_connected_false("the lock ends the link")

    closing = asyncio.create_task(lock.disconnect())
    closing.add_done_callback(lambda _: proxy.log.append("returned"))
    await asyncio.wait({closing}, timeout=0.05)
    proxy.log.append("released")
    client.hold_after_answer.set()
    await closing

    assert proxy.log == log


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _GATT_ERROR,
        BleakError("Bluetooth GATT Error handle=18 error=1 description=Invalid handle"),
    ],
    ids=["gatt-error", "invalid-handle"],
)
async def test_a_failed_handshake_write_sends_one_disconnect(error: BleakError) -> None:
    """A handshake write that fails with the link up ends it with one disconnect."""
    proxy = EspProxy()
    proxy.next_secure_write_error = error
    push_lock = _named_push_lock(
        "AA:BB:CC:DD:EE:E5", always_connected=False, key="00" * 16
    )
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))

    with esp_connections(proxy), pytest.raises(BleakError):
        await push_lock._ensure_connected()

    assert proxy.log == ["connect", "disconnect request", "connected=False"]


@pytest.mark.asyncio
async def test_a_failed_connect_whose_disconnect_times_out_raises_the_connect_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed connect raises its own error when its cleanup disconnect times out."""
    proxy = EspProxy()
    proxy.next_secure_write_error = _GATT_ERROR
    push_lock = _named_push_lock(
        "AA:BB:CC:DD:EF:07", always_connected=False, key="00" * 16
    )
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))

    with (
        esp_connections(proxy),
        patch.object(EspClient, "disconnect", side_effect=TimeoutError),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble"),
        pytest.raises(BleakError) as raised,
    ):
        await push_lock._ensure_connected()

    assert raised.value is _GATT_ERROR
    assert _request_failures(caplog) == [(logging.DEBUG, TimeoutError)]
    assert _failures_above_debug(caplog) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["running", "raised", "cancelled"])
async def test_a_lock_reads_not_connected_until_its_connect_completes(
    ending: str,
) -> None:
    """Lock.is_connected reads False until its connect completes, with the link up."""
    proxy = EspProxy()
    push_lock = _named_push_lock("AA:BB:CC:DD:EF:0A", always_connected=False)
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))
    lock = push_lock._get_lock_instance()
    in_handshake = asyncio.Event()

    async def setup_session(_lock: Lock) -> None:
        in_handshake.set()
        if ending == "raised":
            raise AuthError("key refused")
        await asyncio.Event().wait()

    with esp_connections(proxy), patch.object(Lock, "_setup_session", setup_session):
        connecting = asyncio.create_task(lock.connect())
        await asyncio.wait_for(in_handshake.wait(), 1)
        if ending == "cancelled":
            connecting.cancel()
        if ending != "running":
            await asyncio.wait({connecting})
        assert proxy.clients[0].is_connected
        assert not lock.is_connected
        connecting.cancel()
        with suppress(AuthError, asyncio.CancelledError):
            await connecting


def _handshake_refused_once() -> Callable[[Lock], Awaitable[None]]:
    """A _setup_session that raises AuthError, then sets up identity ciphers."""
    identity_setup = Lock._setup_session
    calls = 0

    async def setup_session(lock: Lock) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise AuthError("key refused")
        await identity_setup(lock)

    return setup_session


async def _held_forever(_client: EspClient) -> None:
    """A backend disconnect that never returns."""
    await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["request-timed-out", "cancelled"])
async def test_the_next_attempt_after_a_connect_that_did_not_complete_connects_again(
    caplog: pytest.LogCaptureFixture, ending: str
) -> None:
    """An attempt after a connect that raised or was canceled connects again."""
    proxy = EspProxy()
    push_lock = _named_push_lock("AA:BB:CC:DD:EF:0B", always_connected=False)
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))

    async def disconnect(client: EspClient) -> None:
        proxy.log.append("disconnect")
        if ending == "request-timed-out":
            raise TimeoutError
        await _held_forever(client)

    with (
        esp_backend(proxy),
        patch.object(Lock, "_setup_session", _handshake_refused_once()),
        patch.object(EspClient, "disconnect", disconnect),
        patch("yalexs_ble.push.CLOSE_LIMIT", 0.01),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        if ending == "request-timed-out":
            with pytest.raises(AuthError):
                await push_lock._ensure_connected()
        else:
            connecting = asyncio.create_task(push_lock._ensure_connected())
            await _loop_clock_moves_on(0.01)
            connecting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await connecting
        assert proxy.clients[0].is_connected
        await push_lock._ensure_connected()

    assert proxy.log == ["connect", "disconnect", "connect"]
    assert push_lock.is_connected
    failed = r"Test Lock: Failed to connect due to .*, forcing disconnect"
    assert sum(bool(re.fullmatch(failed, r.getMessage())) for r in caplog.records) == 1


def _held_disconnects(
    entered: asyncio.Event, released: asyncio.Event
) -> Callable[[EspClient], Awaitable[None]]:
    """A backend disconnect that waits for released before the proxy's request."""
    real_disconnect = EspClient.disconnect

    async def disconnect(client: EspClient) -> None:
        entered.set()
        await released.wait()
        await real_disconnect(client)

    return disconnect


# A canceled caller, and the next connection attempt for its address.
_CancelledCaller = tuple[asyncio.Task[None], Callable[[], Coroutine[Any, Any, None]]]


def _restart_and_update(address: str) -> Callable[[], Coroutine[Any, Any, None]]:
    """A coroutine function that starts a new PushLock for address, then updates it."""

    async def restart_and_update() -> None:
        started = _named_push_lock(address, always_connected=False)
        started._lock_info = TEST_LOCK_INFO
        await _start(started)
        started.set_ble_device(BLEDevice(address, "Test Lock", None))
        await started._update()

    return restart_and_update


def _held_handshakes(entered: asyncio.Event) -> Callable[[Lock], Awaitable[None]]:
    """A _setup_session that sets entered and never returns."""

    async def setup_session(_lock: Lock) -> None:
        entered.set()
        await asyncio.Event().wait()

    return setup_session


async def _cancel_an_update_in_its_close(
    proxy: EspProxy, address: str, entered: asyncio.Event
) -> _CancelledCaller:
    """Cancel an update in the disconnect after its failed write."""
    push_lock = await _running_on_the_proxy(address)
    proxy.clients[0].next_write_error[WRITE_CHARACTERISTIC] = _GATT_ERROR
    caller = asyncio.create_task(push_lock._update())
    await asyncio.wait_for(entered.wait(), 1)
    caller.cancel()
    return caller, push_lock._update


async def _cancel_a_stop_in_its_close(
    _proxy: EspProxy, address: str, entered: asyncio.Event
) -> _CancelledCaller:
    """Cancel a stop's teardown in its disconnect."""
    push_lock = await _running_on_the_proxy(address)
    push_lock._cancel()
    (teardown,) = push_lock._background_tasks
    await asyncio.wait_for(entered.wait(), 1)
    teardown.cancel()
    return teardown, _restart_and_update(address)


async def _cancel_a_validate_in_its_close(
    _proxy: EspProxy, address: str, entered: asyncio.Event
) -> _CancelledCaller:
    """Cancel a validate() in its closing disconnect."""
    caller = asyncio.create_task(_validated_on_the_proxy(address).validate())
    await asyncio.wait_for(entered.wait(), 1)
    caller.cancel()
    return caller, _restart_and_update(address)


async def _cancel_an_update_in_its_connect(
    _proxy: EspProxy, address: str, _entered: asyncio.Event
) -> _CancelledCaller:
    """Cancel an update in its connect's handshake."""
    push_lock = _backoff_lock(address)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
    handshake = asyncio.Event()
    with patch.object(Lock, "_setup_session", _held_handshakes(handshake)):
        caller = asyncio.create_task(push_lock._update())
        await asyncio.wait_for(handshake.wait(), 1)
    caller.cancel()
    return caller, push_lock._update


async def _cancel_a_validate_in_its_update(
    _proxy: EspProxy, address: str, _entered: asyncio.Event
) -> _CancelledCaller:
    """Cancel a validate() in its update's first write."""
    writing = asyncio.Event()
    real_write = EspClient.write_gatt_char

    async def write(client: EspClient, char: Any, data: bytes, response: bool) -> None:
        if char.uuid == WRITE_CHARACTERISTIC:
            await _held(writing)
        await real_write(client, char, data, response)

    with patch.object(EspClient, "write_gatt_char", write):
        caller = asyncio.create_task(_validated_on_the_proxy(address).validate())
        await asyncio.wait_for(writing.wait(), 1)
    caller.cancel()
    return caller, _restart_and_update(address)


async def _cancel_a_stop_awaiting_its_update(
    _proxy: EspProxy, address: str, _entered: asyncio.Event
) -> _CancelledCaller:
    """Cancel a stop's teardown while it awaits the update it canceled."""
    push_lock = await _running_on_the_proxy(address)
    asked = asyncio.Event()
    real_write = EspClient.write_gatt_char

    async def write(client: EspClient, char: Any, data: bytes, response: bool) -> None:
        if char.uuid == WRITE_CHARACTERISTIC:
            asked.set()
            return
        await real_write(client, char, data, response)

    with patch.object(EspClient, "write_gatt_char", write):
        push_lock._deferred_update()
        await asyncio.wait_for(asked.wait(), 1)
    push_lock._cancel()
    (teardown,) = push_lock._background_tasks
    await asyncio.sleep(0)
    teardown.cancel()
    return teardown, _restart_and_update(address)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel", "before_the_close"),
    [
        (_cancel_an_update_in_its_close, ["connect"]),
        (_cancel_a_stop_in_its_close, ["connect", "the lock ends the link"]),
        (_cancel_a_validate_in_its_close, ["connect", "the lock ends the link"]),
        (_cancel_an_update_in_its_connect, ["connect"]),
        (_cancel_a_validate_in_its_update, ["connect"]),
        (_cancel_a_stop_awaiting_its_update, ["connect", "the lock ends the link"]),
    ],
    ids=[
        "update-in-its-close",
        "teardown-in-its-close",
        "validate-in-its-close",
        "update-in-its-connect",
        "validate-in-its-update",
        "teardown-awaiting-its-update",
    ],
)
async def test_a_cancelled_caller_ends_at_once_and_the_next_connect_waits_for_its_close(
    cancel: Callable[
        [EspProxy, str, asyncio.Event],
        Awaitable[_CancelledCaller],
    ],
    before_the_close: list[str],
) -> None:
    """A canceled caller ends at once; the next connect waits for its close."""
    proxy = EspProxy()
    entered = asyncio.Event()
    released = asyncio.Event()
    with (
        esp_backend(proxy),
        patch.object(EspClient, "disconnect", _held_disconnects(entered, released)),
    ):
        caller, next_attempt = await cancel(proxy, "AA:BB:CC:DD:EF:10", entered)
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.wait({caller}, timeout=1)
        proxy.log.append("caller ended" if caller.done() else "caller waits")
        connecting = asyncio.create_task(next_attempt())
        await asyncio.wait({connecting}, timeout=0.05)
        proxy.log.append("released")
        released.set()
        await connecting

    assert caller.cancelled()
    assert proxy.log == [
        *before_the_close,
        "caller ended",
        "released",
        "disconnect request",
        "connected=False",
        "connect",
    ]


@pytest.mark.asyncio
async def test_a_restart_after_a_stop_during_a_retry_cleanup_waits_for_its_close() -> (
    None
):
    """A restarted lock connects only after the stopped update's cleanup close."""
    address = "AA:BB:CC:DD:EF:11"
    proxy = EspProxy()
    entered = asyncio.Event()
    released = asyncio.Event()
    started = _named_push_lock(address, always_connected=False)
    started._lock_info = TEST_LOCK_INFO
    with esp_backend(proxy):
        stopped = await _running_on_the_proxy(address)
        proxy.clients[0].next_write_error[WRITE_CHARACTERISTIC] = _GATT_ERROR
        with patch.object(
            EspClient, "disconnect", _held_disconnects(entered, released)
        ):
            stopped._deferred_update()
            await asyncio.wait_for(entered.wait(), 1)
            stopped._cancel()
            await asyncio.wait_for(_start(started), 1)
            started.set_ble_device(BLEDevice(address, "Test Lock", None))
            connecting = asyncio.create_task(started._update())
            await asyncio.wait({connecting}, timeout=0.05)
            proxy.log.append("released")
            released.set()
            await connecting

    assert proxy.log == [
        "connect",
        "released",
        "disconnect request",
        "connected=False",
        "connect",
    ]


_GAVE_UP_ON_THE_CLOSE = "Test Lock: Gave up on the close after 1.0 seconds"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limit_lands_in", "given_up", "log"),
    [
        (
            "the request",
            [_GAVE_UP_ON_THE_CLOSE],
            ["connect", "the lock ends the link", "connect"],
        ),
        ("the shutdown", [_GAVE_UP_ON_THE_CLOSE], ["connect", "connect"]),
        (
            "the shutdown write",
            [
                _GAVE_UP_ON_THE_CLOSE,
                "Test Lock: Gave up on the failed-write disconnects after a further "
                "1.0 seconds",
            ],
            ["connect", "connect"],
        ),
    ],
)
async def test_a_close_that_never_ends_is_given_up_on_at_the_limit(
    caplog: pytest.LogCaptureFixture,
    limit_lands_in: str,
    given_up: list[str],
    log: list[str],
) -> None:
    """A close past CLOSE_LIMIT is given up on and the next attempt connects."""
    held = asyncio.Event()

    async def held_forever(*_args: Any) -> None:
        held.set()
        await asyncio.Event().wait()

    real_write = EspClient.write_gatt_char

    async def write(client: EspClient, char: Any, data: bytes, response: bool) -> None:
        if char.uuid == SECURE_WRITE_CHARACTERISTIC:
            await held_forever()
        await real_write(client, char, data, response)

    def gave_up() -> list[tuple[int, str]]:
        return [
            (r.levelno, r.getMessage())
            for r in caplog.records
            if r.getMessage().startswith("Test Lock: Gave up")
        ]

    proxy = EspProxy()
    with (
        esp_backend(proxy),
        patch("yalexs_ble.push.CLOSE_LIMIT", 1.0),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        push_lock = await _running_on_the_proxy("AA:BB:CC:DD:EF:12")
        push_lock._running = False
        with (
            patch.object(EspClient, "disconnect", held_forever),
            patch.object(Lock, "_shutdown_connection", held_forever)
            if limit_lands_in == "the shutdown"
            else nullcontext(),
            patch.object(EspClient, "write_gatt_char", write)
            if limit_lands_in == "the shutdown write"
            else nullcontext(),
        ):
            closing = asyncio.create_task(push_lock._execute_disconnect())
            await asyncio.wait_for(held.wait(), 1)
            for logged in range(1, len(given_up) + 1):
                await _loop_clock_moves_on(logged * 1.0)
                await asyncio.wait({closing}, timeout=0.05)
                assert closing.done() is (logged == len(given_up))
                assert gave_up() == [
                    (logging.DEBUG, line) for line in given_up[:logged]
                ]
            await closing
        await asyncio.wait_for(push_lock._update(), 1)

    assert proxy.log == log


@pytest.mark.asyncio
async def test_a_timeout_error_raised_in_a_close_reaches_its_caller(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A TimeoutError a close raises before CLOSE_LIMIT is raised, not given up on."""
    proxy = EspProxy()
    with (
        esp_backend(proxy),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        push_lock = await _running_on_the_proxy("AA:BB:CC:DD:EF:15")
        push_lock._running = False
        with (
            patch.object(
                Lock, "_shutdown_connection", AsyncMock(side_effect=TimeoutError)
            ),
            pytest.raises(TimeoutError),
        ):
            await asyncio.wait_for(push_lock._execute_disconnect(), 1)

    assert proxy.log == ["connect", "disconnect request", "connected=False"]
    assert not [r for r in caplog.records if "Gave up" in r.getMessage()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("waiter", "waiting", "waits_before_the_give_up"),
    [
        (
            "the same instance",
            "Test Lock: Connection already in progress, waiting for it to complete",
            False,
        ),
        (
            "a second instance",
            "Test Lock: Waiting for the running link closes of the address",
            True,
        ),
    ],
)
async def test_the_next_attempt_waits_for_a_disconnect_a_give_up_left_running(
    caplog: pytest.LogCaptureFixture,
    waiter: str,
    waiting: str,
    waits_before_the_give_up: bool,
) -> None:
    """A failed write's disconnect left by a give-up holds the next connect off."""
    address = "AA:BB:CC:DD:EF:16"
    proxy = EspProxy()
    shutdown_written = asyncio.Event()
    entered = asyncio.Event()
    released = asyncio.Event()
    real_write = EspClient.write_gatt_char

    async def write(client: EspClient, char: Any, data: bytes, response: bool) -> None:
        if client is proxy.clients[0] and char.uuid == SECURE_WRITE_CHARACTERISTIC:
            shutdown_written.set()
            await asyncio.Event().wait()
        await real_write(client, char, data, response)

    with (
        esp_backend(proxy),
        patch("yalexs_ble.push.CLOSE_LIMIT", 1.0),
        patch.object(EspClient, "disconnect", _held_disconnects(entered, released)),
        patch.object(EspClient, "write_gatt_char", write),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        push_lock = await _running_on_the_proxy(address)
        push_lock._running = False
        closing = asyncio.create_task(push_lock._execute_disconnect())
        if waiter == "a second instance":
            connecting = asyncio.create_task(_restart_and_update(address)())
            await asyncio.wait({connecting}, timeout=0.05)
        await asyncio.wait_for(shutdown_written.wait(), 1)
        await _loop_clock_moves_on(1.0)
        await asyncio.wait_for(entered.wait(), 1)
        if waiter == "the same instance":
            connecting = asyncio.create_task(push_lock._update())
        await asyncio.wait({connecting}, timeout=0.05)
        proxy.log.append("released")
        released.set()
        await asyncio.wait_for(connecting, 1)
        await asyncio.wait_for(closing, 1)

    assert proxy.log == [
        "connect",
        "released",
        "disconnect request",
        "connected=False",
        "connect",
    ]
    messages = [r.getMessage() for r in caplog.records]
    [gave_up] = [
        i for i, m in enumerate(messages) if m.startswith("Test Lock: Gave up")
    ]
    assert (messages.index(waiting) < gave_up) is waits_before_the_give_up


@pytest.mark.asyncio
async def test_a_connect_waits_for_both_running_closes_of_its_address() -> None:
    """An attempt connects only after both running closes of its address end."""
    address = "AA:BB:CC:DD:EF:17"
    proxy = EspProxy()
    real_disconnect = EspClient.disconnect
    with esp_backend(proxy):
        first = await _running_on_the_proxy(address)
        second = await _running_on_the_proxy(address)
        releases = {client: asyncio.Event() for client in proxy.clients}
        entered: list[EspClient] = []
        both_entered = asyncio.Event()

        async def disconnect(client: EspClient) -> None:
            entered.append(client)
            if len(entered) == len(releases):
                both_entered.set()
            await releases[client].wait()
            await real_disconnect(client)

        with patch.object(EspClient, "disconnect", disconnect):
            closes = []
            for push_lock in (first, second):
                push_lock._running = False
                closes.append(asyncio.create_task(push_lock._execute_disconnect()))
            await asyncio.wait_for(both_entered.wait(), 1)
            connecting = asyncio.create_task(_restart_and_update(address)())
            for client in entered:
                await asyncio.wait({connecting}, timeout=0.05)
                proxy.log.append("released")
                releases[client].set()
            await asyncio.wait_for(connecting, 1)
            await asyncio.gather(*closes)

    assert proxy.log == [
        "connect",
        "connect",
        "the lock ends the link",
        "the lock ends the link",
        "released",
        "disconnect request",
        "connected=False",
        "released",
        "disconnect request",
        "connected=False",
        "connect",
    ]


@pytest.mark.asyncio
async def test_a_canceled_close_whose_caller_was_canceled_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A close a canceled caller left running reports no error when canceled too."""
    proxy = EspProxy()
    entered = asyncio.Event()
    loop_errors: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
    try:
        with (
            esp_backend(proxy),
            patch.object(
                EspClient, "disconnect", _held_disconnects(entered, asyncio.Event())
            ),
            caplog.at_level(logging.DEBUG),
        ):
            caller, _ = await _cancel_an_update_in_its_close(
                proxy, "AA:BB:CC:DD:EF:18", entered
            )
            await asyncio.wait({caller}, timeout=1)
            caplog.clear()
            left_running = asyncio.all_tasks() - {asyncio.current_task()}
            for task in left_running:
                task.cancel()
            await asyncio.wait(left_running, timeout=1)
            await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(None)

    assert caller.cancelled()
    assert left_running
    assert all(task.cancelled() for task in left_running)
    assert loop_errors == []
    assert [r for r in caplog.records if r.levelno > logging.DEBUG] == []


@pytest.mark.asyncio
async def test_the_next_attempt_closes_a_lock_left_by_a_failed_keep_alive_write() -> (
    None
):
    """After a keep-alive write fails, the next connect waits for its disconnect."""
    proxy = EspProxy()
    released = asyncio.Event()
    with esp_backend(proxy):
        push_lock = await _running_on_the_proxy("AA:BB:CC:DD:EF:13")
        client = proxy.clients[0]
        client.hold_after_answer = released
        client.next_write_error[WRITE_CHARACTERISTIC] = _GATT_ERROR
        push_lock._last_operation_complete_time = time.monotonic() - 24.0
        push_lock._hold_update()
        await push_lock._keep_link_alive()
        await asyncio.wait_for(client.down.wait(), 1)
        connecting = asyncio.create_task(push_lock._update())
        await asyncio.wait({connecting}, timeout=0.05)
        proxy.log.append("released")
        released.set()
        await connecting

    assert proxy.log == [
        "connect",
        "disconnect request",
        "connected=False",
        "released",
        "connect",
    ]


@pytest.mark.asyncio
async def test_a_stop_gives_up_on_a_drain_that_ignores_its_cancellation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop waits CLOSE_LIMIT for a drain whose callback ignores the cancellation."""
    address = "AA:BB:CC:DD:EF:14"
    events: list[str] = []
    delivering = asyncio.Event()
    finishing = asyncio.Event()
    stopped = _named_push_lock(address, always_connected=False)
    _drain_on_a_real_session(stopped, [_count_reply(0), _RECORDS[0], _GET_LOG_ERROR])
    stopped.set_ble_device(BLEDevice(address, "Test Lock", None))

    async def deliver(*_: Any) -> None:
        delivering.set()
        while not finishing.is_set():
            with suppress(asyncio.CancelledError):
                await finishing.wait()
        events.append("callback ended")

    stopped.register_log_record_callback(deliver)
    await asyncio.wait_for(delivering.wait(), 1)
    started = _named_push_lock(address, always_connected=False)
    with (
        patch("yalexs_ble.push.CLOSE_LIMIT", 0.01),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        stopped._cancel()
        starting = asyncio.create_task(_start_and_record(_start(started), events))
        await asyncio.wait({starting}, timeout=0.5)
        finishing.set()
        await starting
        await asyncio.sleep(0)

    assert events == ["started", "callback ended"]
    assert (
        "yalexs_ble.push",
        logging.ERROR,
        "Test Lock: The canceled activity log drain did not end in 0.01 seconds",
    ) in caplog.record_tuples


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "teardown_cancelled", [False, True], ids=["waited", "cancelled"]
)
async def test_a_write_failing_during_a_stops_request_holds_the_next_connect(
    teardown_cancelled: bool,
) -> None:
    """The disconnect of a write failing in a stop's request holds the next connect."""
    address = "AA:BB:CC:DD:EF:16"
    proxy = EspProxy()
    entered = asyncio.Event()
    released = asyncio.Event()
    started = _named_push_lock(address, always_connected=False)
    started._lock_info = TEST_LOCK_INFO
    with esp_backend(proxy):
        stopped = await _running_on_the_proxy(address)
        lock, client = stopped._client, proxy.clients[0]
        assert lock is not None
        lock.is_secure = False
        failing = asyncio.Event()
        polling = await _status_poll_held_in_its_write(lock, client, failing)
        real_disconnect = client.disconnect
        calls = 0

        async def disconnect() -> None:
            nonlocal calls
            calls += 1
            if calls > 1:
                entered.set()
                await released.wait()
                await real_disconnect()
                return
            request = asyncio.ensure_future(real_disconnect())
            await asyncio.sleep(0)
            failing.set()
            with pytest.raises(BleakError):
                await polling
            await request

        client.disconnect = disconnect  # type: ignore[method-assign]
        stopped._cancel()
        (teardown,) = stopped._background_tasks
        await asyncio.wait_for(entered.wait(), 1)
        if teardown_cancelled:
            teardown.cancel()

        async def restart() -> None:
            await _start(started)
            started.set_ble_device(BLEDevice(address, "Test Lock", None))
            await started._update()

        restarting = asyncio.create_task(restart())
        await asyncio.wait({restarting}, timeout=0.05)
        proxy.log.append("released")
        released.set()
        await restarting

    assert proxy.log == [
        "connect",
        "disconnect request",
        "connected=False",
        "released",
        "disconnect request",
        "connected=False",
        "connect",
    ]


@pytest.mark.asyncio
async def test_a_failed_connect_whose_close_raises_logs_it_once_and_connects_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed connect's close that raises is logged once and is not sent again."""
    proxy = EspProxy()
    push_lock = _named_push_lock("AA:BB:CC:DD:EF:17", always_connected=False)
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))

    with (
        esp_backend(proxy),
        patch.object(Lock, "_setup_session", _handshake_refused_once()),
        patch.object(
            EspClient, "disconnect", side_effect=RuntimeError("backend fault")
        ) as disconnect,
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        with pytest.raises(AuthError):
            await push_lock._ensure_connected()
        await push_lock._ensure_connected()

    assert disconnect.await_count == 1
    assert proxy.log == ["connect", "connect"]
    assert push_lock.is_connected
    assert [
        (r.levelno, r.getMessage(), type(r.exc_info[1]))
        for r in caplog.records
        if r.levelno >= logging.ERROR
    ] == [
        (
            logging.ERROR,
            "Test Lock: Failed to disconnect after failed connect",
            RuntimeError,
        )
    ]


@pytest.mark.asyncio
async def test_the_close_a_cancelled_connect_leaves_logs_its_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The close a canceled connect leaves running logs its error at ERROR."""
    proxy = EspProxy()
    handshake = asyncio.Event()
    push_lock = _named_push_lock("AA:BB:CC:DD:EF:18", always_connected=False)
    push_lock.set_ble_device(BLEDevice(push_lock.address, "Test Lock", None))

    with (
        esp_backend(proxy),
        patch.object(
            EspClient, "disconnect", side_effect=RuntimeError("backend fault")
        ),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
    ):
        with patch.object(Lock, "_setup_session", _held_handshakes(handshake)):
            connecting = asyncio.create_task(push_lock._ensure_connected())
            await asyncio.wait_for(handshake.wait(), 1)
            connecting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await connecting
        await push_lock._ensure_connected()

    assert proxy.log == ["connect", "connect"]
    assert [
        (r.levelno, type(r.exc_info[1]))
        for r in caplog.records
        if r.getMessage() == "Test Lock: Disconnect raised"
    ] == [(logging.ERROR, RuntimeError)]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_its_cleanup", [True, False], ids=["cleanup", "connect"])
async def test_a_stop_during_a_failed_connect_sends_its_lock_one_close(
    in_its_cleanup: bool,
) -> None:
    """A stop in a connect or its cleanup sends one close, before the next connect."""
    address = "AA:BB:CC:DD:EF:0C"
    proxy = EspProxy()
    released = asyncio.Event()
    handshake = asyncio.Event()
    connected = asyncio.Event()
    clients: list[EspClient] = []
    closes: list[Lock] = []
    real_establish = proxy.establish
    real_disconnect = Lock.disconnect

    async def establish(*args: Any, **kwargs: Any) -> EspClient:
        client = await real_establish(*args, **kwargs)
        client.hold_after_answer = released
        clients.append(client)
        connected.set()
        return client

    async def disconnect(lock: Lock) -> None:
        closes.append(lock)
        await real_disconnect(lock)

    stopped = _named_push_lock(address, always_connected=False, key="00" * 16)
    stopped._running = True
    stopped.set_ble_device(BLEDevice(address, "Test Lock", None))
    proxy.next_secure_write_error = _GATT_ERROR if in_its_cleanup else None

    with (
        patch.object(proxy, "establish", establish),
        esp_connections(proxy),
        patch.object(Lock, "disconnect", disconnect),
    ):
        with (
            nullcontext()
            if in_its_cleanup
            else patch.object(Lock, "_setup_session", _held_handshakes(handshake))
        ):
            stopped._deferred_update()
            if in_its_cleanup:
                await asyncio.wait_for(connected.wait(), 1)
                await asyncio.wait_for(clients[0].down.wait(), 1)
            else:
                await asyncio.wait_for(handshake.wait(), 1)
            stopped._cancel()
        with esp_backend(proxy):
            connecting = asyncio.create_task(_restart_and_update(address)())
            await asyncio.wait({connecting}, timeout=0.05)
            proxy.log.append("released")
            released.set()
            await connecting

    assert len(closes) == 1
    assert proxy.log == [
        "connect",
        "disconnect request",
        "connected=False",
        "released",
        "connect",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("waited", "ends_link", "disconnect_calls", "log"),
    [
        (
            False,
            False,
            2,
            [
                "connect",
                "the lock ends the link",
                "disconnect request",
                "connected=False",
            ],
        ),
        (True, False, 2, ["connect", "disconnect request", "connected=False"]),
        (True, True, 1, ["connect"]),
    ],
    ids=["ended-link-up", "waited-link-up", "waited-link-down"],
)
async def test_disconnect_sends_a_request_when_a_raised_disconnect_left_the_link_up(
    caplog: pytest.LogCaptureFixture,
    waited: bool,
    ends_link: bool,
    disconnect_calls: int,
    log: list[str],
) -> None:
    """Lock.disconnect() sends a request if a raised disconnect left the link up."""
    proxy = EspProxy()
    lock, client = await _lock_on_the_proxy(proxy, "AA:BB:CC:DD:EE:E6")
    real_disconnect = client.disconnect
    released = asyncio.Event()
    if not waited:
        released.set()

    async def disconnect() -> None:
        if disconnect_mock.await_count > 1:
            await real_disconnect()
            return
        await released.wait()
        if ends_link:
            client.link_down()
        raise BleakError("disconnect refused")

    caplog.set_level(logging.DEBUG, logger="yalexs_ble.session")
    client.next_write_error[WRITE_CHARACTERISTIC] = _GATT_ERROR
    with patch.object(client, "disconnect", side_effect=disconnect) as disconnect_mock:
        with pytest.raises(BleakError):
            await lock.lock_status()
        for _ in range(3):
            await asyncio.sleep(0)
        closing = asyncio.create_task(lock.disconnect())
        await asyncio.sleep(0)
        released.set()
        await asyncio.wait_for(closing, 1)

    assert "Disconnect after a failed write raised" in caplog.text
    assert disconnect_mock.await_count == disconnect_calls
    assert not client.is_connected
    assert proxy.log == log


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (BleakError("disconnect refused"), False),
        (TimeoutError(), False),
        (AttributeError("no attribute"), False),
        (EOFError("eof"), False),
        (BrokenPipeError("pipe"), False),
        (RuntimeError("backend fault"), True),
    ],
    ids=[
        "bleak-error",
        "timeout",
        "attribute-error",
        "eof-error",
        "broken-pipe",
        "runtime-error",
    ],
)
async def test_disconnect_logs_a_known_request_failure_and_raises_any_other(
    caplog: pytest.LogCaptureFixture, error: Exception, raised: bool
) -> None:
    """Lock.disconnect() logs a BLEAK_RETRY_EXCEPTIONS error and raises others."""
    proxy = EspProxy()
    lock, client = await _lock_on_the_proxy(proxy, "AA:BB:CC:DD:EE:E7")

    with (
        patch.object(client, "disconnect", side_effect=error) as disconnect_mock,
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.lock"),
        pytest.raises(type(error)) if raised else nullcontext(),
    ):
        await asyncio.wait_for(lock.disconnect(), 1)

    disconnect_mock.assert_awaited_once()
    assert [
        (r.levelno, r.exc_info[1])
        for r in caplog.records
        if r.getMessage() == "Test Lock: Failed to disconnect from lock"
    ] == ([] if raised else [(logging.DEBUG, error)])


def _validated_on_the_proxy(address: str) -> PushLock:
    """A PushLock never started, with lock info, for validate() on the proxy."""
    push_lock = _named_push_lock(address, always_connected=False)
    push_lock._lock_info = TEST_LOCK_INFO
    push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
    return push_lock


async def _key_error(_writing: asyncio.Event) -> None:
    """A write refused with the error the session reads as a wrong key."""
    await asyncio.sleep(0)
    raise _GATT_ERROR_133


async def _held(writing: asyncio.Event) -> None:
    """A write that never returns."""
    writing.set()
    await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_write", "raised", "disconnect_error", "above_debug"),
    [
        (None, None, TimeoutError, []),
        (_key_error, AuthError, TimeoutError, []),
        (_held, asyncio.CancelledError, TimeoutError, []),
        (None, None, RuntimeError, [_DISCONNECT_RAISED]),
        (
            _key_error,
            AuthError,
            RuntimeError,
            [_FAILED_WRITE_DISCONNECT_RAISED, _DISCONNECT_RAISED],
        ),
        (
            _held,
            asyncio.CancelledError,
            RuntimeError,
            [_FAILED_WRITE_DISCONNECT_RAISED, _DISCONNECT_RAISED],
        ),
    ],
    ids=[
        "answered-timeout",
        "auth-error-timeout",
        "cancelled-timeout",
        "answered-runtime-error",
        "auth-error-runtime-error",
        "cancelled-runtime-error",
    ],
)
async def test_validate_ends_as_its_update_did_when_its_disconnect_raises(
    caplog: pytest.LogCaptureFixture,
    first_write: Callable[[asyncio.Event], Awaitable[None]] | None,
    raised: type[BaseException] | None,
    disconnect_error: type[Exception],
    above_debug: list[tuple[str, int, str]],
) -> None:
    """validate() ends as its update did when its closing disconnect raises."""
    address = "AA:BB:CC:DD:EE:EB"
    proxy = EspProxy()
    push_lock = _validated_on_the_proxy(address)
    writing = asyncio.Event()
    real_write = EspClient.write_gatt_char

    async def write(client: EspClient, char: Any, data: bytes, response: bool) -> None:
        if first_write is not None and char.uuid == WRITE_CHARACTERISTIC:
            await first_write(writing)
        await real_write(client, char, data, response)

    async def disconnect(_client: EspClient) -> None:
        raise disconnect_error

    if raised is AuthError:
        for _ in range(AUTH_FAILURE_TO_START_REAUTH - 1):
            _AUTH_FAILURE_HISTORY.auth_failed(address)
    try:
        with (
            esp_backend(proxy),
            patch.object(EspClient, "write_gatt_char", write),
            patch.object(EspClient, "disconnect", disconnect),
            caplog.at_level(logging.DEBUG, logger="yalexs_ble"),
        ):
            validating = asyncio.create_task(push_lock.validate())
            if raised is asyncio.CancelledError:
                await asyncio.wait_for(writing.wait(), 1)
                validating.cancel()
            with pytest.raises(raised) if raised is not None else nullcontext():
                await validating
            await push_lock._wait_for_closes()
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(address)

    assert _failures_above_debug(caplog) == above_debug
    closing_message = (
        "Test Lock: Failed to disconnect from lock"
        if disconnect_error is TimeoutError
        else "Test Lock: Disconnect raised"
    )
    [closing] = [r for r in caplog.records if r.getMessage() == closing_message]
    assert isinstance(closing.exc_info[1], disconnect_error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("always_connected", "started_during_the_update", "timer_armed"),
    [(False, False, True), (True, False, False), (False, True, True)],
    ids=["demand-connection", "always-connected", "started-during-the-update"],
)
async def test_validate_on_a_started_lock_leaves_its_link_up(
    always_connected: bool, started_during_the_update: bool, timer_armed: bool
) -> None:
    """validate() on a lock running when its update ends leaves its link and timer."""
    address = "AA:BB:CC:DD:EE:ED"
    proxy = EspProxy()
    push_lock = _named_push_lock(address, always_connected=always_connected)
    push_lock._lock_info = TEST_LOCK_INFO
    if not started_during_the_update:
        await _start(push_lock)
    push_lock.set_ble_device(BLEDevice(address, "Test Lock", None))
    writing = asyncio.Event()
    released = asyncio.Event()
    real_write = EspClient.write_gatt_char

    async def write(client: EspClient, char: Any, data: bytes, response: bool) -> None:
        if started_during_the_update and not released.is_set():
            writing.set()
            await released.wait()
        await real_write(client, char, data, response)

    with esp_backend(proxy), patch.object(EspClient, "write_gatt_char", write):
        validating = asyncio.create_task(push_lock.validate())
        if started_during_the_update:
            await asyncio.wait_for(writing.wait(), 1)
            await _start(push_lock)
            released.set()
        await validating

    assert proxy.log == ["connect"]
    assert push_lock.is_connected
    assert (push_lock._disconnect_timer is not None) is timer_armed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "always_connected", [False, True], ids=["demand-connection", "always-connected"]
)
@pytest.mark.parametrize(
    "event",
    [
        lambda push_lock: push_lock._state_callback([LockStatus.LOCKED]),
        lambda push_lock: push_lock._complete_operation(time.monotonic()),
    ],
    ids=["status push", "command finished"],
)
async def test_a_stopped_lock_arms_no_disconnect_timer(
    always_connected: bool, event: Callable[[PushLock], None]
) -> None:
    """A status push or a finished command after a stop arms no disconnect timer."""
    push_lock = _named_push_lock("AA:BB:CC:DD:EF:5A", always_connected=always_connected)
    await _start(push_lock)
    push_lock._cancel()

    event(push_lock)

    assert push_lock._disconnect_timer is None
    await asyncio.gather(*push_lock._background_tasks)


# ---------------------------------------------------------------------------
# Leases
# ---------------------------------------------------------------------------

# A command the library has no call for, its acknowledgment, and its reply.
_LEASE_COMMAND = bytes.fromhex("ee42" + "00" * 14 + "0200")
_LEASE_ACK = with_checksum("aa42" + "00" * 14 + "0200")
_LEASE_REPLY = with_checksum("bb42" + "00" * 14 + "0000")
# _LEASE_REPLY with its checksum byte changed, so the frame fails its checksum.
_CORRUPT_LEASE_REPLY = (
    _LEASE_REPLY[:0x03] + bytes([_LEASE_REPLY[0x03] ^ 0x01]) + _LEASE_REPLY[0x04:]
)
# A DOOR_ONLY status push with the door open.
_DOOR_OPEN_PUSH = with_checksum("bb0200002e00000003000000000000000000")


_REPLY = response_matcher(0x42)


def _unknown_state_levels(caplog: pytest.LogCaptureFixture) -> list[int]:
    """Return the level of each unknown-state line logged for _LEASE_REPLY."""
    return [
        r.levelno
        for r in caplog.records
        if r.getMessage() == f"Test Lock: Unknown state: {_LEASE_REPLY.hex()}"
    ]


class _RefusedError(Exception):
    """An error of the holder's own."""


def _leasing_lock(
    address: str, *, always_connected: bool = False, **kwargs: Any
) -> tuple[PushLock, Lock, Session, MagicMock]:
    """A running PushLock connected to a real Lock and Session over a mock client.

    The Session shares the Lock's write lock and disconnect futures, as one that
    Lock.connect builds does, and its frames are not encrypted.
    """
    push_lock = _named_push_lock(address, always_connected=always_connected, **kwargs)
    push_lock._running = True
    push_lock._ble_device = MagicMock(address=push_lock.address)
    lock = push_lock._get_lock_instance()
    client = MagicMock(
        is_connected=True, disconnect=AsyncMock(), write_gatt_char=AsyncMock()
    )
    session = Session(
        client,
        push_lock.name,
        lock._lock,
        lock._disconnected_futures,
        lock._failed_write_disconnects,
        lock._internal_state_callback,
    )
    session.cipher_encrypt = MagicMock(update=bytes)
    lock.client = client
    lock.session = session
    lock.secure_session = MagicMock()
    push_lock._client = lock
    return push_lock, lock, session, client


def _idle_link(lock: MagicMock) -> MagicMock:
    """Give a mock link a session whose latest frame was just written."""
    lock.session.time_since_last_write.return_value = 0.0
    return lock


def _connected_to(push_lock: PushLock, lock: Lock | MagicMock) -> Any:
    """Patch push_lock's connect to hand back lock."""
    return patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock))


def _writes_answered_by(
    session: Session, *answers: Sequence[bytes]
) -> Callable[..., None]:
    """Build a write whose nth call delivers the nth group of answers."""
    groups = iter(answers)

    def _write(*_: object) -> None:
        for frame in next(groups):
            session._notify(0, bytearray(frame))

    return _write


async def _taken_back(lease: Awaitable[Any]) -> str:
    """Assert that lease raises TimeoutError within a second; return its message."""
    task = asyncio.ensure_future(lease)
    done, _ = await asyncio.wait({task}, timeout=1.0)
    task.cancel()
    assert task in done
    with pytest.raises(TimeoutError) as raised:
        task.result()
    return str(raised.value)


# The message of a lease taken back by its watchdog, and by its longest time.
_WATCHDOG_TAKE_BACK = (
    "Test Lock: the lease test_lease was taken back after {} seconds with no exchange"
)
_LONGEST_TIME_TAKE_BACK = (
    "Test Lock: the lease test_lease was taken back at its longest time, {} seconds"
)


async def _idle_forever(_leased: LeasedLock) -> None:
    """Hold the lease with no exchange."""
    await asyncio.Event().wait()


def _held_until(
    entered: asyncio.Event, release: asyncio.Event, value: str = "done"
) -> Callable[[LeasedLock], Awaitable[str]]:
    """An operation that sets entered, then holds the lease until release is set."""

    async def operation(_leased: LeasedLock) -> str:
        entered.set()
        await release.wait()
        return value

    return operation


@pytest.mark.asyncio
async def test_a_lease_entered_while_a_command_runs_waits_then_connects() -> None:
    """Row 3. A lease waits for a command to end, then connects; its watchdog waits."""
    push_lock, lock = _keycode_push_lock()
    running, release = asyncio.Event(), asyncio.Event()
    events: list[str] = []

    async def slow_get_keycode(_slot: int) -> str:
        running.set()
        await release.wait()
        return "135790"

    async def connect() -> MagicMock:
        events.append("connect")
        return lock

    async def operation(_leased: LeasedLock) -> str:
        events.append("operation")
        return "leased"

    lock.get_keycode = AsyncMock(side_effect=slow_get_keycode)
    with patch.object(push_lock, "_ensure_connected", AsyncMock(side_effect=connect)):
        command = asyncio.create_task(push_lock.get_keycode(1))
        await asyncio.wait_for(running.wait(), 1)
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", operation, watchdog=0.01)
        )
        await asyncio.sleep(0.05)
        assert events == ["connect"]
        release.set()
        assert await asyncio.wait_for(lease, 1) == "leased"
        await asyncio.wait_for(command, 1)

    assert events == ["connect", "connect", "operation"]


@pytest.mark.asyncio
async def test_a_lease_on_a_lock_that_is_not_running_raises_not_running() -> None:
    """Row 4. A lease on a stopped PushLock calls nothing and connects nothing."""
    push_lock, _ = _keycode_push_lock()
    push_lock._running = False
    operation = AsyncMock()

    with (
        patch.object(
            push_lock, "_ensure_connected", new_callable=AsyncMock
        ) as ensure_connected,
        pytest.raises(
            NotRunningError, match="test_lease not possible because not running"
        ),
    ):
        await push_lock.lease_lock("test_lease", operation)

    ensure_connected.assert_not_awaited()
    operation.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [BleakError("Device disconnected"), AuthError("wrong key")],
    ids=["lost-link", "auth-error"],
)
async def test_a_lease_that_cannot_connect_raises_disconnected_after_every_attempt(
    error: Exception,
) -> None:
    """Row 5. Entry's connect has a command's attempts, then DisconnectedError."""
    push_lock = _named_push_lock("aa:bb:cc:dd:ee:c5", always_connected=False)
    push_lock._running = True
    operation = AsyncMock()
    ensure_connected = AsyncMock(side_effect=error)

    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        patch("yalexs_ble.push.asyncio.sleep", AsyncMock()),
        pytest.raises(DisconnectedError),
    ):
        await push_lock.lease_lock("test_lease", operation)

    _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)
    assert ensure_connected.await_count == DEFAULT_ATTEMPTS
    operation.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"watchdog": 0}, "watchdog must be above zero, got 0"),
        ({"watchdog": -1.0}, "watchdog must be above zero, got -1.0"),
        ({"watchdog": math.nan}, "watchdog must be above zero, got nan"),
        ({"max_time": 0}, "max_time must be above zero, got 0"),
        ({"max_time": math.nan}, "max_time must be above zero, got nan"),
    ],
    ids=[
        "watchdog-zero",
        "watchdog-negative",
        "watchdog-nan",
        "max-time-zero",
        "max-time-nan",
    ],
)
async def test_a_lease_with_a_limit_not_above_zero_raises_value_error(
    kwargs: dict[str, float], message: str
) -> None:
    """Row 6. A watchdog or max_time not above zero is refused before anything."""
    push_lock, _ = _keycode_push_lock()
    operation = AsyncMock()

    with (
        patch.object(
            push_lock, "_ensure_connected", new_callable=AsyncMock
        ) as ensure_connected,
        pytest.raises(ValueError, match=message),
    ):
        await push_lock.lease_lock("test_lease", operation, **kwargs)

    ensure_connected.assert_not_awaited()
    operation.assert_not_called()


@pytest.mark.asyncio
async def test_an_update_due_during_a_lease_runs_after_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 7. An update due during a lease re-arms with a debug line until it ends."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:c7")
    lock = _idle_link(MagicMock(is_connected=True))
    push_lock._client = lock
    entered, release = asyncio.Event(), asyncio.Event()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
        patch("yalexs_ble.push.OPERATION_IN_PROGRESS_DEFER_SECONDS", 0.01),
        patch.object(
            push_lock, "_execute_deferred_update", new_callable=AsyncMock
        ) as update,
    ):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", _held_until(entered, release))
        )
        await asyncio.wait_for(entered.wait(), 1)
        await push_lock.update()
        await asyncio.sleep(0.05)
        update.assert_not_awaited()
        release.set()
        await asyncio.wait_for(lease, 1)
        await asyncio.sleep(0.05)

    update.assert_awaited_once()
    deferrals = [
        r
        for r in caplog.records
        if r.getMessage()
        == "Test Lock: Rescheduling update until the operation lock is released"
    ]
    assert len(deferrals) >= 2
    assert {r.levelno for r in deferrals} == {logging.DEBUG}


async def _a_command(push_lock: PushLock, lock: MagicMock) -> AsyncMock:
    await push_lock.get_keycode(1)
    return cast(AsyncMock, lock.get_keycode)


async def _another_lease(push_lock: PushLock, _lock: MagicMock) -> AsyncMock:
    operation = AsyncMock(return_value="second")
    await push_lock.lease_lock("second_lease", operation)
    return operation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second", [_a_command, _another_lease], ids=["command", "another-lease"]
)
async def test_a_command_or_lease_called_during_a_lease_runs_after_it(
    second: Callable[[PushLock, MagicMock], Coroutine[Any, Any, AsyncMock]],
) -> None:
    """Row 8. A command or a second lease waits for the lease to end."""
    push_lock, lock = _keycode_push_lock()
    entered, release = asyncio.Event(), asyncio.Event()

    with _connected_to(push_lock, lock):
        first = asyncio.create_task(
            push_lock.lease_lock("test_lease", _held_until(entered, release))
        )
        await asyncio.wait_for(entered.wait(), 1)
        waiting = asyncio.create_task(second(push_lock, lock))
        await asyncio.sleep(0.02)
        assert not waiting.done()
        release.set()
        assert await asyncio.wait_for(first, 1) == "done"
        ran = await asyncio.wait_for(waiting, 1)

    ran.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_idle_disconnect_keeps_the_link_during_a_lease(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 9. The idle disconnect re-arms while a lease runs."""
    push_lock = _named_push_lock(
        "aa:bb:cc:dd:ee:c9", always_connected=False, idle_disconnect_delay=0.01
    )
    push_lock._running = True
    lock = _idle_link(MagicMock(disconnect=AsyncMock()))
    push_lock._client = lock
    entered, release = asyncio.Event(), asyncio.Event()

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
    ):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", _held_until(entered, release))
        )
        await asyncio.wait_for(entered.wait(), 1)
        push_lock._reset_disconnect_timer()
        await asyncio.sleep(0.05)
        lock.disconnect.assert_not_awaited()
        release.set()
        await asyncio.wait_for(lease, 1)

    assert "Test Lock: Disconnect timer reset due to operation lock" in caplog.text


async def _pushed_into_an_open_wait(
    leased: LeasedLock, session: Session, client: MagicMock
) -> bytes:
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_DOOR_OPEN_PUSH, _LEASE_REPLY])
    )
    reply, _ = await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
    return reply


async def _pushed_between_exchanges(
    leased: LeasedLock, session: Session, client: MagicMock
) -> bytes:
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_LEASE_REPLY])
    )
    session._notify(0, bytearray(_DOOR_OPEN_PUSH))
    reply, _ = await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "push",
    [_pushed_into_an_open_wait, _pushed_between_exchanges],
    ids=["inside-an-open-wait", "between-exchanges"],
)
async def test_a_state_frame_pushed_during_a_lease_is_published_and_answers_nothing(
    push: Callable[[LeasedLock, Session, MagicMock], Awaitable[bytes]],
) -> None:
    """Row 11. A pushed state frame is published and answers no exchange."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:cb")

    async def operation(leased: LeasedLock) -> tuple[bytes, DoorStatus]:
        reply = await push(leased, session, client)
        return reply, push_lock.door_status

    with _connected_to(push_lock, lock):
        result = await push_lock.lease_lock("test_lease", operation)

    assert result == (_LEASE_REPLY, DoorStatus.OPENED)


@pytest.mark.asyncio
async def test_a_frame_the_library_does_not_parse_is_logged_at_debug_during_a_lease(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 50. Its unknown-state line is DEBUG during a lease and INFO outside one."""
    push_lock, lock, session, _client = _leasing_lock("aa:bb:cc:dd:ee:f3")

    async def operation(_leased: LeasedLock) -> list[int]:
        session._notify(0, bytearray(_LEASE_REPLY))
        return _unknown_state_levels(caplog)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.lock"),
        _connected_to(push_lock, lock),
    ):
        during = await asyncio.wait_for(
            push_lock.lease_lock("test_lease", operation), 1
        )
        caplog.clear()
        session._notify(0, bytearray(_LEASE_REPLY))

    assert during == [logging.DEBUG]
    assert _unknown_state_levels(caplog) == [logging.INFO]


@pytest.mark.asyncio
async def test_a_lease_that_waited_behind_a_taken_back_lease_logs_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 50. The next lease logs at DEBUG after the taken-back operation ends."""
    push_lock, lock, session, _client = _leasing_lock("aa:bb:cc:dd:ee:f4")
    holders: list[asyncio.Future[Any]] = []
    started = asyncio.Event()

    async def taken_back(_leased: LeasedLock) -> None:
        holder = asyncio.current_task()
        assert holder is not None
        holders.append(holder)
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.wait_for(started.wait(), 1)

    async def waited(_leased: LeasedLock) -> list[int]:
        started.set()
        await asyncio.wait(holders)
        session._notify(0, bytearray(_LEASE_REPLY))
        return _unknown_state_levels(caplog)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.lock"),
        _connected_to(push_lock, lock),
    ):
        first = asyncio.create_task(
            push_lock.lease_lock("test_lease", taken_back, watchdog=0.02)
        )
        second = asyncio.create_task(push_lock.lease_lock("waiting_lease", waited))
        await _taken_back(first)
        levels = await asyncio.wait_for(second, 1)

    assert levels == [logging.DEBUG]


@pytest.mark.asyncio
async def test_a_link_lost_between_exchanges_reconnects_only_after_the_lease() -> None:
    """Row 15. The next exchange raises, and the reconnect waits for the lease."""
    push_lock, lock, session, client = _leasing_lock(
        "aa:bb:cc:dd:ee:cf", always_connected=True
    )
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_LEASE_REPLY])
    )
    ensure_connected = AsyncMock(return_value=lock)

    async def operation(_leased: LeasedLock) -> int:
        await _leased.exchange(_LEASE_COMMAND, reply=_REPLY)
        client.is_connected = False
        lock.disconnected()
        await asyncio.sleep(0.05)
        with pytest.raises(DisconnectedError):
            await _leased.exchange(_LEASE_COMMAND, reply=_REPLY)
        return update.await_count

    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch("yalexs_ble.push.OPERATION_IN_PROGRESS_DEFER_SECONDS", 0.01),
        patch.object(
            push_lock, "_execute_deferred_update", new_callable=AsyncMock
        ) as update,
    ):
        assert await push_lock.lease_lock("test_lease", operation) == 0
        await asyncio.sleep(0.05)

    update.assert_awaited_once()
    ensure_connected.assert_awaited_once()
    assert client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
async def test_an_exchange_returns_the_first_frame_its_reply_accepts() -> None:
    """Row 16. One write; the frame reply accepts is returned with its times."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:d0")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_LEASE_ACK, _LEASE_REPLY])
    )

    async def operation(leased: LeasedLock) -> tuple[bytes, ExchangeTimes]:
        return await leased.exchange(_LEASE_COMMAND, reply=_REPLY)

    with _connected_to(push_lock, lock):
        reply, times = await push_lock.lease_lock("test_lease", operation)

    assert reply == _LEASE_REPLY
    assert times.request_written <= times.reply_received
    assert client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "timeout", "message"),
    [
        (_LEASE_COMMAND[:17], 10.0, "a command is 18 bytes, got 17"),
        (_LEASE_COMMAND + b"\x00", 10.0, "a command is 18 bytes, got 19"),
        (_LEASE_COMMAND, 0, "timeout must be above zero, got 0"),
        (_LEASE_COMMAND, -1.0, "timeout must be above zero, got -1.0"),
        (_LEASE_COMMAND, math.nan, "timeout must be above zero, got nan"),
    ],
    ids=["17-bytes", "19-bytes", "timeout-zero", "timeout-negative", "timeout-nan"],
)
async def test_an_exchange_of_a_bad_command_or_timeout_raises_and_writes_nothing(
    command: bytes, timeout: float, message: str
) -> None:
    """Row 17. A command not 18 bytes, or a timeout not above zero, is refused."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:d1")

    async def operation(leased: LeasedLock) -> None:
        with pytest.raises(ValueError, match=message):
            await leased.exchange(command, reply=_REPLY, timeout=timeout)

    with _connected_to(push_lock, lock):
        await push_lock.lease_lock("test_lease", operation)

    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_unanswered_exchange_raises_timeout_and_the_lease_goes_on() -> None:
    """Row 18. The link stays up, nothing is written again, and the lease goes on."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:d2")
    client.write_gatt_char = AsyncMock(
        side_effect=_writes_answered_by(session, [], [_LEASE_REPLY])
    )

    async def operation(leased: LeasedLock) -> bytes:
        with pytest.raises(TimeoutError):
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.02)
        reply, _ = await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
        return reply

    with _connected_to(push_lock, lock):
        assert await push_lock.lease_lock("test_lease", operation) == _LEASE_REPLY

    assert client.write_gatt_char.await_count == 2
    client.disconnect.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_watchdog_counts_from_an_unanswered_exchange() -> None:
    """Row 18. After an exchange times out, the watchdog counts again."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ee:d3")

    async def operation(leased: LeasedLock) -> None:
        with pytest.raises(TimeoutError):
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.05)
        await asyncio.Event().wait()

    with _connected_to(push_lock, lock):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", operation, watchdog=0.02)
        )

    assert message == _WATCHDOG_TAKE_BACK.format(0.02)


@pytest.mark.asyncio
async def test_the_watchdog_counts_from_the_end_of_the_latest_exchange() -> None:
    """The watchdog timer an earlier exchange armed does not take the lease back."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:f7")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_LEASE_REPLY])
    )
    loop = asyncio.get_running_loop()
    real_time = loop.time

    async def operation(leased: LeasedLock) -> str:
        await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
        # The second exchange ends half a watchdog later by the loop's clock.
        with patch.object(loop, "time", lambda: real_time() + 0.5):
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
        await _yield_to_a_turn_with_timers_due_within(1.0)
        await asyncio.sleep(0)
        return "kept"

    with _connected_to(push_lock, lock):
        lease = push_lock.lease_lock("test_lease", operation, watchdog=1.0)
        assert await lease == "kept"


@pytest.mark.asyncio
async def test_an_unanswered_exchange_let_through_ends_the_lease_with_the_link_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 18. lease_lock() raises TimeoutError as an unanswered command does."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:d4")

    async def operation(leased: LeasedLock) -> None:
        await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.02)

    with (
        _connected_to(push_lock, lock),
        pytest.raises(TimeoutError, match=r"lock did not answer test_lease$"),
    ):
        await push_lock.lease_lock("test_lease", operation)

    assert client.write_gatt_char.await_count == 1
    client.disconnect.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resend", "writes"), [(True, 3), (False, 1)], ids=["resend", "no-resend"]
)
async def test_an_invalid_reply_is_written_again_only_with_resend(
    resend: bool, writes: int
) -> None:
    """Row 20. Three writes with resend, one without, then ResponseError."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:d5")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_CORRUPT_LEASE_REPLY])
    )

    async def operation(leased: LeasedLock) -> None:
        with pytest.raises(ResponseError):
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY, resend=resend)

    with _connected_to(push_lock, lock):
        await push_lock.lease_lock("test_lease", operation)

    assert client.write_gatt_char.await_count == writes


def _write_fails(_session: Session, client: MagicMock, _lock: Lock) -> None:
    client.write_gatt_char = AsyncMock(side_effect=BleakError("write failed"))


def _link_lost_in_the_wait(session: Session, client: MagicMock, lock: Lock) -> None:
    def lose_the_link(*_: object) -> None:
        client.is_connected = False
        lock.disconnected()

    client.write_gatt_char = AsyncMock(side_effect=lose_the_link)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("loss", "first_error"),
    [(_write_fails, BleakError), (_link_lost_in_the_wait, DisconnectedError)],
    ids=["write-fails", "link-lost-in-the-wait"],
)
async def test_a_lost_link_fails_this_and_every_later_exchange_of_the_lease(
    loss: Callable[[Session, MagicMock, Lock], None], first_error: type[Exception]
) -> None:
    """Row 21. Nothing reconnects and nothing is written again in the lease."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:d6")
    loss(session, client, lock)
    ensure_connected = AsyncMock(return_value=lock)
    raised: list[type[Exception]] = []

    async def operation(leased: LeasedLock) -> None:
        for _ in range(2):
            try:
                await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
            except (BleakError, DisconnectedError) as err:
                raised.append(type(err))

    with patch.object(push_lock, "_ensure_connected", ensure_connected):
        await push_lock.lease_lock("test_lease", operation)
    await asyncio.sleep(0)

    assert raised == [first_error, DisconnectedError]
    assert client.write_gatt_char.await_count == 1
    ensure_connected.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_reply_that_reports_an_error_is_returned_as_it_is() -> None:
    """Row 22. The error byte is the caller's to read."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:d7")
    refused = with_checksum("bb42" + "00" * 13 + "1f" + "0000")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [refused])
    )

    async def operation(leased: LeasedLock) -> bytes:
        reply, _ = await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
        return reply

    with _connected_to(push_lock, lock):
        assert await push_lock.lease_lock("test_lease", operation) == refused


@pytest.mark.asyncio
async def test_a_reply_matcher_that_raises_ends_its_exchange_with_the_error() -> None:
    """Row 23. The frame is published, and later frames are handled as usual."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:d8")
    client.write_gatt_char = AsyncMock(
        side_effect=_writes_answered_by(session, [_DOOR_OPEN_PUSH], [_LEASE_REPLY])
    )

    def raising(_frame: bytes) -> bool:
        raise _RefusedError("the matcher failed")

    async def operation(leased: LeasedLock) -> tuple[DoorStatus, bytes]:
        with pytest.raises(_RefusedError, match="the matcher failed"):
            await leased.exchange(_LEASE_COMMAND, reply=raising)
        door = push_lock.door_status
        reply, _ = await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
        return door, reply

    with _connected_to(push_lock, lock):
        result = await push_lock.lease_lock("test_lease", operation)

    assert result == (DoorStatus.OPENED, _LEASE_REPLY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ResponseError("the holder refuses this reply"),
        BleakError("Device disconnected"),
        _RefusedError("the matcher failed"),
    ],
    ids=["response-error", "bleak-error-naming-a-disconnect", "error-of-another-type"],
)
async def test_the_error_a_reply_matcher_raises_is_raised_unchanged_after_one_write(
    error: Exception,
) -> None:
    """The exchange raises the matcher's own error object, and writes nothing again."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:f8")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_LEASE_REPLY])
    )

    def raising(_frame: bytes) -> bool:
        raise error

    async def operation(leased: LeasedLock) -> BaseException:
        with pytest.raises(type(error)) as raised:
            await leased.exchange(_LEASE_COMMAND, reply=raising)
        return raised.value

    with _connected_to(push_lock, lock):
        assert await push_lock.lease_lock("test_lease", operation) is error

    assert client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
async def test_a_second_exchange_runs_after_the_first_with_no_watchdog_between() -> (
    None
):
    """Row 24. Two exchanges started together run one after the other."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:d9")
    events: list[str] = []
    delays = iter([0.01, 0.1])

    def answer() -> None:
        events.append("reply")
        session._notify(0, bytearray(_LEASE_REPLY))

    def write(*_: object) -> None:
        events.append("write")
        asyncio.get_running_loop().call_later(next(delays), answer)

    client.write_gatt_char = AsyncMock(side_effect=write)

    async def operation(leased: LeasedLock) -> None:
        await asyncio.gather(
            leased.exchange(_LEASE_COMMAND, reply=_REPLY),
            leased.exchange(_LEASE_COMMAND, reply=_REPLY),
        )

    with _connected_to(push_lock, lock):
        await push_lock.lease_lock("test_lease", operation, watchdog=0.05)

    assert events == ["write", "reply", "write", "reply"]


@pytest.mark.asyncio
async def test_an_exchange_after_its_lease_ended_raises_and_writes_nothing() -> None:
    """Row 25. LeaseEndedError, and the call writes nothing."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:da")
    kept: list[LeasedLock] = []

    async def operation(leased: LeasedLock) -> None:
        kept.append(leased)

    with _connected_to(push_lock, lock):
        await push_lock.lease_lock("test_lease", operation)

    with pytest.raises(
        LeaseEndedError,
        match="the lease test_lease has ended, and this exchange wrote nothing",
    ) as raised:
        await kept[0].exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.05)

    assert isinstance(raised.value, YaleXSBLEError)
    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_lease_idle_for_its_watchdog_is_taken_back_before_its_cleanup(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 26. The waiting command runs while the cancelled holder still cleans up."""
    push_lock, lock = _keycode_push_lock()
    cleaning, cleaned = asyncio.Event(), asyncio.Event()

    async def operation(_leased: LeasedLock) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await asyncio.wait_for(cleaned.wait(), 1)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
    ):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", operation, watchdog=0.02)
        )
        waiting = asyncio.create_task(push_lock.get_keycode(1))
        message = await _taken_back(lease)
        assert await asyncio.wait_for(waiting, 1) == "135790"
        assert cleaning.is_set()
        cleaned.set()

    assert message == _WATCHDOG_TAKE_BACK.format(0.02)
    assert _failure_lines(caplog) == [
        (logging.DEBUG, f"Test Lock: test_lease failed: TimeoutError: {message}")
    ]


@pytest.mark.asyncio
async def test_an_exchange_in_the_cleanup_of_a_taken_back_lease_raises() -> None:
    """Row 27. The cleanup's exchange raises LeaseEndedError and writes nothing."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:dc")
    raised: list[Exception] = []
    cleaned = asyncio.Event()

    async def operation(leased: LeasedLock) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            try:
                await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.05)
            except LeaseEndedError as err:
                raised.append(err)
            finally:
                cleaned.set()

    with _connected_to(push_lock, lock):
        await _taken_back(push_lock.lease_lock("test_lease", operation, watchdog=0.02))
    await asyncio.wait_for(cleaned.wait(), 1)

    assert len(raised) == 1
    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_new_lease_from_the_cleanup_waits_behind_a_waiting_command() -> None:
    """Row 27. A lease the cleanup takes runs after what was waiting."""
    push_lock, lock = _keycode_push_lock()
    order: list[str] = []
    cleaned = asyncio.Event()

    async def get_keycode(_slot: int) -> str:
        order.append("command")
        return "135790"

    async def cleanup(_leased: LeasedLock) -> None:
        order.append("cleanup lease")

    async def operation(_leased: LeasedLock) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await push_lock.lease_lock("cleanup_lease", cleanup)
            cleaned.set()

    lock.get_keycode = AsyncMock(side_effect=get_keycode)
    with _connected_to(push_lock, lock):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", operation, watchdog=0.02)
        )
        waiting = asyncio.create_task(push_lock.get_keycode(1))
        await _taken_back(lease)
        await asyncio.wait_for(waiting, 1)
        await asyncio.wait_for(cleaned.wait(), 1)

    assert order == ["command", "cleanup lease"]


@pytest.mark.asyncio
async def test_a_command_called_inside_its_own_lease_lets_the_watchdog_lapse() -> None:
    """Row 28. The command waits for the lease, and the watchdog takes it back."""
    push_lock, lock = _keycode_push_lock()

    async def operation(_leased: LeasedLock) -> str | None:
        return await push_lock.get_keycode(1)

    with _connected_to(push_lock, lock):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", operation, watchdog=0.02)
        )

    assert message == _WATCHDOG_TAKE_BACK.format(0.02)
    await asyncio.sleep(0)

    lock.get_keycode.assert_not_awaited()


def _idle_timed_push_lock(address: str) -> tuple[PushLock, MagicMock]:
    """A running PushLock on a mock link that the idle disconnect closes at once."""
    push_lock = _named_push_lock(
        address, always_connected=False, idle_disconnect_delay=0.01
    )
    push_lock._running = True
    lock = _idle_link(MagicMock(disconnect=AsyncMock()))
    push_lock._client = lock
    return push_lock, lock


@pytest.mark.asyncio
async def test_a_lease_that_ends_by_an_error_records_no_answer() -> None:
    """Row 29. No auth success is published and the idle disconnect is not re-armed."""
    push_lock, lock = _idle_timed_push_lock("aa:bb:cc:dd:ee:dd")
    operation = AsyncMock(side_effect=_RefusedError("refused"))

    with _connected_to(push_lock, lock), pytest.raises(_RefusedError):
        await push_lock.lease_lock("test_lease", operation)
    await asyncio.sleep(0.05)

    assert push_lock.auth is None
    lock.disconnect.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_stop_during_an_exchange_lets_the_shutdown_write_follow_it() -> None:
    """Row 30. The take-back ends the exchange's wait, so the shutdown is written."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:df")
    written: list[str] = []

    async def shutdown(_command: bytearray, name: str) -> bytes:
        async with lock._lock:
            written.append(name)
        return bytes([0x8B]) + bytes(17)

    lock.is_secure = True
    lock.secure_session = MagicMock(
        build_command=MagicMock(return_value=bytearray(18)),
        execute=AsyncMock(side_effect=shutdown),
        stop_notify=AsyncMock(),
    )

    written_once = asyncio.Event()
    client.write_gatt_char = AsyncMock(side_effect=lambda *_: written_once.set())

    async def operation(leased: LeasedLock) -> None:
        await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0)

    with _connected_to(push_lock, lock):
        lease = asyncio.create_task(push_lock.lease_lock("test_lease", operation))
        await asyncio.wait_for(written_once.wait(), 1)
        push_lock._cancel()
        with pytest.raises(ResultUnknownError, match="stopped during test_lease"):
            await asyncio.wait_for(lease, 1)
    await asyncio.wait(_PENDING_TEARDOWNS.pending(push_lock.address), timeout=1.0)

    assert written == ["shutdown"]
    client.disconnect.assert_awaited_once()


async def _in_an_exchange(leased: LeasedLock) -> None:
    await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0)


async def _in_a_loop_of_answered_exchanges(leased: LeasedLock) -> None:
    while True:
        await leased.exchange(_LEASE_COMMAND, reply=_REPLY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    [_in_an_exchange, _idle_forever, _in_a_loop_of_answered_exchanges],
    ids=["during-an-exchange", "between-exchanges", "in-a-loop-of-answered-exchanges"],
)
async def test_a_lease_at_its_longest_time_is_taken_back(
    operation: Callable[[LeasedLock], Awaitable[None]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 32. max_time takes the lease back whatever the holder is doing."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:e1")
    if operation is _in_a_loop_of_answered_exchanges:
        client.write_gatt_char = AsyncMock(
            side_effect=_write_returning_first(session, [_LEASE_REPLY])
        )

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
    ):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", operation, watchdog=10.0, max_time=0.05)
        )

    assert message == _LONGEST_TIME_TAKE_BACK.format(0.05)
    assert _failure_lines(caplog) == [
        (logging.DEBUG, f"Test Lock: test_lease failed: TimeoutError: {message}")
    ]


@pytest.mark.asyncio
async def test_an_exchange_open_at_the_longest_time_answers_no_later_frame(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 32. The open exchange's wait is closed, so a later reply answers nothing."""
    push_lock, lock, session, _client = _leasing_lock("aa:bb:cc:dd:ee:e2")

    with _connected_to(push_lock, lock):
        await _taken_back(
            push_lock.lease_lock(
                "test_lease", _in_an_exchange, watchdog=10.0, max_time=0.05
            )
        )
    await asyncio.sleep(0)
    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.session"):
        session._notify(0, bytearray(_LEASE_REPLY))

    assert (
        f"Test Lock: Receiving response via notify: {_LEASE_REPLY.hex()} "
        "(waiting=False)"
    ) in caplog.messages


@pytest.mark.asyncio
async def test_an_exchange_cancelled_at_the_longest_time_arms_no_watchdog(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 32. The cancelled exchange arms no watchdog to take the lease back again."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ee:f5")
    loop = asyncio.get_running_loop()
    contexts: list[dict[str, Any]] = []

    def handler(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        contexts.append(context)
        loop.default_exception_handler(context)

    loop.set_exception_handler(handler)
    try:
        with caplog.at_level(logging.ERROR), _connected_to(push_lock, lock):
            await _taken_back(
                push_lock.lease_lock(
                    "test_lease", _in_an_exchange, watchdog=0.05, max_time=0.02
                )
            )
            await asyncio.sleep(0.1)
    finally:
        loop.set_exception_handler(None)

    assert contexts == []
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("earlier_failures", "raised", "auth"),
    [
        (0, DisconnectedError, None),
        (AUTH_FAILURE_TO_START_REAUTH - 1, AuthError, AuthState(successful=False)),
    ],
    ids=["below-the-threshold", "at-the-threshold"],
)
async def test_an_auth_error_a_lease_lets_through_is_counted_and_not_run_again(
    earlier_failures: int, raised: type[Exception], auth: AuthState | None
) -> None:
    """Row 33. Below the threshold DisconnectedError; at it, AuthError and the state."""
    push_lock, lock = _keycode_push_lock()
    for _ in range(earlier_failures):
        _AUTH_FAILURE_HISTORY.auth_failed(push_lock.address)
    operation = AsyncMock(side_effect=AuthError("wrong key"))

    try:
        with _connected_to(push_lock, lock), pytest.raises(raised):
            await push_lock.lease_lock("test_lease", operation)
    finally:
        _AUTH_FAILURE_HISTORY.auth_success(push_lock.address)

    operation.assert_awaited_once()
    assert push_lock.auth == auth


@pytest.mark.asyncio
async def test_a_jam_pushed_during_a_lease_shows_at_once_and_is_polled_after() -> None:
    """Row 34. The jam is published; the poll at the hold's end waits for the lease."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:e4")
    lock = _idle_link(MagicMock(is_connected=True))
    push_lock._client = lock
    entered, release = asyncio.Event(), asyncio.Event()

    with (
        _connected_to(push_lock, lock),
        patch("yalexs_ble.push.JAMMED_HOLD_TIME", 0.01),
        patch("yalexs_ble.push.OPERATION_IN_PROGRESS_DEFER_SECONDS", 0.01),
        patch.object(
            push_lock, "_execute_deferred_update", new_callable=AsyncMock
        ) as update,
    ):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", _held_until(entered, release))
        )
        await asyncio.wait_for(entered.wait(), 1)
        push_lock._state_callback([LockStatus.JAMMED])
        assert push_lock.lock_status is LockStatus.JAMMED
        await asyncio.sleep(0.05)
        update.assert_not_awaited()
        release.set()
        await asyncio.wait_for(lease, 1)
        await asyncio.sleep(0.05)

    update.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_door_change_during_a_lease_shows_at_once_and_drains_after() -> None:
    """Row 35. The door is published, and the drain's GetLog waits for the lease."""
    push_lock, mock_lock, _received = _activity_push_lock([_GET_LOG_ERROR])
    _idle_link(mock_lock)
    entered, release = asyncio.Event(), asyncio.Event()

    with _connected_to(push_lock, mock_lock):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", _held_until(entered, release))
        )
        await asyncio.wait_for(entered.wait(), 1)
        push_lock._state_callback([DoorStatus.OPENED])
        assert push_lock.door_status is DoorStatus.OPENED
        await asyncio.sleep(0.02)
        mock_lock.get_log.assert_not_awaited()
        release.set()
        await asyncio.wait_for(lease, 1)
        await _drained(push_lock)

    mock_lock.get_log.assert_awaited()


@pytest.mark.asyncio
async def test_lock_statuses_pushed_during_a_lease_are_shown_in_order() -> None:
    """Row 36. A transitional and a settled status are both published, in order."""
    push_lock = _operational_push_lock("aa:bb:cc:dd:ee:e6")
    push_lock._lock_state = _known_state(LockStatus.LOCKED)
    emissions: list[LockStatus] = []
    push_lock.register_callback(lambda ls, li, ci: emissions.append(ls.lock))
    lock = _idle_link(MagicMock())

    async def operation(_leased: LeasedLock) -> list[LockStatus]:
        push_lock._state_callback([LockStatus.UNLOCKING])
        push_lock._state_callback([LockStatus.UNLOCKED])
        return list(emissions)

    with _connected_to(push_lock, lock):
        shown = await push_lock.lease_lock("test_lease", operation)

    assert shown == [LockStatus.UNLOCKING, LockStatus.UNLOCKED]


@pytest.mark.asyncio
async def test_a_max_time_above_lease_max_time_lasts_lease_max_time() -> None:
    """Row 42. No error, and LEASE_MAX_TIME bounds the lease."""
    push_lock, lock = _keycode_push_lock()

    with (
        patch("yalexs_ble.push.LEASE_MAX_TIME", 0.02),
        _connected_to(push_lock, lock),
    ):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", _idle_forever, max_time=3600.0)
        )

    assert message == _LONGEST_TIME_TAKE_BACK.format(0.02)


@pytest.mark.asyncio
async def test_a_lease_whose_operation_returns_is_recorded_as_an_answered_command() -> (
    None
):
    """Row 43. Its value is returned, auth is published, and the idle count restarts."""
    push_lock, lock = _idle_timed_push_lock("aa:bb:cc:dd:ee:eb")
    operation = AsyncMock(return_value="value")

    with _connected_to(push_lock, lock):
        assert await push_lock.lease_lock("test_lease", operation) == "value"
    await asyncio.sleep(0.05)

    assert push_lock.auth == AuthState(successful=True)
    lock.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_lost_link_a_lease_lets_through_drops_the_link() -> None:
    """Row 44. lease_lock() raises DisconnectedError, and nothing runs again."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:ec")
    client.write_gatt_char = AsyncMock(side_effect=BleakError("Device disconnected"))
    ensure_connected = AsyncMock(return_value=lock)
    calls: list[int] = []

    async def operation(leased: LeasedLock) -> None:
        calls.append(1)
        await leased.exchange(_LEASE_COMMAND, reply=_REPLY)

    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        pytest.raises(DisconnectedError),
    ):
        await push_lock.lease_lock("test_lease", operation)

    assert calls == [1]
    ensure_connected.assert_awaited_once()
    client.disconnect.assert_awaited()
    assert not push_lock.is_connected


@pytest.mark.asyncio
async def test_a_response_error_a_lease_lets_through_drops_the_link() -> None:
    """Row 45. lease_lock() raises the ResponseError, and nothing runs again."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:ed")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_CORRUPT_LEASE_REPLY])
    )
    calls: list[int] = []

    async def operation(leased: LeasedLock) -> None:
        calls.append(1)
        await leased.exchange(_LEASE_COMMAND, reply=_REPLY, resend=False)

    with _connected_to(push_lock, lock), pytest.raises(ResponseError):
        await push_lock.lease_lock("test_lease", operation)

    assert calls == [1]
    assert client.write_gatt_char.await_count == 1
    client.disconnect.assert_awaited_once()
    assert not push_lock.is_connected


@pytest.mark.asyncio
async def test_an_error_of_the_holders_own_is_raised_unchanged_with_the_link_kept() -> (
    None
):
    """Row 46. The same error object reaches the caller, and the link stays up."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:ee")
    error = _RefusedError("the lock refused it")
    operation = AsyncMock(side_effect=error)

    with _connected_to(push_lock, lock), pytest.raises(_RefusedError) as raised:
        await push_lock.lease_lock("test_lease", operation)

    assert raised.value is error
    operation.assert_awaited_once()
    client.disconnect.assert_not_awaited()
    assert push_lock.is_connected


async def _takes_no_leased_lock() -> None:
    """An operation with no parameter for the LeasedLock."""


def _returns_no_awaitable(_leased: LeasedLock) -> str:
    """An operation that is not a coroutine function."""
    return "done"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "message"),
    [
        (_takes_no_leased_lock, "takes 0 positional arguments but 1 was given"),
        (_returns_no_awaitable, "a coroutine or an awaitable is required"),
    ],
    ids=["wrong-signature", "no-awaitable"],
)
async def test_a_lease_whose_operation_cannot_be_called_raises_and_ends_the_lease(
    operation: Any, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The two paths. The TypeError is raised, and the lease ends with the call."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:f6")

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.lock"),
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.01),
        _connected_to(push_lock, lock),
    ):
        with pytest.raises(TypeError, match=message):
            await push_lock.lease_lock("test_lease", operation)
        caplog.clear()
        session._notify(0, bytearray(_LEASE_REPLY))
        await asyncio.sleep(0.05)

    client.write_gatt_char.assert_not_awaited()
    assert _unknown_state_levels(caplog) == [logging.INFO]


@pytest.mark.asyncio
async def test_a_lease_that_ends_by_an_error_is_logged_once_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 47. One debug line names the lease, the error's class and its message."""
    push_lock, lock = _keycode_push_lock()
    operation = AsyncMock(side_effect=_RefusedError("the lock refused it"))

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
        pytest.raises(_RefusedError),
    ):
        await push_lock.lease_lock("test_lease", operation)

    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            "Test Lock: test_lease failed: _RefusedError: the lock refused it",
        )
    ]


@pytest.mark.asyncio
async def test_an_exchange_started_as_its_operation_returns_writes_nothing() -> None:
    """Row 25. A LeasedLock used once its operation has ended raises LeaseEndedError."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:f0")
    late: list[asyncio.Task[tuple[bytes, ExchangeTimes]]] = []

    async def exchange_later(leased: LeasedLock) -> tuple[bytes, ExchangeTimes]:
        await asyncio.sleep(0)
        return await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.05)

    async def operation(leased: LeasedLock) -> None:
        late.append(asyncio.create_task(exchange_later(leased)))

    with _connected_to(push_lock, lock):
        await push_lock.lease_lock("test_lease", operation)
        with pytest.raises(LeaseEndedError):
            await asyncio.wait_for(late[0], 1)

    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_cancelled_caller_cancels_its_lease_and_ends_it() -> None:
    """Point 16. The caller's cancellation reaches operation, and the lease ends."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:f1")
    entered, cleaned = asyncio.Event(), asyncio.Event()
    raised: list[Exception] = []

    async def operation(leased: LeasedLock) -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            try:
                await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.05)
            except LeaseEndedError as err:
                raised.append(err)
            finally:
                cleaned.set()

    with _connected_to(push_lock, lock):
        lease = asyncio.create_task(push_lock.lease_lock("test_lease", operation))
        await asyncio.wait_for(entered.wait(), 1)
        lease.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(lease, 1)
        await asyncio.wait_for(cleaned.wait(), 1)

    assert len(raised) == 1
    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_exchange_in_a_task_run_after_its_operation_writes_nothing() -> None:
    """An exchange in a task that operation did not wait for raises LeaseEndedError."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ee:fa")
    late: list[asyncio.Task[tuple[bytes, ExchangeTimes]]] = []

    async def operation(leased: LeasedLock) -> None:
        late.append(
            asyncio.create_task(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.05)
            )
        )

    with _connected_to(push_lock, lock):
        await push_lock.lease_lock("test_lease", operation)
        with pytest.raises(LeaseEndedError):
            await asyncio.wait_for(late[0], 1)

    client.write_gatt_char.assert_not_awaited()


def _first_write_unanswered(session: Session, client: MagicMock) -> asyncio.Event:
    """Leave the first write unanswered and answer each later one with _LEASE_REPLY.

    Return an event set at the first write.
    """
    written = asyncio.Event()

    def write(*_: object) -> None:
        if written.is_set():
            session._notify(0, bytearray(_LEASE_REPLY))
        written.set()

    client.write_gatt_char = AsyncMock(side_effect=write)
    return written


async def _answered_exchange(leased: LeasedLock) -> bytes:
    """Run one exchange and return its reply."""
    reply, _ = await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
    return reply


def _started_eagerly(coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    """Start coro in a task whose first step runs before this returns."""
    if sys.version_info >= (3, 12):
        return asyncio.Task(coro, loop=asyncio.get_running_loop(), eager_start=True)
    raise NotImplementedError


# Eager tasks are new in Python 3.12.
_EAGER = pytest.mark.skipif(sys.version_info < (3, 12), reason="no eager tasks")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start",
    [asyncio.ensure_future, pytest.param(_started_eagerly, marks=_EAGER)],
    ids=["started-lazily", "started-eagerly"],
)
async def test_an_exchange_open_in_another_task_when_its_operation_returns_is_cancelled(
    start: Callable[[Coroutine[Any, Any, Any]], asyncio.Task[Any]],
) -> None:
    """The task gets CancelledError, so the next lease does not wait for its timeout."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:fb")
    written = _first_write_unanswered(session, client)
    opened: list[asyncio.Task[Any]] = []

    async def operation(leased: LeasedLock) -> str:
        opened.append(start(leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0)))
        await written.wait()
        return "done"

    with _connected_to(push_lock, lock):
        assert await push_lock.lease_lock("test_lease", operation) == "done"
        await asyncio.wait(opened, timeout=1)
        next_lease = push_lock.lease_lock("next_lease", _answered_exchange)
        assert await asyncio.wait_for(next_lease, 1) == _LEASE_REPLY

    assert opened[0].cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_time", "stops", "raised"),
    [(0.05, False, TimeoutError), (10.0, True, ResultUnknownError)],
    ids=["at-the-longest-time", "at-a-stop"],
)
async def test_an_exchange_open_in_another_task_is_cancelled_at_a_take_back(
    max_time: float, stops: bool, raised: type[Exception]
) -> None:
    """An exchange open in another task gets CancelledError when the lease is taken
    back."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:fc")
    written = _first_write_unanswered(session, client)
    opened: list[asyncio.Task[Any]] = []

    async def operation(leased: LeasedLock) -> None:
        opened.append(
            asyncio.create_task(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0)
            )
        )
        await asyncio.Event().wait()

    with _connected_to(push_lock, lock):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", operation, max_time=max_time)
        )
        await asyncio.wait_for(written.wait(), 1)
        if stops:
            push_lock._cancel()
        await asyncio.wait(opened, timeout=1)
        with pytest.raises(raised):
            await asyncio.wait_for(lease, 1)
    if stops:
        await asyncio.wait(_PENDING_TEARDOWNS.pending(push_lock.address), timeout=1.0)

    assert opened[0].cancelled()


@pytest.mark.asyncio
async def test_an_exchange_open_in_another_task_is_cancelled_with_its_caller() -> None:
    """When the caller of lease_lock() is cancelled, an exchange open in another task
    gets CancelledError."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:fd")
    written = _first_write_unanswered(session, client)
    opened: list[asyncio.Task[Any]] = []

    async def operation(leased: LeasedLock) -> None:
        opened.append(
            asyncio.create_task(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0)
            )
        )
        await asyncio.Event().wait()

    with _connected_to(push_lock, lock):
        lease = asyncio.create_task(push_lock.lease_lock("test_lease", operation))
        await asyncio.wait_for(written.wait(), 1)
        lease.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(lease, 1)
        await asyncio.wait(opened, timeout=1)

    assert opened[0].cancelled()


async def _through_gather(task: asyncio.Task[Any]) -> None:
    await asyncio.gather(task)


async def _through_shield(task: asyncio.Task[Any]) -> None:
    await asyncio.shield(task)


async def _directly(task: asyncio.Task[Any]) -> None:
    await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "through",
    [_through_gather, _through_shield, _directly],
    ids=["gather", "shield", "await-the-task"],
)
async def test_an_exchange_operation_awaits_in_a_task_of_its_own_ends_at_a_take_back(
    through: Callable[[asyncio.Task[Any]], Awaitable[None]],
) -> None:
    """The exchange is cancelled with operation, whose cleanup runs to its end."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ee:fe")
    _first_write_unanswered(session, client)
    opened: list[asyncio.Task[Any]] = []
    cleaned = asyncio.Event()

    async def operation(leased: LeasedLock) -> None:
        opened.append(
            asyncio.ensure_future(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0)
            )
        )
        try:
            await through(opened[0])
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    with _connected_to(push_lock, lock):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", operation, watchdog=10.0, max_time=0.05)
        )
        await asyncio.wait(opened, timeout=1)
        await asyncio.wait_for(cleaned.wait(), 1)

    assert message == _LONGEST_TIME_TAKE_BACK.format(0.05)
    assert opened[0].cancelled()


@pytest.mark.asyncio
async def test_a_task_whose_exchange_has_ended_is_not_cancelled_with_the_lease() -> (
    None
):
    """Only a task with an exchange open when the lease ends is cancelled."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ef:03")
    client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [_LEASE_REPLY])
    )
    answered, release = asyncio.Event(), asyncio.Event()
    helpers: list[asyncio.Task[str]] = []

    async def helper(leased: LeasedLock) -> str:
        await _answered_exchange(leased)
        answered.set()
        await release.wait()
        return "helped"

    async def operation(leased: LeasedLock) -> None:
        helpers.append(asyncio.create_task(helper(leased)))
        await answered.wait()

    with _connected_to(push_lock, lock):
        await push_lock.lease_lock("test_lease", operation)
        release.set()
        assert await asyncio.wait_for(helpers[0], 1) == "helped"


@pytest.mark.asyncio
async def test_an_exchange_its_operation_awaits_is_cancelled_once_at_a_take_back() -> (
    None
):
    """The cleanup of operation sees one cancel request on its task."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ef:04")
    requests: list[int] = []
    cleaned = asyncio.Event()

    async def operation(leased: LeasedLock) -> None:
        task = asyncio.current_task()
        assert task is not None
        try:
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0)
        finally:
            requests.append(task.cancelling())
            cleaned.set()

    with _connected_to(push_lock, lock):
        await _taken_back(
            push_lock.lease_lock("test_lease", operation, watchdog=10.0, max_time=0.05)
        )
        await asyncio.wait_for(cleaned.wait(), 1)

    assert requests == [1]


@pytest.mark.asyncio
@_EAGER
async def test_a_stop_in_the_eager_first_step_of_an_operation_cancels_it() -> None:
    """A lease that ended before it had operation's task cancels the task."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ef:01")
    cancelled = asyncio.Event()

    async def operation(_leased: LeasedLock) -> None:
        push_lock._cancel()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    loop = asyncio.get_running_loop()
    if sys.version_info >= (3, 12):
        loop.set_task_factory(asyncio.eager_task_factory)
    try:
        with (
            _connected_to(push_lock, lock),
            pytest.raises(ResultUnknownError, match="stopped during test_lease"),
        ):
            await push_lock.lease_lock("test_lease", operation)
    finally:
        loop.set_task_factory(None)
    await asyncio.wait(_PENDING_TEARDOWNS.pending(push_lock.address), timeout=1.0)

    assert await asyncio.wait_for(cancelled.wait(), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("watchdog", "max_time"),
    [(0.02, 0.06), (0.06, 0.02), (0.02, 0.02)],
    ids=["watchdog-first", "longest-time-first", "together"],
)
async def test_a_lease_is_taken_back_once_whichever_limit_comes_first(
    watchdog: float, max_time: float, caplog: pytest.LogCaptureFixture
) -> None:
    """Row 32. The later limit does nothing once the lease has been taken back."""
    push_lock, lock = _keycode_push_lock()

    with caplog.at_level(logging.ERROR), _connected_to(push_lock, lock):
        await _taken_back(
            push_lock.lease_lock(
                "test_lease", _idle_forever, watchdog=watchdog, max_time=max_time
            )
        )
    await asyncio.sleep(0.08)

    assert not caplog.records


@pytest.mark.asyncio
async def test_a_stop_after_a_lease_was_taken_back_takes_nothing_back() -> None:
    """Row 30. A stop once the lease has ended raises nothing."""
    push_lock, lock = _keycode_push_lock()

    with _connected_to(push_lock, lock):
        await _taken_back(
            push_lock.lease_lock("test_lease", _idle_forever, watchdog=0.02)
        )

    push_lock._cancel()


async def _yield_to_a_turn_with_timers_due_within(seconds: float) -> None:
    """Yield to a loop turn that runs this task's next step, then each timer due.

    A timer is due in that turn when it falls within seconds from now.
    """
    loop = asyncio.get_running_loop()
    real_time = loop.time
    with patch.object(loop, "time", lambda: real_time() + seconds):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_value_returned_in_the_turn_its_longest_time_lapses_is_kept() -> None:
    """The take-back does nothing, and the value is recorded as an answered command."""
    push_lock, lock = _idle_timed_push_lock("aa:bb:cc:dd:ef:02")

    async def operation(_leased: LeasedLock) -> str:
        await _yield_to_a_turn_with_timers_due_within(0.5)
        return "value"

    with _connected_to(push_lock, lock):
        lease = push_lock.lease_lock("test_lease", operation, max_time=0.2)
        assert await lease == "value"

    assert push_lock.auth == AuthState(successful=True)


@pytest.mark.asyncio
async def test_an_error_raised_in_the_turn_its_longest_time_lapses_is_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The take-back does nothing, and the error is handled as when none fired."""
    push_lock, lock = _keycode_push_lock()

    async def operation(_leased: LeasedLock) -> None:
        await _yield_to_a_turn_with_timers_due_within(0.5)
        raise _RefusedError("the lock refused it")

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
        pytest.raises(_RefusedError),
    ):
        await push_lock.lease_lock("test_lease", operation, max_time=0.2)

    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            "Test Lock: test_lease failed: _RefusedError: the lock refused it",
        )
    ]


@pytest.mark.asyncio
async def test_an_operation_running_at_its_longest_time_takes_no_further_step() -> None:
    """A step that operation queued before the take-back gets CancelledError instead of
    running."""
    push_lock, lock = _keycode_push_lock()
    steps: list[str] = []

    async def operation(_leased: LeasedLock) -> None:
        await _yield_to_a_turn_with_timers_due_within(0.5)
        await asyncio.sleep(0)
        steps.append("a further step")

    with _connected_to(push_lock, lock):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", operation, max_time=0.2)
        )

    assert message == _LONGEST_TIME_TAKE_BACK.format(0.2)
    assert steps == []


@pytest.mark.asyncio
async def test_a_command_after_a_lease_keeps_its_attempts() -> None:
    """Point 18. The library's own calls still connect again after a lost link."""
    push_lock, lock = _keycode_push_lock()
    ensure_connected = AsyncMock(side_effect=[lock, TimeoutError(), lock])

    with (
        patch.object(push_lock, "_ensure_connected", ensure_connected),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
    ):
        await push_lock.lease_lock("test_lease", AsyncMock())
        assert await push_lock.get_keycode(200) == "135790"

    assert ensure_connected.await_count == 3


@pytest.mark.asyncio
async def test_a_bleak_error_naming_a_disconnect_is_raised_as_disconnected() -> None:
    """Row 44. A lost link's BleakError let through is raised as DisconnectedError."""
    push_lock, lock = _keycode_push_lock()
    operation = AsyncMock(side_effect=BleakError("Device disconnected"))

    with (
        _connected_to(push_lock, lock),
        patch.object(push_lock, "_async_handle_disconnected", new_callable=AsyncMock),
        pytest.raises(DisconnectedError) as raised,
    ):
        await push_lock.lease_lock("test_lease", operation)

    assert isinstance(raised.value.__cause__, BleakError)
    operation.assert_awaited_once()


async def _cleanup_raises_lease_ended(leased: LeasedLock) -> None:
    try:
        await asyncio.Event().wait()
    finally:
        await leased.exchange(_LEASE_COMMAND, reply=_REPLY)


async def _cleanup_ends_cancelled(_leased: LeasedLock) -> None:
    await asyncio.Event().wait()


async def _cleanup_returns(_leased: LeasedLock) -> None:
    with suppress(asyncio.CancelledError):
        await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "lines"),
    [
        (
            _cleanup_raises_lease_ended,
            [
                "Test Lock: The cancelled operation of the lease test_lease raised "
                "LeaseEndedError: Test Lock: the lease test_lease has ended, "
                "and this exchange wrote nothing"
            ],
        ),
        (_cleanup_ends_cancelled, []),
        (_cleanup_returns, []),
    ],
    ids=["raises", "ends-cancelled", "returns"],
)
async def test_the_end_of_a_cancelled_operation_is_retrieved(
    operation: Callable[[LeasedLock], Awaitable[None]],
    lines: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Point 16. An error the cleanup ends with is one debug line, never asyncio's."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ee:f2")
    loop = asyncio.get_running_loop()
    handled: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: handled.append(context))

    try:
        with (
            caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
            _connected_to(push_lock, lock),
        ):
            await _taken_back(
                push_lock.lease_lock("test_lease", operation, watchdog=0.02)
            )
            for _ in range(3):
                await asyncio.sleep(0)
        gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert [
        r.getMessage()
        for r in caplog.records
        if "The cancelled operation" in r.getMessage()
    ] == lines
    assert {
        r.levelno for r in caplog.records if "cancelled operation" in r.getMessage()
    } <= {logging.DEBUG}
    assert handled == []


@pytest.mark.asyncio
async def test_the_cleanup_line_has_the_name_set_while_connected(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A name set while the lock is connected, before the lease, is the line's."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ee:f3")
    push_lock.set_name("Front Door")

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
    ):
        await _taken_back(
            push_lock.lease_lock(
                "test_lease", _cleanup_raises_lease_ended, watchdog=0.02
            )
        )
        for _ in range(3):
            await asyncio.sleep(0)

    assert [
        r.getMessage()
        for r in caplog.records
        if "The cancelled operation" in r.getMessage()
    ] == [
        "Front Door: The cancelled operation of the lease test_lease raised "
        "LeaseEndedError: Front Door: the lease test_lease has ended, "
        "and this exchange wrote nothing"
    ]


def _operation_error_lines(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """Return the level and message of each line naming an operation's error."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if "operation of the lease" in r.getMessage()
    ]


@pytest.mark.asyncio
async def test_a_name_set_during_a_lease_is_the_one_its_messages_give(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An exchange error, the take-back and the cleanup line give the new name."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ef:08")
    refused: list[str] = []

    async def operation(leased: LeasedLock) -> None:
        push_lock.set_name("Front Door")
        with pytest.raises(ValueError, match="timeout") as raised:
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0)
        refused.append(str(raised.value))
        await _cleanup_raises_lease_ended(leased)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        _connected_to(push_lock, lock),
    ):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", operation, watchdog=0.02)
        )
        for _ in range(3):
            await asyncio.sleep(0)

    assert refused == ["Front Door: timeout must be above zero, got 0"]
    assert message == (
        "Front Door: the lease test_lease was taken back after 0.02 seconds "
        "with no exchange"
    )
    assert _operation_error_lines(caplog) == [
        (
            logging.DEBUG,
            "Front Door: The cancelled operation of the lease test_lease raised "
            "LeaseEndedError: Front Door: the lease test_lease has ended, "
            "and this exchange wrote nothing",
        )
    ]


# The line of an error operation ended with before the lease could cancel it.
_OPERATION_ERROR_LINE = (
    logging.DEBUG,
    "Test Lock: The operation of the lease test_lease raised _RefusedError: "
    "the lock refused it",
)


@pytest.mark.asyncio
async def test_an_error_raised_in_the_turn_the_caller_is_cancelled_is_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The caller gets CancelledError; the error is one debug line, never asyncio's."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ef:06")
    loop = asyncio.get_running_loop()
    handled: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: handled.append(context))
    callers: list[asyncio.Task[None]] = []

    async def operation(_leased: LeasedLock) -> None:
        callers[0].cancel()
        raise _RefusedError("the lock refused it")

    try:
        with (
            caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
            _connected_to(push_lock, lock),
        ):
            callers.append(
                asyncio.create_task(push_lock.lease_lock("test_lease", operation))
            )
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(callers[0], 1)
            for _ in range(3):
                await asyncio.sleep(0)
        gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert _operation_error_lines(caplog) == [_OPERATION_ERROR_LINE]
    assert handled == []


@pytest.mark.asyncio
@_EAGER
async def test_an_error_raised_after_a_stop_in_an_eager_first_step_is_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """lease_lock() raises ResultUnknownError, and the error is one debug line."""
    push_lock, lock, _session, _client = _leasing_lock("aa:bb:cc:dd:ef:07")

    async def operation(_leased: LeasedLock) -> None:
        push_lock._cancel()
        raise _RefusedError("the lock refused it")

    loop = asyncio.get_running_loop()
    if sys.version_info >= (3, 12):
        loop.set_task_factory(asyncio.eager_task_factory)
    try:
        with (
            caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
            _connected_to(push_lock, lock),
            pytest.raises(ResultUnknownError, match="stopped during test_lease"),
        ):
            await push_lock.lease_lock("test_lease", operation)
    finally:
        loop.set_task_factory(None)
    await asyncio.wait(_PENDING_TEARDOWNS.pending(push_lock.address), timeout=1.0)

    assert _operation_error_lines(caplog) == [_OPERATION_ERROR_LINE]


# ---------------------------------------------------------------------------
# The keep-alive of a lease
# ---------------------------------------------------------------------------

# _LEASE_COMMAND as the session writes it, with its checksum.
_LEASE_COMMAND_WRITTEN = with_checksum(_LEASE_COMMAND.hex())


def _writes(client: MagicMock) -> list[tuple[bytes, bool]]:
    """Return each frame written to client, with whether it was a Write Request."""
    return [
        (bytes(written.args[1]), written.args[2])
        for written in client.write_gatt_char.await_args_list
    ]


def _written_on(clock: list[float], times: list[float]) -> Callable[..., None]:
    """Build a write that records the clock's time of each frame in times."""
    return lambda *_: times.append(clock[0])


@pytest.mark.asyncio
async def test_without_a_lease_an_always_connected_lock_is_sent_no_nop() -> None:
    """Row 1. The keep-alive schedules its update as today, and writes no Nop."""
    push_lock, lock, _session, client = _leasing_lock(
        "aa:bb:cc:dd:ef:01", always_connected=True
    )

    with (
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.01),
        _connected_to(push_lock, lock),
        patch.object(
            push_lock, "_execute_deferred_update", new_callable=AsyncMock
        ) as update,
    ):
        updated = asyncio.Event()
        update.side_effect = updated.set
        await asyncio.sleep(0.02)
        # The keep-alive timer fires.
        push_lock._keep_alive()
        await asyncio.wait_for(updated.wait(), 1)

    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_without_a_lease_a_lock_not_always_connected_is_sent_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 2. The keep-alive timer fires and writes nothing; the idle link drops."""
    push_lock, _lock, _session, client = _leasing_lock(
        "aa:bb:cc:dd:ef:02", idle_disconnect_delay=0.05
    )
    disconnected = asyncio.Event()
    client.disconnect = AsyncMock(side_effect=disconnected.set)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.01),
    ):
        # As an answered command leaves the lock.
        push_lock._complete_operation(time.monotonic())
        await asyncio.wait_for(disconnected.wait(), 1)
        for _ in range(100):
            if caplog.text.count("Scheduling next keep alive in 0.01 seconds") >= 2:
                break
            await asyncio.sleep(0.01)

    client.write_gatt_char.assert_not_awaited()
    rearmed = "Test Lock: Scheduling next keep alive in 0.01 seconds"
    assert caplog.text.count(rearmed) >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("always_connected", [True, False], ids=["on", "off"])
async def test_a_lease_writes_a_nop_each_keep_alive_time_and_no_status_poll(
    always_connected: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Row 10. One Nop each KEEP_ALIVE_TIME as a Write Command, and no update."""
    push_lock, lock, _session, client = _leasing_lock(
        "aa:bb:cc:dd:ef:03", always_connected=always_connected
    )
    written_at: list[float] = []
    three_written = asyncio.Event()

    def write(*_: object) -> None:
        written_at.append(time.monotonic())
        if len(written_at) == 3:
            three_written.set()

    client.write_gatt_char = AsyncMock(side_effect=write)

    async def operation(_leased: LeasedLock) -> None:
        await asyncio.wait_for(three_written.wait(), 1)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.02),
        patch("yalexs_ble.push.OPERATION_IN_PROGRESS_DEFER_SECONDS", 0.01),
        _connected_to(push_lock, lock),
        patch.object(
            push_lock, "_execute_deferred_update", new_callable=AsyncMock
        ) as update,
    ):
        await push_lock.lease_lock("test_lease", operation)
        update.assert_not_awaited()

    assert _writes(client) == [(NOP_FRAME, False)] * 3
    gaps = [later - earlier for earlier, later in itertools.pairwise(written_at)]
    assert min(gaps) > 0.02 - 0.001
    assert "Rescheduling update" not in caplog.text


@pytest.mark.asyncio
async def test_the_first_nop_of_a_lease_counts_from_the_latest_frame() -> None:
    """Row 10. A lease entered 20 s after the latest frame has a Nop 5 s later."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ef:04")
        # Armed before the lease, it would fire 45 s after the latest frame.
        push_lock._schedule_next_keep_alive(KEEP_ALIVE_TIME)
        clock[0] += 20.0
        written_at: list[float] = []
        client.write_gatt_char = AsyncMock(side_effect=_written_on(clock, written_at))

        async def operation(_leased: LeasedLock) -> None:
            clock[0] += 5.0
            await _loop_clock_moves_on(5.0)
            await spin_until(lambda: written_at)

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)

    assert written_at == [1025.0]
    assert _writes(client) == [(NOP_FRAME, False)]


@pytest.mark.asyncio
async def test_a_nop_due_just_after_a_notification_waits_out_the_cooldown() -> None:
    """Row 12. The Nop is written COOLDOWN_TIME after the notification."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ef:05")
        session.enable_cooldown()
        written_at: list[float] = []
        client.write_gatt_char = AsyncMock(side_effect=_written_on(clock, written_at))

        async def operation(_leased: LeasedLock) -> None:
            clock[0] += KEEP_ALIVE_TIME
            session._notify(0, bytearray(_DOOR_OPEN_PUSH))
            # The keep-alive timer fires.
            push_lock._keep_alive()
            await spin_until(lambda: written_at)

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)

    assert written_at == [1000.0 + KEEP_ALIVE_TIME + COOLDOWN_TIME]
    assert _writes(client) == [(NOP_FRAME, False)]


@pytest.mark.asyncio
async def test_a_command_written_as_a_nop_falls_due_restarts_the_count() -> None:
    """Row 13. A command written first means no Nop follows it."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ef:06")
        client.write_gatt_char = AsyncMock(
            side_effect=_write_delivering(session, [_LEASE_REPLY])
        )

        async def operation(leased: LeasedLock) -> None:
            clock[0] += KEEP_ALIVE_TIME
            # The keep-alive timer fires as the holder writes its command.
            push_lock._keep_alive()
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
            await asyncio.gather(*push_lock._background_tasks)

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)

    assert _writes(client) == [(_LEASE_COMMAND_WRITTEN, True)]


@pytest.mark.asyncio
async def test_a_nop_and_a_command_due_together_are_written_one_at_a_time() -> None:
    """Row 13. The command waits for the Nop's write, and both decrypt in order."""
    key = bytes(range(16))
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ef:07")
        session.cipher_encrypt = Cipher(
            algorithms.AES(key), modes.CBC(bytes(16))
        ).encryptor()
        nop_writing, nop_written = asyncio.Event(), asyncio.Event()

        async def write(_char: object, _frame: bytes, response: bool) -> None:
            if response:
                session._notify(0, bytearray(_LEASE_REPLY))
                return
            nop_writing.set()
            await nop_written.wait()

        client.write_gatt_char = AsyncMock(side_effect=write)

        async def operation(leased: LeasedLock) -> int:
            clock[0] += KEEP_ALIVE_TIME
            # The keep-alive timer fires.
            push_lock._keep_alive()
            await asyncio.wait_for(nop_writing.wait(), 1)
            exchange = asyncio.ensure_future(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY)
            )
            for _ in range(10):
                await asyncio.sleep(0)
            writes_during_the_nop = client.write_gatt_char.await_count
            nop_written.set()
            await asyncio.wait_for(exchange, 1)
            return writes_during_the_nop

        with _connected_to(push_lock, lock):
            assert await push_lock.lease_lock("test_lease", operation) == 1

    decryptor = Cipher(algorithms.AES(key), modes.CBC(bytes(16))).decryptor()
    assert [
        decryptor.update(frame[:16]) + frame[16:] for frame, _ in _writes(client)
    ] == [NOP_FRAME, _LEASE_COMMAND_WRITTEN]
    assert [response for _, response in _writes(client)] == [False, True]


async def _never_returns(*_: object) -> None:
    await asyncio.Event().wait()


def _nop_write_raises(
    session: Session,
) -> Callable[[object, bytes, bool], Awaitable[None]]:
    """Build a write that answers a command and raises for a Nop."""

    async def write(_char: object, _frame: bytes, response: bool) -> None:
        if not response:
            raise BleakError("Not connected")
        asyncio.get_running_loop().call_soon(
            session._notify, 0, bytearray(_LEASE_REPLY)
        )

    return write


@pytest.mark.asyncio
async def test_a_nop_whose_write_raises_inside_an_open_wait_ends_the_exchange() -> None:
    """Row 14. The session ends the link, and the open exchange raises at once."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ef:08")

        async def write(_char: object, _frame: bytes, response: bool) -> None:
            if not response:
                raise BleakError("Not connected")

        async def drop_the_link() -> None:
            client.is_connected = False
            lock.disconnected()

        client.write_gatt_char = AsyncMock(side_effect=write)
        client.disconnect = AsyncMock(side_effect=drop_the_link)

        async def operation(leased: LeasedLock) -> None:
            exchange = asyncio.ensure_future(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=90.0)
            )
            await spin_until(lambda: client.write_gatt_char.await_count)
            clock[0] += KEEP_ALIVE_TIME
            # The keep-alive timer fires.
            push_lock._keep_alive()
            with pytest.raises(DisconnectedError):
                await asyncio.wait_for(exchange, 1)

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)

    assert _writes(client) == [(_LEASE_COMMAND_WRITTEN, True), (NOP_FRAME, False)]
    client.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_nop_whose_write_raises_between_exchanges_fails_the_next_exchange(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 14. The session ends the link, and the next exchange raises unwritten."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ef:09")
        client.write_gatt_char = AsyncMock(side_effect=_nop_write_raises(session))

        async def operation(leased: LeasedLock) -> None:
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
            clock[0] += KEEP_ALIVE_TIME
            # The keep-alive timer fires.
            push_lock._keep_alive()
            await spin_until(lambda: client.disconnect.await_count)
            with pytest.raises(DisconnectedError):
                await leased.exchange(_LEASE_COMMAND, reply=_REPLY)

        with (
            caplog.at_level(logging.DEBUG, logger="yalexs_ble.push"),
            _connected_to(push_lock, lock),
        ):
            await push_lock.lease_lock("test_lease", operation)

    assert _writes(client) == [(_LEASE_COMMAND_WRITTEN, True), (NOP_FRAME, False)]
    assert [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == "yalexs_ble.push" and "Nop" in r.getMessage()
    ] == [(logging.DEBUG, "Test Lock: Keep-alive Nop failed: Not connected")]


@pytest.mark.asyncio
async def test_a_nop_write_that_never_returns_ends_the_link_after_its_bound() -> None:
    """Row 49. The waiting command gets the lost link's error and is never written."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ef:12")
        client.write_gatt_char = AsyncMock(side_effect=_never_returns)

        async def operation(leased: LeasedLock) -> None:
            clock[0] += KEEP_ALIVE_TIME
            # The keep-alive timer fires.
            push_lock._keep_alive()
            await spin_until(lambda: client.write_gatt_char.await_count)
            with pytest.raises(DisconnectedError, match="a write on this session"):
                await asyncio.wait_for(
                    leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=5.0), 1
                )

        with (
            patch("yalexs_ble.session.RESPONSE_TIMEOUT", 0.05),
            _connected_to(push_lock, lock),
        ):
            await push_lock.lease_lock("test_lease", operation)

    assert _writes(client) == [(NOP_FRAME, False)]
    client.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_nop_is_written_once_the_link_of_a_lease_is_lost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Row 15. The keep-alive writes and logs no Nop after the link is lost."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ef:0a")

        async def operation(_leased: LeasedLock) -> None:
            client.is_connected = False
            lock.disconnected()
            clock[0] += KEEP_ALIVE_TIME
            # The keep-alive timer fires.
            push_lock._keep_alive()
            for _ in range(10):
                await asyncio.sleep(0)

        with caplog.at_level(logging.DEBUG), _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)

    client.write_gatt_char.assert_not_awaited()
    assert "Nop" not in caplog.text


@pytest.mark.asyncio
async def test_a_wait_longer_than_keep_alive_time_has_nops_inside_it() -> None:
    """Row 19. Nops at 25, 50 and 75 s of the wait; the next counts from the latest."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ef:0b")
        written_at: list[float] = []
        client.write_gatt_char = AsyncMock(side_effect=_written_on(clock, written_at))

        async def tick_at(time_on_the_clock: float) -> None:
            """Fire the keep-alive timer at that time and let a Nop be written."""
            clock[0] = time_on_the_clock
            push_lock._keep_alive()
            await asyncio.gather(*push_lock._background_tasks)

        async def operation(leased: LeasedLock) -> None:
            exchange = asyncio.ensure_future(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=90.0)
            )
            await spin_until(lambda: written_at)
            for second in (1025.0, 1050.0, 1075.0):
                await tick_at(second)
            clock[0] = 1080.0
            session._notify(0, bytearray(_LEASE_REPLY))
            await asyncio.wait_for(exchange, 1)
            await tick_at(1099.0)
            await tick_at(1100.0)

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)

    assert written_at == [1000.0, 1025.0, 1050.0, 1075.0, 1100.0]
    assert (
        _writes(client) == [(_LEASE_COMMAND_WRITTEN, True)] + [(NOP_FRAME, False)] * 4
    )


@pytest.mark.asyncio
async def test_a_nop_inside_an_open_wait_does_not_extend_its_timeout() -> None:
    """Row 19. The timeout ends the wait although Nops were written inside it."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ef:0c")

    async def operation(leased: LeasedLock) -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                leased.exchange(_LEASE_COMMAND, reply=_REPLY, timeout=0.1), 1
            )

    with (
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.02),
        _connected_to(push_lock, lock),
    ):
        await push_lock.lease_lock("test_lease", operation)

    assert (NOP_FRAME, False) in _writes(client)


@pytest.mark.asyncio
async def test_nops_between_exchanges_do_not_reset_the_watchdog() -> None:
    """Row 26. The watchdog takes the lease back although Nops were written."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ef:0d")

    with (
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.02),
        _connected_to(push_lock, lock),
    ):
        message = await _taken_back(
            push_lock.lease_lock("test_lease", _idle_forever, watchdog=0.1)
        )

    assert message == _WATCHDOG_TAKE_BACK.format(0.1)
    assert (NOP_FRAME, False) in _writes(client)


def _returns_after(nop: asyncio.Event, _push_lock: PushLock) -> Any:
    async def operation(_leased: LeasedLock) -> None:
        await asyncio.wait_for(nop.wait(), 1)

    return operation


def _raises_after(nop: asyncio.Event, _push_lock: PushLock) -> Any:
    async def operation(_leased: LeasedLock) -> None:
        await asyncio.wait_for(nop.wait(), 1)
        raise _RefusedError("refused")

    return operation


def _idles_after(nop: asyncio.Event, _push_lock: PushLock) -> Any:
    async def operation(_leased: LeasedLock) -> None:
        await asyncio.wait_for(nop.wait(), 1)
        await asyncio.Event().wait()

    return operation


def _stops_after(nop: asyncio.Event, push_lock: PushLock) -> Any:
    async def operation(_leased: LeasedLock) -> None:
        await asyncio.wait_for(nop.wait(), 1)
        push_lock._cancel()
        await asyncio.Event().wait()

    return operation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_operation", "limits", "raised"),
    [
        (_returns_after, {}, None),
        (_raises_after, {}, _RefusedError),
        (_idles_after, {"watchdog": 0.05}, TimeoutError),
        (_idles_after, {"max_time": 0.05}, TimeoutError),
        (_stops_after, {}, ResultUnknownError),
    ],
    ids=["returns", "raises", "watchdog", "longest-time", "stop"],
)
async def test_the_nops_stop_when_the_lease_ends(
    make_operation: Callable[[asyncio.Event, PushLock], Any],
    limits: dict[str, float],
    raised: type[Exception] | None,
) -> None:
    """Rows 26, 29, 30 and 32. No Nop is written once the lease has ended."""
    push_lock, lock, _session, client = _leasing_lock("aa:bb:cc:dd:ef:0e")
    nop = asyncio.Event()
    client.write_gatt_char = AsyncMock(side_effect=lambda *_: nop.set())

    with (
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.01),
        _connected_to(push_lock, lock),
    ):
        with pytest.raises(raised) if raised else nullcontext():
            await asyncio.wait_for(
                push_lock.lease_lock(
                    "test_lease", make_operation(nop, push_lock), **limits
                ),
                1,
            )
        written = client.write_gatt_char.await_count
        await asyncio.sleep(0.05)

    assert written >= 1
    assert client.write_gatt_char.await_count == written


@pytest.mark.asyncio
async def test_the_keep_alive_polls_again_once_a_lease_is_taken_back() -> None:
    """Row 26. With always_connected on, the next tick schedules the update again."""
    push_lock, lock, _session, _client = _leasing_lock(
        "aa:bb:cc:dd:ef:10", always_connected=True
    )
    updated = asyncio.Event()

    with (
        _connected_to(push_lock, lock),
        patch.object(
            push_lock, "_execute_deferred_update", AsyncMock(side_effect=updated.set)
        ) as update,
    ):
        await _taken_back(
            push_lock.lease_lock("test_lease", _idle_forever, watchdog=0.02)
        )
        await asyncio.sleep(0.05)
        update.assert_not_awaited()
        # The keep-alive timer fires.
        push_lock._keep_alive()
        await asyncio.wait_for(updated.wait(), 1)


def _keep_alive_due_in(push_lock: PushLock) -> float:
    """Return the seconds until the scheduled keep-alive."""
    handle = push_lock._keep_alive_timer
    assert handle is not None
    return handle.when() - push_lock.loop.time()


@pytest.mark.asyncio
async def test_the_keep_alive_after_a_lease_counts_from_its_last_nop() -> None:
    """Row 51. A lease ending 15 s after its last Nop has the keep-alive 10 s later."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, _session, client = _leasing_lock(
            "aa:bb:cc:dd:ef:51", always_connected=True
        )
        written_at: list[float] = []
        client.write_gatt_char = AsyncMock(side_effect=_written_on(clock, written_at))

        async def operation(_leased: LeasedLock) -> None:
            clock[0] += 25.0
            await _loop_clock_moves_on(25.0)
            await spin_until(lambda: written_at)
            clock[0] += 15.0

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation, watchdog=100.0)
            assert _keep_alive_due_in(push_lock) == pytest.approx(10.0, abs=0.5)

    assert written_at == [1025.0]


@pytest.mark.asyncio
async def test_the_keep_alive_after_a_lease_counts_from_its_last_exchange() -> None:
    """Row 51. A reply 6 s after the lease's command has the keep-alive 19 s later."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock(
            "aa:bb:cc:dd:ef:52", always_connected=True
        )

        def write(*_: object) -> None:
            clock[0] += 6.0
            session._notify(0, bytearray(_LEASE_REPLY))

        client.write_gatt_char = AsyncMock(side_effect=write)

        async def operation(leased: LeasedLock) -> bytes:
            clock[0] += 5.0
            reply, _ = await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
            return reply

        with _connected_to(push_lock, lock):
            assert await push_lock.lease_lock("test_lease", operation) == _LEASE_REPLY
            assert _keep_alive_due_in(push_lock) == pytest.approx(19.0, abs=0.5)


@pytest.mark.asyncio
async def test_the_keep_alive_after_a_lease_whose_last_frame_is_old_comes_at_once() -> (
    None
):
    """Row 51. A lease ending 30 s after its last frame has the keep-alive at once."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock(
            "aa:bb:cc:dd:ef:53", always_connected=True
        )
        client.write_gatt_char = AsyncMock(
            side_effect=_writes_answered_by(session, [_LEASE_REPLY])
        )

        async def operation(leased: LeasedLock) -> None:
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
            clock[0] += 30.0

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)
            assert _keep_alive_due_in(push_lock) == pytest.approx(0.0, abs=0.5)


@pytest.mark.asyncio
async def test_the_keep_alive_after_a_lease_on_a_lost_link_counts_from_its_return() -> (
    None
):
    """Row 51. A lease that ends with its link down counts from its return."""
    with _patched_host_clock(1000.0) as clock:
        push_lock, lock, session, client = _leasing_lock(
            "aa:bb:cc:dd:ef:54", always_connected=True
        )
        client.write_gatt_char = AsyncMock(
            side_effect=_writes_answered_by(session, [_LEASE_REPLY])
        )

        async def operation(leased: LeasedLock) -> None:
            await leased.exchange(_LEASE_COMMAND, reply=_REPLY)
            clock[0] += 15.0
            client.is_connected = False

        with _connected_to(push_lock, lock):
            await push_lock.lease_lock("test_lease", operation)
            assert _keep_alive_due_in(push_lock) == pytest.approx(
                KEEP_ALIVE_TIME, abs=0.5
            )


@pytest.mark.asyncio
async def test_the_keep_alive_after_a_keycode_read_counts_from_its_reply() -> None:
    """Row 51. A keycode read counts from its reply, not from its frame 15 s before."""
    push_lock, lock = _keycode_push_lock()
    lock.session.time_since_last_write.return_value = 15.0
    with patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)):
        await push_lock.get_keycode(200)
        assert _keep_alive_due_in(push_lock) == pytest.approx(KEEP_ALIVE_TIME, abs=0.5)


@pytest.mark.asyncio
async def test_a_nop_in_its_cooldown_when_the_lease_ends_is_not_written() -> None:
    """Rows 12 and 29. A Nop in its cooldown when the lease ends is not written."""
    push_lock, lock, session, client = _leasing_lock("aa:bb:cc:dd:ef:0f")
    session.enable_cooldown()

    async def operation(_leased: LeasedLock) -> None:
        session._notify(0, bytearray(_DOOR_OPEN_PUSH))
        # A Nop falls due and waits out the cooldown.
        await asyncio.sleep(0.03)

    with (
        patch("yalexs_ble.push.KEEP_ALIVE_TIME", 0.01),
        patch("yalexs_ble.session.COOLDOWN_TIME", 0.3),
        _connected_to(push_lock, lock),
    ):
        await push_lock.lease_lock("test_lease", operation)
        await asyncio.sleep(0.35)

    client.write_gatt_char.assert_not_awaited()
