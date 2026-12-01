import asyncio
import contextlib
import gc
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bleak.exc import BleakError
from bleak_retry_connector import BLEDevice
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

import yalexs_ble
from tests.helpers import (
    CLOCK_OFFSET_BAD_ARGUMENTS,
    CLOCK_WRITE_ACK,
    CLOCK_WRITE_TIME,
    ZONE_ACK,
    ZONE_PAYLOAD,
    ZONE_PAYLOAD_BAD_ARGUMENTS,
    ZONE_REPLY,
    bb_frame,
    call_method,
    with_checksum,
)
from yalexs_ble import util
from yalexs_ble.const import (
    FIRMWARE_REVISION_CHARACTERISTIC,
    MECHANICAL_OPERATION_ERRORS,
    MODEL_NUMBER_CHARACTERISTIC,
    READ_CHARACTERISTIC,
    RESPONSE_FRAME_LEN,
    SECURE_READ_CHARACTERISTIC,
    SECURE_WRITE_CHARACTERISTIC,
    SERIAL_NUMBER_CHARACTERISTIC,
    VALUE_TO_LOCK_STATUS,
    WRITE_CHARACTERISTIC,
    BatteryState,
    Commands,
    DoorStatus,
    ExchangeTimes,
    LockInfo,
    LockStateValue,
    LockStatus,
    Magic,
    OpCode,
    OperationError,
    RtcWrite,
    StatusReply,
    StatusType,
)
from yalexs_ble.lock import (
    AA_BATTERY_VOLTAGE_TO_PERCENTAGE,
    RTC_SEND_LEAD,
    UNLATCH_OPERATION_BYTE,
    Lock,
    _ack_matcher,
    _first_reply_matcher,
    _keycode_reply_matcher,
    _operation_response_matcher,
    _parameter_response_matcher,
    _poll_response_matcher,
    convert_voltage_to_percentage,
    response_matcher,
)
from yalexs_ble.push import (
    LEASE_MAX_TIME,
    LEASE_WATCHDOG,
    LeasedLock,
)
from yalexs_ble.secure_session import SecureSession
from yalexs_ble.session import (
    COOLDOWN_TIME,
    AuthError,
    DisconnectedError,
    KeycodeError,
    LeaseEndedError,
    NotRunningError,
    OperationFailedError,
    OperationIncompleteError,
    OperationProgress,
    ResponseError,
    ResultUnknownError,
    Session,
    UnityParameterError,
    YaleXSBLEError,
)
from yalexs_ble.util import _simple_checksum


def test_aa_battery_voltage_to_percentage_is_monotonic() -> None:
    """Percentage must be non-increasing as voltage decreases.

    Guards against copy/paste regressions in the lookup table — a non-monotonic
    table makes ``convert_voltage_to_percentage`` return higher percentages for
    lower voltages, which erodes user trust in the battery indicator.
    """
    sorted_pairs = sorted(AA_BATTERY_VOLTAGE_TO_PERCENTAGE)
    percents = [pct for _, pct in sorted_pairs]
    assert percents == sorted(percents), (
        f"voltage→pct table is non-monotonic: {sorted_pairs}"
    )


def test_convert_voltage_to_percentage_is_monotonic_across_table() -> None:
    """``convert_voltage_to_percentage`` must be non-decreasing in voltage."""
    voltages = sorted(v for v, _ in AA_BATTERY_VOLTAGE_TO_PERCENTAGE)
    results = [convert_voltage_to_percentage(v) for v in voltages]
    assert results == sorted(results), (
        f"convert_voltage_to_percentage is non-monotonic across table voltages: "
        f"{list(zip(voltages, results, strict=True))}"
    )


def test_create_lock() -> None:
    Lock(
        lambda: BLEDevice("aa:bb:cc:dd:ee:ff", "lock"),
        "0800200c9a66",
        1,
        "mylock",
        lambda _: None,
    )


@pytest.mark.asyncio
async def test_connection_canceled_on_disconnect() -> None:
    disconnect_mock = AsyncMock()
    mock_client = MagicMock(connected=True, disconnect=disconnect_mock)
    lock = Lock(
        lambda: BLEDevice("aa:bb:cc:dd:ee:ff", "lock", delegate=""),
        "0800200c9a66",
        1,
        "mylock",
        lambda _: None,
    )
    lock.client = mock_client

    async def connect_and_wait() -> None:
        await lock.connect()
        await asyncio.sleep(2)

    with patch("yalexs_ble.lock.Lock.connect"):
        task = asyncio.create_task(connect_and_wait())
        await asyncio.sleep(0)
        task.cancel()

    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert task.cancelled() is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(TimeoutError(), "TimeoutError"), (TimeoutError("no answer"), "no answer")],
    ids=["no-message", "message"],
)
async def test_a_connect_that_fails_names_its_cause(
    error: TimeoutError, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A connect that fails logs its cause at ERROR."""
    lock = Lock(
        lambda: BLEDevice("aa:bb:cc:dd:ee:ff", "lock", details=None),
        "0800200c9a66",
        1,
        "mylock",
        lambda _: None,
    )

    with (
        patch("yalexs_ble.lock.establish_connection", AsyncMock(side_effect=error)),
        pytest.raises(TimeoutError),
    ):
        await lock.connect()

    assert (
        "yalexs_ble.lock",
        logging.ERROR,
        f"mylock: Failed to connect to the lock: {cause}",
    ) in caplog.record_tuples


def test_parse_lock_command_response_jammed() -> None:
    """LOCK op-response with a MECH_* result (byte[15]) parses as JAMMED."""
    lock = _make_lock()

    # Real lock-jam capture: byte[15] = 0x1F MECH_POSITION. byte[3] (0x1B
    # here) is only the frame checksum, not a status.
    frame = bytes.fromhex("bb0b001b00000000000000000000001f0000")
    result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == [LockStatus.JAMMED]


def test_parse_unlock_command_response_jammed() -> None:
    """UNLOCK op-response with a MECH_* result (byte[15]) parses as JAMMED.

    The old byte[3] path missed this: an unlock jam's checksum is 0x1C, not
    the 0x1B it looked for. The result is in byte[15] (0x1F MECH_POSITION)
    regardless of direction.
    """
    lock = _make_lock()

    frame = bytes.fromhex("bb0a001c00000000000000000000001f0000")
    result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == [LockStatus.JAMMED]


def test_parse_lock_command_response_success_is_no_update() -> None:
    """A successful LOCK op-response (byte[15]=0x00) carries no state update.

    The op-response reports the result of the issued command; which state
    resulted is known to the command issuer, not the parser (lock and
    securemode op-responses are byte-identical), so the parser emits nothing.
    """
    lock = _make_lock()

    frame = bytes.fromhex("bb0b003a0000000000000000000000000000")
    result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == []


def test_parse_unlock_command_response_success_is_no_update() -> None:
    """A successful UNLOCK op-response (byte[15]=0x00) carries no state update."""
    lock = _make_lock()

    frame = bytes.fromhex("bb0a003b0000000000000000000000000000")
    result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == []


def test_parse_getstatus_staticposition() -> None:
    """A settled GETSTATUS lock state of 0x07 (STATICPOSITION) parses as JAMMED."""
    lock = _make_lock()

    # bb02 GETSTATUS, byte[4]=0x02 LOCK_ONLY, byte[8]=0x07 (settled jam state).
    frame = bytes.fromhex("bb02003a0200000007000000000000000000")
    result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == [LockStatus.JAMMED]


@pytest.mark.parametrize(
    ("frame_hex", "expected"),
    [
        # Synthetic frames in the GETSTATUS layout, not captured from a device.
        ("bb0200380200000009000000000000000000", LockStatus.UNLATCHING),
        ("bb020037020000000a000000000000000000", LockStatus.UNLATCHED),
    ],
    ids=["unlatching", "unlatched"],
)
def test_parse_getstatus_unlatch_states(frame_hex: str, expected: LockStatus) -> None:
    """A GETSTATUS lock state of 0x09 or 0x0A decodes to the unlatch states."""
    lock = _make_lock()

    result = lock._parse_state(bytes.fromhex(frame_hex))

    assert result is not None
    assert list(result) == [expected]


@pytest.mark.parametrize(
    ("value", "expected", "diagnostic_logged"),
    [
        (0x09, LockStatus.UNLATCHING, False),
        (0x0A, LockStatus.UNLATCHED, False),
        (0x08, LockStatus.UNKNOWN, True),
    ],
    ids=["unlatching", "unlatched", "still_unmapped"],
)
def test_parse_lock_status_decodes_the_unlatch_states(
    value: int,
    expected: LockStatus,
    diagnostic_logged: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """_parse_lock_status decodes 0x09 and 0x0A without logging; 0x08 still logs."""
    lock = _make_lock()

    with caplog.at_level("INFO", logger="yalexs_ble.lock"):
        assert lock._parse_lock_status(value) is expected

    assert ("Unrecognized lock_status_str" in caplog.text) is diagnostic_logged


def test_parse_success_op_response_with_0200_trailer_is_no_update(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The issue #317 fixture: byte[3] shifts with the plaintext trailer.

    A successful unlock op-response with the ``0200`` CommandType trailer
    moves byte[3] to 0x39. Keying off byte[3] would miss it; keying off
    byte[15]=0x00 recognizes it as a successful op-response with no state
    update -- and it must not log "Unknown state".
    """
    lock = _make_lock()

    frame = bytes.fromhex("bb0a00390000000000000000000000000200")
    with caplog.at_level("INFO", logger="yalexs_ble.lock"):
        result = lock._parse_state(frame)
        lock._internal_state_callback(frame)

    assert result is not None
    assert list(result) == []
    assert "Unknown state" not in caplog.text


def test_a_get_log_reply_is_no_state_update(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A GETLOG (0xBB 0x2D) frame is recognized with no state update."""
    lock = _make_lock()

    frame = bytes.fromhex("bb2d008000000000000000000000000000")
    with caplog.at_level("INFO", logger="yalexs_ble.lock"):
        result = lock._parse_state(frame)
        lock._internal_state_callback(frame)

    assert result is not None
    assert list(result) == []
    assert "Unknown state" not in caplog.text


def _failure_log_levels(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The levels of the operation-failure log lines, in order."""
    return [
        record.levelname
        for record in caplog.records
        if "Operation failed with result" in record.message
    ]


def _arm_op_response_wait(lock: Lock, opcode: int) -> None:
    """Arm the session's staged wait as a running operation on opcode would."""
    session = lock.session
    assert session is not None
    session._operation_progress = OperationProgress()
    session._notify_matcher = _operation_response_matcher(opcode)
    session._notify_future = asyncio.get_running_loop().create_future()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("awaited_opcode", "result_byte", "expected_level"),
    [
        *(
            (Commands.LOCK.value, error.value, "DEBUG")
            for error in sorted(MECHANICAL_OPERATION_ERRORS)
        ),
        (Commands.UNLOCK.value, 0x1F, "WARNING"),
        (None, 0x1F, "WARNING"),
    ],
)
async def test_parse_op_response_failure_log_level(
    awaited_opcode: int | None,
    result_byte: int,
    expected_level: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only a mechanical failure of our own awaited operation logs at DEBUG."""
    lock = _make_connected_lock_with_session()
    if awaited_opcode is not None:
        _arm_op_response_wait(lock, awaited_opcode)

    frame = _op_response_frame(Commands.LOCK, result_byte)
    with caplog.at_level("DEBUG", logger="yalexs_ble.lock"):
        result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == [LockStatus.JAMMED]
    assert _failure_log_levels(caplog) == [expected_level]


@pytest.mark.asyncio
async def test_parse_non_mech_error_is_jammed_and_logs_decoded_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-MECH failure result still parses as JAMMED and logs its name."""
    lock = _make_connected_lock_with_session()
    _arm_op_response_wait(lock, Commands.LOCK.value)

    # byte[15] = 0x32 VBAT_LOW (synthetic; no real capture for a non-MECH error).
    # Armed, so the WARNING pins a non-mechanical result of our own operation.
    frame = bytes.fromhex("bb0b00000000000000000000000000320000")
    with caplog.at_level("WARNING", logger="yalexs_ble.lock"):
        result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == [LockStatus.JAMMED]
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "0x32" in caplog.text
    assert "VBAT_LOW" in caplog.text


def test_parse_unknown_error_code_is_jammed_and_logs_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unmapped non-zero result is JAMMED and logs the raw value as unknown."""
    lock = _make_lock()

    frame = bytes.fromhex("bb0b00000000000000000000000000770000")
    with caplog.at_level("WARNING", logger="yalexs_ble.lock"):
        result = lock._parse_state(frame)

    assert result is not None
    assert list(result) == [LockStatus.JAMMED]
    assert "0x77" in caplog.text
    assert "unknown" in caplog.text


@pytest.mark.parametrize(
    "frame",
    [
        # Constructed frames.
        bytes.fromhex("cc00000000000000000000000000000000"),
        bytes.fromhex("bb0500000000000000000000000000000000"),
        bytes.fromhex("aa2e00282800000000000000000000000200"),
    ],
    ids=["unhandled-0xcc-flag", "unhandled-0xbb-opcode", "unhandled-0xaa-opcode"],
)
def test_parse_bogus_frame_is_none_and_logs_unknown(
    frame: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    """_parse_state returns None for a frame it does not handle, logged as unknown."""
    lock = _make_lock()

    with caplog.at_level("INFO", logger="yalexs_ble.lock"):
        assert lock._parse_state(frame) is None
        lock._internal_state_callback(frame)

    assert "Unknown state" in caplog.text


def test_internal_state_callback_emits_recognized_state() -> None:
    """A recognized frame with state content reaches the state callback."""
    received: list[list[LockStateValue]] = []
    lock = _make_lock(lambda states: received.append(list(states)))

    # Settled status push after a jam: GETSTATUS/LOCK_ONLY with state 0x07
    # (production capture).
    lock._internal_state_callback(bytes.fromhex("bb02003a0200000007000000000000000000"))

    assert received == [[LockStatus.JAMMED]]


def test_jammed_maps_to_the_settled_static_position_value() -> None:
    """JAMMED is the settled post-jam status value 0x07 (STATICPOSITION)."""
    assert LockStatus(0x07) is LockStatus.JAMMED
    assert VALUE_TO_LOCK_STATUS[0x07] is LockStatus.JAMMED


def _make_lock(
    state_callback: Callable[[Iterable[LockStateValue]], None] = lambda _: None,
    *,
    op_response_callback: Callable[[], None] | None = None,
) -> Lock:
    return Lock(
        lambda: BLEDevice("aa:bb:cc:dd:ee:ff", "lock"),
        "0800200c9a66",
        1,
        "mylock",
        state_callback,
        op_response_callback=op_response_callback,
    )


# Captured settings frames, each with setting id 0x28 at byte 4.
SETTINGS_READ_ACK = bytes.fromhex("aa0400282800000000000000000000000200")
SETTINGS_READ_RESPONSE = bytes.fromhex("bb0400fb2800000008070807000000000000")
SETTINGS_WRITE_ACK = bytes.fromhex("aa030075280000005a005a00000000000200")
SETTINGS_WRITE_RESPONSE = bytes.fromhex("bb030066280000005a005a00000000000000")

# Captured Unity acknowledgments, each with id 0x01 at byte 4.
UNITY_READ_ACK = bytes.fromhex("aa35001e0100000000000000000000000200")
UNITY_WRITE_ACK = bytes.fromhex("aa34001d0102000000000000000000000200")


def test_parameter_response_matcher_takes_value_frame_not_ack() -> None:
    """The matcher takes the 0xBB frame with its opcode and setting id and no other."""
    write_matcher = _parameter_response_matcher(
        Commands.WRITESETTING.value, SETTINGS_WRITE_RESPONSE[0x04]
    )
    other_id_matcher = _parameter_response_matcher(Commands.WRITESETTING.value, 0x9E)
    battery_answer = bytes.fromhex("bb0200a50f00000079140000000000000200")

    assert write_matcher(SETTINGS_WRITE_RESPONSE)
    assert not write_matcher(SETTINGS_WRITE_ACK)
    assert not write_matcher(SETTINGS_READ_RESPONSE)  # wrong opcode for the write
    assert not write_matcher(battery_answer)
    assert not write_matcher(SETTINGS_WRITE_RESPONSE[:4])
    assert not other_id_matcher(SETTINGS_WRITE_RESPONSE)


def test_first_reply_matcher_takes_the_aa_or_bb_frame_of_its_opcode() -> None:
    """The matcher takes an 0xAA or 0xBB frame with its opcode and no other."""
    matches = _first_reply_matcher(Commands.SETRTC.value)
    # Constructed frames; the matcher reads bytes 0 and 1 only.
    status_push = bytes.fromhex("bb0200000200000003000000000000000000")
    command = bytes.fromhex("ee1000000000000000000000000000000200")

    assert matches(bytes.fromhex("aa1000000000000000000000000000000200"))
    assert matches(bytes.fromhex("bb1000000000000000000000000000000000"))
    assert not matches(LOCK_ACK)
    assert not matches(status_push)
    assert not matches(command)
    assert not matches(bytes.fromhex("aa"))


_CHAR_DATA: dict[str, bytes] = {
    MODEL_NUMBER_CHARACTERISTIC: b"ASL-03",
    SERIAL_NUMBER_CHARACTERISTIC: b"12345",
    FIRMWARE_REVISION_CHARACTERISTIC: b"2.0.0",
}

# Model is read first, then serial, firmware.
_CHAR_ORDER: tuple[str, ...] = (
    MODEL_NUMBER_CHARACTERISTIC,
    SERIAL_NUMBER_CHARACTERISTIC,
    FIRMWARE_REVISION_CHARACTERISTIC,
)


def _make_lock_with_mock_client(
    side_effects: dict[str, Exception] | None = None,
    data_overrides: dict[str, bytes] | None = None,
) -> tuple[Lock, MagicMock]:
    """Create a Lock with a mock BLE client for lock_info tests."""
    lock = Lock(
        lambda: BLEDevice("aa:bb:cc:dd:ee:ff", "lock", details=None),
        "0800200c9a66",
        1,
        "mylock",
        lambda _: None,
    )
    mock_client = MagicMock()
    mock_client.is_connected = True
    lock.client = mock_client
    lock.session = MagicMock()
    lock.secure_session = MagicMock()

    effects = side_effects or {}
    overrides = data_overrides or {}

    # Map each characteristic UUID to a unique mock object so
    # read_gatt_char can identify which UUID is being read.
    char_mocks: dict[str, MagicMock] = {}
    mock_to_uuid: dict[int, str] = {}
    for uuid in _CHAR_ORDER:
        m = MagicMock()
        char_mocks[uuid] = m
        mock_to_uuid[id(m)] = uuid

    mock_client.services.get_characteristic = char_mocks.get

    async def read_gatt_char(char: MagicMock) -> bytes:
        uuid = mock_to_uuid[id(char)]
        if uuid in effects:
            raise effects[uuid]
        return overrides.get(uuid, _CHAR_DATA[uuid])

    mock_client.read_gatt_char = read_gatt_char
    mock_client._mock_to_uuid = mock_to_uuid
    return lock, mock_client


@pytest.mark.asyncio
async def test_lock_info_success() -> None:
    """Test lock_info reads all characteristics successfully."""
    lock, _ = _make_lock_with_mock_client()

    info = await lock.lock_info()

    assert info == LockInfo(
        manufacturer="Yale/August",
        model="ASL-03",
        serial="12345",
        firmware="2.0.0",
    )


@pytest.mark.asyncio
async def test_lock_info_partial_failure() -> None:
    """Test lock_info continues when individual reads fail."""
    lock, _ = _make_lock_with_mock_client(
        side_effects={SERIAL_NUMBER_CHARACTERISTIC: BleakError("Connection dropped")}
    )

    info = await lock.lock_info()

    assert info.manufacturer == "Yale/August"
    assert info.model == "ASL-03"
    assert info.serial == "aa:bb:cc:dd:ee:ff"
    assert info.firmware == "2.0.0"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(BleakError(), "BleakError"), (BleakError("no link"), "no link")],
    ids=["no-message", "message"],
)
async def test_a_characteristic_read_that_fails_names_its_cause(
    error: BleakError, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A characteristic read that fails logs its cause at WARNING."""
    lock, _ = _make_lock_with_mock_client(
        side_effects={SERIAL_NUMBER_CHARACTERISTIC: error}
    )

    await lock.lock_info()

    assert (
        "yalexs_ble.lock",
        logging.WARNING,
        f"mylock: Failed to read characteristic {SERIAL_NUMBER_CHARACTERISTIC}: "
        f"{cause}",
    ) in caplog.record_tuples


@pytest.mark.asyncio
async def test_lock_info_non_utf8_read_degrades_to_fallback() -> None:
    """A corrupt read that is not UTF-8 degrades like a failed one.

    The characteristic read is radio input too — the BLE controller bug
    noted in lock_info corrupts packets — and decode() raises
    UnicodeDecodeError, which is not a BleakError, so it used to escape the
    handler and abort lock_info with the partial results discarded.
    """
    lock, _ = _make_lock_with_mock_client(
        data_overrides={SERIAL_NUMBER_CHARACTERISTIC: b"\xff\xfe\xff"}
    )

    info = await lock.lock_info()

    assert info.model == "ASL-03"
    # The BLE address stands in for the unreadable serial.
    assert info.serial == "aa:bb:cc:dd:ee:ff"
    assert info.firmware == "2.0.0"


@pytest.mark.asyncio
async def test_lock_info_all_reads_fail() -> None:
    """Test lock_info returns all Unknown when every read fails."""
    lock, _ = _make_lock_with_mock_client(
        side_effects={uuid: BleakError("Failed") for uuid in _CHAR_ORDER}
    )

    info = await lock.lock_info()

    assert info == LockInfo(
        manufacturer="Yale/August",
        model="",
        serial="aa:bb:cc:dd:ee:ff",
        firmware="Unknown",
    )


@pytest.mark.asyncio
async def test_lock_info_timeout() -> None:
    """Test lock_info returns partial results when reads hang."""
    lock, mock_client = _make_lock_with_mock_client()

    async def hang_forever(char: MagicMock) -> bytes:
        await asyncio.sleep(999)
        return b""  # unreachable

    mock_client.read_gatt_char = hang_forever

    with patch("yalexs_ble.lock.LOCK_INFO_TIMEOUT", 0):
        info = await lock.lock_info()

    # All reads hung so no results, but we get defaults instead of an exception
    assert info.manufacturer == "Yale/August"
    assert info.model == ""
    assert info.serial == "aa:bb:cc:dd:ee:ff"
    assert info.firmware == "Unknown"


@pytest.mark.asyncio
async def test_lock_info_timeout_retries_once_then_succeeds() -> None:
    """A transient timeout on the first pass is retried and recovers."""
    lock, mock_client = _make_lock_with_mock_client()
    original_read = mock_client.read_gatt_char
    calls = 0

    async def hang_first_call(char: MagicMock) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(999)
        return await original_read(char)

    mock_client.read_gatt_char = hang_first_call

    with patch("yalexs_ble.lock.LOCK_INFO_TIMEOUT", 0.05):
        info = await lock.lock_info()

    assert info == LockInfo(
        manufacturer="Yale/August",
        model="ASL-03",
        serial="12345",
        firmware="2.0.0",
    )


@pytest.mark.asyncio
async def test_lock_info_model_read_error_is_retried() -> None:
    """A model read that fails outright, not only one that hangs, gets the retry."""
    lock, mock_client = _make_lock_with_mock_client()
    original_read = mock_client.read_gatt_char
    calls = 0

    async def fail_first_call(char: MagicMock) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise BleakError("Operation already in progress")
        return await original_read(char)

    mock_client.read_gatt_char = fail_first_call
    info = await lock.lock_info()
    assert info.model == "ASL-03"
    assert calls == 4


@pytest.mark.asyncio
async def test_lock_info_retry_keeps_partial_results() -> None:
    """The retry pass only reads the characteristics still missing."""
    lock, mock_client = _make_lock_with_mock_client()
    original_read = mock_client.read_gatt_char
    mock_to_uuid = mock_client._mock_to_uuid
    call_counts: dict[str, int] = {}

    async def hang_first_serial_read(char: MagicMock) -> bytes:
        uuid = mock_to_uuid[id(char)]
        call_counts[uuid] = call_counts.get(uuid, 0) + 1
        if uuid == SERIAL_NUMBER_CHARACTERISTIC and call_counts[uuid] == 1:
            await asyncio.sleep(999)
        return await original_read(char)

    mock_client.read_gatt_char = hang_first_serial_read

    with patch("yalexs_ble.lock.LOCK_INFO_TIMEOUT", 0.05):
        info = await lock.lock_info()

    assert info == LockInfo(
        manufacturer="Yale/August",
        model="ASL-03",
        serial="12345",
        firmware="2.0.0",
    )
    # The model landed on the first pass and is not read again.
    assert call_counts[MODEL_NUMBER_CHARACTERISTIC] == 1
    assert call_counts[SERIAL_NUMBER_CHARACTERISTIC] == 2


@pytest.mark.asyncio
async def test_lock_info_timeout_on_both_attempts_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both passes timing out degrades to the fallback with one warning."""
    lock, mock_client = _make_lock_with_mock_client()
    mock_to_uuid = mock_client._mock_to_uuid
    read_uuids: list[str] = []

    async def hang_forever(char: MagicMock) -> bytes:
        read_uuids.append(mock_to_uuid[id(char)])
        await asyncio.sleep(999)
        return b""  # unreachable

    mock_client.read_gatt_char = hang_forever

    with patch("yalexs_ble.lock.LOCK_INFO_TIMEOUT", 0.05):
        info = await lock.lock_info()

    assert info == LockInfo(
        manufacturer="Yale/August",
        model="",
        serial="aa:bb:cc:dd:ee:ff",
        firmware="Unknown",
    )
    # One read per pass proves the retry ran; the warning fires only once,
    # on the final pass.
    assert read_uuids == [MODEL_NUMBER_CHARACTERISTIC, MODEL_NUMBER_CHARACTERISTIC]
    warnings = [
        record
        for record in caplog.records
        if record.levelname == "WARNING" and "Lock info incomplete" in record.message
    ]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_lock_info_missing_characteristic() -> None:
    """Test lock_info skips missing characteristics instead of aborting."""
    lock, mock_client = _make_lock_with_mock_client()

    original_get = mock_client.services.get_characteristic

    def get_char_skip_serial(uuid: str) -> MagicMock | None:
        if uuid == SERIAL_NUMBER_CHARACTERISTIC:
            return None
        return original_get(uuid)

    mock_client.services.get_characteristic = get_char_skip_serial

    info = await lock.lock_info()

    assert info.manufacturer == "Yale/August"
    assert info.model == "ASL-03"
    assert info.serial == "aa:bb:cc:dd:ee:ff"
    assert info.firmware == "2.0.0"


@pytest.mark.asyncio
async def test_lock_info_reads_model_first() -> None:
    """Test that model is read first so it's available as early as possible."""
    lock, mock_client = _make_lock_with_mock_client()
    call_order: list[str] = []
    original_read = mock_client.read_gatt_char
    mock_to_uuid = mock_client._mock_to_uuid

    async def tracking_read(char: MagicMock) -> bytes:
        call_order.append(mock_to_uuid[id(char)])
        return await original_read(char)

    mock_client.read_gatt_char = tracking_read

    await lock.lock_info()

    assert call_order[0] == MODEL_NUMBER_CHARACTERISTIC


# --------------------------------------------------------------------------- #
# Typed poll waits
# --------------------------------------------------------------------------- #
# byte[1] carries the polled opcode and byte[4] the status type; byte[3] is the
# checksum and each frame sums to zero.
BATTERY_FRAME = bytes.fromhex("bb0200a50f00000079140000000000000200")
LOCK_FRAME = bytes.fromhex("bb02003c0200000003000000000000000200")
DOOR_FRAME = bytes.fromhex("bb0200122e00000001000000000000000200")
# Field-captured 0xAA acknowledgments; byte[4] echoes the operation byte.
LOCK_ACK = bytes.fromhex("aa0b00490000000000000000000000000200")
UNLOCK_ACK = bytes.fromhex("aa0a004a0000000000000000000000000200")
SECUREMODE_ACK = bytes.fromhex("aa0b00450400000000000000000000000200")


# A LOCK_EVENTS_UNREAD reply captured on 2026-07-26 from a Yale lock: 242 records.
DEPTH_FRAME = bytes.fromhex("bb02004609000000f2000000000000000200")
# Built to the same layout with 0xDEADBEEF in the count at byte[8:12].
NEGATIVE_DEPTH_FRAME = with_checksum("bb02000009000000efbeadde000000000200")
# The answer to status type 0x08, captured on 2026-07-26 from a Yale lock: the
# filler 0xDEADBEEF at byte[8:12].
LOCK_EVENTS_FRAME = bytes.fromhex("bb02000108000000efbeadde000000000200")
# Built: an RTC answer holding 2026-10-31 12:00 UTC, 1793448000 s, at byte[8:12].
RTC_FRAME = bb_frame(Commands.GETSTATUS.value, StatusType.RTC.value, 1793448000)


# Built GETLOG replies, each holding one activity record: byte[2] is the
# record index and byte[4] the record type. 0x80 ends the log; 0x20 is a door
# state change.
ACTIVITY_FRAME = with_checksum("bb2d00008000000000000000000000000000")
DOOR_ACTIVITY_FRAME = with_checksum("bb2d00002000000000010000000000000000")


# The host clock reads HOST_START at the start of a test on host_clock, and the
# monotonic clock runs MONOTONIC_BEHIND behind it, so a time taken from the
# wrong clock reads wrong.
HOST_START = 1000.0
MONOTONIC_BEHIND = 400.0
AT_HOST_START = ExchangeTimes(HOST_START, HOST_START)


@dataclass
class HostClock:
    """The host clock of a test on host_clock."""

    now: float = HOST_START
    # Calls a wait makes at their host time, in time order.
    due: list[tuple[float, Callable[[], None]]] = field(default_factory=list)

    def advance(self, delay: float) -> None:
        """Move the clock on by delay seconds, none for a delay below zero."""
        end = self.now + max(delay, 0.0)
        while self.due and self.due[0][0] <= end:
            self.now, call = self.due.pop(0)
            call()
        self.now = end


@pytest.fixture
def host_clock(monkeypatch: pytest.MonkeyPatch) -> HostClock:
    """Run the clocks that lock.py and session.py read from one HostClock.

    asyncio.sleep advances the clock by its delay without waiting.
    asyncio.wait with a timeout advances the clock by it without waiting; one without a
    timeout waits as asyncio.wait does.
    """
    clock = HostClock()
    monkeypatch.setattr("yalexs_ble.lock.time", lambda: clock.now)
    monkeypatch.setattr("yalexs_ble.session.time", lambda: clock.now)
    monkeypatch.setattr(
        "yalexs_ble.session.monotonic", lambda: clock.now - MONOTONIC_BEHIND
    )
    real_sleep = asyncio.sleep

    async def sleep(delay: float) -> None:
        clock.advance(delay)
        await real_sleep(0)

    real_wait = asyncio.wait

    async def wait(futures: Any, timeout: float | None = None, **kwargs: Any) -> Any:
        if timeout is None:
            return await real_wait(futures, **kwargs)
        clock.advance(timeout)
        return None

    monkeypatch.setattr("yalexs_ble.session.asyncio.sleep", sleep)
    monkeypatch.setattr("yalexs_ble.session.asyncio.wait", wait)
    return clock


def _connected_lock(
    state_callback: Callable[[Iterable[LockStateValue]], None] = lambda _: None,
) -> tuple[Lock, Session]:
    """A Lock wired to a real Session with pass-through crypto.

    The matcher is applied inside Session.execute, so pinning the wiring
    between a poll and its matcher needs a real session rather than a mock.
    """
    lock = _make_lock(state_callback)
    client = MagicMock(is_connected=True, disconnect=AsyncMock())
    session = Session(
        client,
        "mylock",
        asyncio.Lock(),
        set(),
        lock._failed_write_disconnects,
        lock._internal_state_callback,
    )
    session.decrypt = bytes  # type: ignore[method-assign, assignment]
    session.cipher_encrypt = MagicMock(update=bytes)
    lock.client = client
    lock.session = session
    lock.secure_session = MagicMock()
    return lock, session


def test_poll_response_matcher_takes_only_the_requested_subtype() -> None:
    """0xBB plus the polled opcode plus the byte[4] status type."""
    matches = _poll_response_matcher(Commands.GETSTATUS.value, StatusType.BATTERY.value)
    assert matches(BATTERY_FRAME)
    # Right opcode, wrong subtype.
    assert not matches(DOOR_FRAME)
    assert not matches(LOCK_FRAME)
    # Right opcode and subtype, but an acknowledgment rather than a response.
    assert not matches(with_checksum("aa02000f0f00000000000000000000000000"))
    # Wrong opcode.
    assert not matches(ACTIVITY_FRAME)


def test_poll_response_matcher_without_a_subtype_ignores_byte_four() -> None:
    """get_log's answer has a record type at byte[4], not a status type.

    So its matcher keys on the opcode alone and must accept any byte[4].
    """
    matches = _poll_response_matcher(Commands.GETLOG.value)
    assert matches(ACTIVITY_FRAME)
    assert matches(with_checksum("bb2d00002000000000000000000000000000"))
    # Still opcode-gated.
    assert not matches(BATTERY_FRAME)
    # An acknowledgment carries the request's own byte[4], which is zero for
    # this command and so reads as a lock operation record. Only the 0xBB check
    # keeps it from being returned as a record.
    assert not matches(with_checksum("aa2d00000000000000000000000000000000"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("poll", "stray", "stray_state", "answer", "expected"),
    [
        (
            "battery",
            DOOR_FRAME,
            DoorStatus.CLOSED,
            BATTERY_FRAME,
            BatteryState(5.241, 28),
        ),
        (
            "lock_status",
            BATTERY_FRAME,
            BatteryState(5.241, 28),
            LOCK_FRAME,
            LockStatus.UNLOCKED,
        ),
        # The door answer is CLOSED, not OPENED: DoorStatus.OPENED and
        # LockStatus.UNLOCKED are both 0x03, so the lock stray mis-parses to
        # exactly OPENED and an OPENED expectation would pass either way.
        ("door_status", LOCK_FRAME, LockStatus.UNLOCKED, DOOR_FRAME, DoorStatus.CLOSED),
        (
            "unread_event_count",
            LOCK_FRAME,
            LockStatus.UNLOCKED,
            DEPTH_FRAME,
            242,
        ),
    ],
)
async def test_a_poll_is_not_answered_by_a_frame_of_another_subtype(
    poll: str,
    stray: bytes,
    stray_state: LockStateValue,
    answer: bytes,
    expected: object,
) -> None:
    """A stray push arriving mid-poll does not resolve the wait.

    Every one of these strays is a valid frame that the untyped wait accepted
    as the poll's answer, so the poll's own parser read the wrong bytes: the
    door frame answering a battery poll is the recurring near-zero voltage
    seen in the field. The stray still reaches the state callback, which is
    where it belonged all along. Each answer decodes to a value its own stray
    cannot produce, so the returned value discriminates on its own.
    """
    emitted: list[list[LockStateValue]] = []
    lock, session = _connected_lock(lambda states: emitted.append(list(states)))

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(stray))
        # The stray must not have answered the poll.
        assert session._notify_future is not None
        session._notify(0, bytearray(answer))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)

    assert await getattr(lock, poll)() == expected
    # The stray was decoded as what it is, on the path it belonged on.
    assert [stray_state] in emitted


def _built_depth_frame(count: int) -> bytes:
    """Build a LOCK_EVENTS_UNREAD reply to DEPTH_FRAME's layout, count at [8:12]."""
    return with_checksum(
        "bb02000009000000"
        + count.to_bytes(4, "little", signed=True).hex()
        + "000000000200"
    )


_BUILT_COUNTS = (0, 1023, 1024, 1025, 1500, 0x7FFFFFFF, -1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame", "unread"),
    [
        (DEPTH_FRAME, 242),
        *((_built_depth_frame(count), count) for count in _BUILT_COUNTS),
        (NEGATIVE_DEPTH_FRAME, -559038737),
    ],
    ids=["captured", *(str(count) for count in _BUILT_COUNTS), "top-bit-set"],
)
async def test_unread_event_count_returns_the_signed_four_byte_count(
    frame: bytes, unread: int
) -> None:
    """The LOCK_EVENTS_UNREAD poll returns [8:12] signed, as read, from one request."""
    lock, session = _connected_lock()

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(frame))

    write = AsyncMock(side_effect=deliver)
    session.client.write_gatt_char = write

    assert await lock.unread_event_count() == unread
    (write_call,) = write.await_args_list
    written = write_call.args[1]
    assert (written[0x01], written[0x04]) == (
        Commands.GETSTATUS.value,
        StatusType.LOCK_EVENTS_UNREAD.value,
    )


@pytest.mark.asyncio
async def test_an_unsolicited_count_reply_answers_no_other_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A count reply during a battery poll ends no wait and publishes nothing."""
    emitted: list[list[LockStateValue]] = []
    lock, session = _connected_lock(lambda states: emitted.append(list(states)))

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(DEPTH_FRAME))
        assert session._notify_future is not None
        session._notify(0, bytearray(BATTERY_FRAME))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)

    with caplog.at_level(logging.INFO, logger="yalexs_ble.lock"):
        assert await lock.battery() == BatteryState(5.241, 28)

    assert emitted == [[BatteryState(5.241, 28)]]
    assert "Unknown state" not in caplog.text


@pytest.mark.asyncio
async def test_unread_event_count_requires_a_connection() -> None:
    """Reading the count from a disconnected lock raises."""
    with pytest.raises(DisconnectedError):
        await _make_lock().unread_event_count()


@pytest.mark.asyncio
async def test_a_get_log_is_not_answered_by_a_status_frame() -> None:
    """get_log matches on the opcode alone, so a status push does not answer it."""
    emitted: list[list[LockStateValue]] = []
    lock, session = _connected_lock(lambda states: emitted.append(list(states)))

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(LOCK_FRAME))
        assert session._notify_future is not None
        session._notify(0, bytearray(DOOR_ACTIVITY_FRAME))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)

    assert await lock.get_log() == DOOR_ACTIVITY_FRAME
    assert emitted == [[LockStatus.UNLOCKED]]


GET_200_PIN = bytes.fromhex("bb39004ec800135790ffffffff0000000000")
GET_200_EMPTY = bytes.fromhex("bb39004bc800ffffffffffffff0000000000")
GET_1_NOSPACE = bytes.fromhex("bb3900000100000000000000000000070000")
# A constructed UnityGetKeyCode reply for an empty slot 0.
GET_0_EMPTY = bytes.fromhex("bb3900000000ffffffffffffff0000000000")


def _result(opcode: int, error: int = 0, slot: int = 0) -> bytes:
    """A synthetic 0xBB result frame (checksum not needed by the stub session)."""
    frame = bytearray(18)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04:0x06] = slot.to_bytes(2, "little")
    frame[0x0F] = error
    return bytes(frame)


def _reply(command: bytearray, error: int | None = None) -> bytes:
    """A constructed 0xBB reply holding the command's bytes 4 to 15.

    A given error replaces byte 15.
    """
    frame = bytearray(18)
    frame[0x00] = 0xBB
    frame[0x01] = command[0x01]
    frame[0x04:0x10] = command[0x04:0x10]
    if error is not None:
        frame[0x0F] = error
    return bytes(frame)


class _KeycodeSession:
    """Session stand-in that records commands and replays canned frames.

    An int or None in responses stands for _reply(command, response). Each replayed
    frame is asserted to pass the command's matcher.
    """

    def __init__(self, responses: list[bytes | int | None]) -> None:
        self.sent: list[bytearray] = []
        self.matchers: list[Callable[[bytes], bool]] = []
        self.responses = responses

    build_command = Session.build_command

    async def execute(
        self,
        command: bytearray,
        command_name: str,
        response_matcher: Callable[[bytes], bool],
    ) -> bytes:
        self.sent.append(command)
        self.matchers.append(response_matcher)
        response = self.responses.pop(0)
        if not isinstance(response, bytes):
            response = _reply(command, response)
        assert response_matcher(response)
        return response


def _keycode_lock(
    responses: list[bytes | int | None],
) -> tuple[Lock, _KeycodeSession]:
    session = _KeycodeSession(responses)
    lock = _make_lock()
    lock.session = session  # type: ignore[assignment]
    lock.secure_session = MagicMock()
    lock.client = MagicMock(is_connected=True)
    return lock, session


SET_KEYCODE_STEPS = (0x27, 0x2B, 0x2C)


@pytest.mark.asyncio
async def test_get_keycode_decodes_the_pin() -> None:
    lock, session = _keycode_lock([GET_200_PIN])
    assert await lock.get_keycode(200) == "135790"
    cmd = session.sent[0]
    assert cmd[0x01] == Commands.KEYCODE_GET.value
    assert cmd[0x04:0x06] == bytes.fromhex("c800")


@pytest.mark.asyncio
async def test_get_keycode_empty_slot_is_none() -> None:
    lock, _ = _keycode_lock([GET_200_EMPTY])
    assert await lock.get_keycode(200) is None


@pytest.mark.asyncio
async def test_get_keycode_reports_the_lock_error() -> None:
    lock, _ = _keycode_lock([GET_1_NOSPACE])
    with pytest.raises(KeycodeError) as exc_info:
        await lock.get_keycode(1)
    assert exc_info.value.error == OperationError.KEYCODE_NOSPACE
    assert exc_info.value.command is Commands.KEYCODE_GET


@pytest.mark.asyncio
async def test_clear_keycode_keeps_an_unknown_error_as_an_int() -> None:
    lock, _ = _keycode_lock([0x7F])
    with pytest.raises(KeycodeError) as exc_info:
        await lock.clear_keycode(5)
    assert exc_info.value.command is Commands.KEYCODE_CLEAR
    assert exc_info.value.error == 0x7F
    assert not isinstance(exc_info.value.error, OperationError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pin", "key"),
    [
        pytest.param(None, b"\xff" * 7, id="no-pin"),
        pytest.param("135790", bytes.fromhex("135790ffffffff"), id="pin"),
    ],
)
async def test_clear_keycode_command_layout(pin: str | None, key: bytes) -> None:
    lock, session = _keycode_lock([0])
    await lock.clear_keycode(0x01C8, pin)
    cmd = session.sent[0]
    assert cmd[0x01] == Commands.KEYCODE_CLEAR.value
    assert cmd[0x04:0x0B] == key
    assert (cmd[0x0B], cmd[0x0C], cmd[0x0D]) == (0xC8, 0x00, 0x01)
    assert cmd[0x10] == 0x02


@pytest.mark.asyncio
async def test_set_keycode_runs_set_access_commit_in_order() -> None:
    lock, session = _keycode_lock([0] * len(SET_KEYCODE_STEPS))
    await lock.set_keycode(200, "135790")
    set_, access, commit = session.sent
    assert [c[0x01] for c in session.sent] == list(SET_KEYCODE_STEPS)
    assert set_[0x04:0x0B] == bytes.fromhex("135790ffffffff")
    assert set_[0x0C] == 0x00
    assert access[0x04:0x0C] == bytes(8)
    assert access[0x0C] == 0x80
    assert access[0x0D] == 0x00
    assert access[0x0E:0x10] == bytes(2)
    assert commit[0x04:0x0B] == bytes.fromhex("135790ffffffff")
    assert (commit[0x0B], commit[0x0C], commit[0x0D]) == (200, 0x00, 0x00)


@pytest.mark.asyncio
async def test_set_keycode_odd_length_pin_and_high_slot() -> None:
    lock, session = _keycode_lock([0] * len(SET_KEYCODE_STEPS))
    await lock.set_keycode(0x0102, "12345")
    assert session.sent[0][0x04:0x0B] == bytes.fromhex("12345fffffffff")
    assert (session.sent[2][0x0B], session.sent[2][0x0D]) == (0x02, 0x01)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "failing_step"),
    [(0x06, 0x2C), (0x39, 0x2C)],
)
async def test_set_keycode_stops_at_the_failing_step(
    error: int, failing_step: int
) -> None:
    steps = SET_KEYCODE_STEPS
    responses: list[bytes | int | None] = [
        error if op == failing_step else 0
        for op in steps[: steps.index(failing_step) + 1]
    ]
    lock, session = _keycode_lock(responses)
    with pytest.raises(KeycodeError) as exc_info:
        await lock.set_keycode(251, "1234")
    assert exc_info.value.error == error
    assert exc_info.value.command is Commands(failing_step)
    assert session.sent[-1][0x01] == failing_step
    assert len(session.sent) == steps.index(failing_step) + 1


@pytest.mark.asyncio
async def test_set_keycode_ignores_byte_15_of_the_set_and_access_replies() -> None:
    lock, session = _keycode_lock([0x07, 0x07, 0])
    await lock.set_keycode(200, "135790")
    assert [c[0x01] for c in session.sent] == list(SET_KEYCODE_STEPS)


@pytest.mark.asyncio
@pytest.mark.parametrize("slot", [-1, 0x10000])
async def test_keycode_slot_validation(slot: int) -> None:
    lock, session = _keycode_lock([])
    for call in (
        lock.get_keycode(slot),
        lock.clear_keycode(slot),
        lock.set_keycode(slot, "1234"),
        lock.set_keycode_schedule(slot),
    ):
        with pytest.raises(ValueError, match=r"slot out of range \(0 to 0xFFFF\)"):
            await call
    assert session.sent == []


@pytest.mark.asyncio
async def test_keycode_slot_0_reaches_the_lock() -> None:
    lock, session = _keycode_lock([GET_0_EMPTY, 0, 0, 0, 0, 0])
    assert await lock.get_keycode(0) is None
    await lock.clear_keycode(0)
    await lock.set_keycode(0, "1234")
    await lock.set_keycode_schedule(0)
    get, clear, _set, _access, commit, schedule = session.sent
    assert get[0x04:0x06] == bytes(2)
    assert (clear[0x0B], clear[0x0D]) == (0, 0)
    assert (commit[0x0B], commit[0x0D]) == (0, 0)
    assert schedule[0x0E:0x10] == bytes(2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("slot", "kwargs", "expected"),
    [
        pytest.param(12, {}, (0xFF, 0x0C, 0x00), id="all-types"),
        pytest.param(0x01C8, {}, (0xFF, 0xC8, 0x01), id="two-byte-slot"),
        pytest.param(12, {"credential_type": 0x00}, (0x00, 0x0C, 0x00), id="pin"),
    ],
)
async def test_set_keycode_schedule_command_layout(
    slot: int, kwargs: dict[str, int], expected: tuple[int, int, int]
) -> None:
    lock, session = _keycode_lock([None])
    await lock.set_keycode_schedule(slot, **kwargs)
    (cmd,) = session.sent
    assert cmd[0x01] == Commands.KEYCODE_ACCESS.value
    assert cmd[0x04:0x0C] == bytes(8)
    assert cmd[0x0C] == 0x80
    assert (cmd[0x0D], cmd[0x0E], cmd[0x0F]) == expected
    assert cmd[0x10] == 0x02


@pytest.mark.asyncio
async def test_set_keycode_schedule_completes_on_the_matching_reply() -> None:
    lock, session = _keycode_lock([None])
    await lock.set_keycode_schedule(0x0102)
    (matches,) = session.matchers
    reply = _reply(session.sent[0])
    for offset in (0x04, 0x0C, 0x0E, 0x0F):
        assert not matches(_changed(reply, offset))
    assert matches(_changed(reply, 0x0D))


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_type", [-1, 0x100])
async def test_credential_type_validation(credential_type: int) -> None:
    lock, session = _keycode_lock([])
    with pytest.raises(ValueError, match="Credential type"):
        await lock.set_keycode_schedule(1, credential_type)
    assert session.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("pin", ["", "12a4", "123456789012345", "12 4", "١٢٣٤"])
async def test_keycode_pin_validation(pin: str) -> None:
    lock, session = _keycode_lock([])
    for call in (lock.set_keycode(1, pin), lock.clear_keycode(1, pin)):
        with pytest.raises(ValueError, match="PIN must be"):
            await call
    assert session.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("get_keycode", (1,)),
        ("clear_keycode", (1,)),
        ("set_keycode", (1, "1234")),
        ("set_keycode_schedule", (1,)),
        ("get_parameter", (0xB2,)),
        ("set_parameter", (0xB2, 30)),
        ("get_status", (0x0A,)),
        ("sync_rtc", ()),
        ("set_rtc", (1003,)),
        ("set_timezone_info", (bytes(12),)),
        ("get_unity_parameter", (0x01,)),
        ("set_unity_parameter", (0x0D, 0xFF)),
    ],
)
async def test_lock_commands_require_a_connection(
    method: str, args: tuple[object, ...]
) -> None:
    lock = _make_lock()
    with pytest.raises(DisconnectedError):
        await getattr(lock, method)(*args)


def test_encode_decode_keycode_pin() -> None:
    assert util.encode_keycode_pin("135790") == bytes.fromhex("135790ffffffff")
    assert util.encode_keycode_pin("12345") == bytes.fromhex("12345fffffffff")
    assert util.encode_keycode_pin("0" * 14) == bytes(7)
    assert util.decode_keycode_pin(bytes.fromhex("135790ffffffff")) == "135790"
    assert util.decode_keycode_pin(bytes.fromhex("12345fffffffff")) == "12345"
    assert util.decode_keycode_pin(b"\xff" * 7) is None
    assert util.decode_keycode_pin(bytes(7)) == "0" * 14
    for malformed in ("1a23ffffffffff", "12f4ffffffffff", "aaaaaaaaaaaaaa"):
        with pytest.raises(ValueError, match="Malformed PIN"):
            util.decode_keycode_pin(bytes.fromhex(malformed))


def _keycode_command(opcode: int, key: str = "135790", slot: int = 200) -> bytearray:
    """A constructed keycode command for one opcode.

    A Get holds the slot at 4 and 5, and an Access holds 0x80 at 12. A Set, Commit
    or Clear holds the key at 4 to 10 and the slot at 11 and 13.
    """
    command = Session.build_command(MagicMock(), opcode)
    if opcode == Commands.KEYCODE_GET.value:
        command[0x04:0x06] = slot.to_bytes(2, "little")
    elif opcode == Commands.KEYCODE_ACCESS.value:
        command[0x0C] = 0x80
    else:
        command[0x04:0x0B] = util.encode_keycode_pin(key)
        command[0x0B] = slot & 0xFF
        command[0x0D] = slot >> 8
    return command


def _changed(frame: bytes, offset: int) -> bytes:
    changed = bytearray(frame)
    changed[offset] ^= 0x01
    return bytes(changed)


@pytest.mark.parametrize(
    ("opcode", "differing_offsets", "ignored_offsets"),
    [
        pytest.param(
            Commands.KEYCODE_SET.value,
            (0x04, 0x06),
            (0x0A, 0x0B, 0x0C, 0x0D),
            id="Set-pin",
        ),
        pytest.param(
            Commands.KEYCODE_ACCESS.value,
            (0x04, 0x0C),
            (0x0D, 0x0E),
            id="Access-schedule",
        ),
        pytest.param(
            Commands.KEYCODE_COMMIT.value, (0x0B, 0x0C, 0x0D), (0x04,), id="Commit"
        ),
        pytest.param(Commands.KEYCODE_GET.value, (0x04, 0x05), (0x06,), id="Get-slot"),
        pytest.param(Commands.KEYCODE_CLEAR.value, (), (0x04, 0x0B, 0x0D), id="Clear"),
    ],
)
def test_keycode_reply_matcher_compares_the_command_fields(
    opcode: int, differing_offsets: tuple[int, ...], ignored_offsets: tuple[int, ...]
) -> None:
    command = _keycode_command(opcode)
    matches = _keycode_reply_matcher(command)
    reply = _reply(command)
    assert matches(reply)
    for offset in differing_offsets:
        assert not matches(_changed(reply, offset))
    for offset in ignored_offsets:
        assert matches(_changed(reply, offset))
    assert not matches(bytes([0xAA]) + reply[1:])
    assert not matches(reply[:15])
    other_opcode = Commands.KEYCODE_SET.value
    if opcode == other_opcode:
        other_opcode = Commands.KEYCODE_CLEAR.value
    assert not matches(bytes([0xBB, other_opcode]) + reply[2:])


@pytest.mark.parametrize(
    ("key", "taken"),
    [
        pytest.param("1234f000000000", True, id="same-digits-other-padding"),
        pytest.param("1234a5ffffffff", True, id="digits-end-at-0xA"),
        pytest.param("1235ffffffffff", False, id="other-pin"),
        pytest.param("12345fffffffff", False, id="longer-pin"),
        pytest.param("123fffffffffff", False, id="shorter-pin"),
        pytest.param("f1234fffffffff", False, id="no-digits"),
    ],
)
def test_keycode_set_matcher_compares_the_pin_digits(key: str, taken: bool) -> None:
    command = _keycode_command(Commands.KEYCODE_SET.value, key="1234")
    reply = bytearray(_reply(command))
    reply[0x04:0x0B] = bytes.fromhex(key)
    assert _keycode_reply_matcher(command)(bytes(reply)) is taken


def test_keycode_get_matcher_takes_the_captured_replies_for_its_slot() -> None:
    matches = _keycode_reply_matcher(_keycode_command(Commands.KEYCODE_GET.value))
    assert matches(GET_200_PIN)
    assert matches(GET_200_EMPTY)
    assert not matches(GET_1_NOSPACE)
    assert not matches(bytes.fromhex("aa39004ec800000000000000000000000200"))


@pytest.mark.parametrize(
    "frame",
    [
        # Constructed keycode and activity log frames on either flag, and the captured
        # settings frames and Unity acknowledgments.
        *(
            bytes([flag]) + _result(opcode, 0x06, 200)[1:]
            for opcode in (0x27, 0x28, 0x2B, 0x2C, 0x39, 0x2D)
            for flag in (0xBB, 0xAA)
        ),
        SETTINGS_READ_ACK,
        SETTINGS_READ_RESPONSE,
        SETTINGS_WRITE_ACK,
        SETTINGS_WRITE_RESPONSE,
        UNITY_READ_ACK,
        UNITY_WRITE_ACK,
    ],
    ids=bytes.hex,
)
def test_no_state_frames_produce_no_state(frame: bytes) -> None:
    received: list[object] = []
    lock = _make_lock(received.append)
    assert lock._parse_state(frame) == ()
    lock._internal_state_callback(frame)
    assert received == []


@pytest.mark.parametrize(
    "frame",
    [
        RTC_FRAME,
        LOCK_EVENTS_FRAME,
    ],
    ids=bytes.hex,
)
def test_undecoded_status_frames_produce_no_state(
    frame: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    received: list[object] = []
    lock = _make_lock(received.append)
    assert lock._parse_state(frame) == ()
    with caplog.at_level(logging.INFO, logger="yalexs_ble.lock"):
        lock._internal_state_callback(frame)
    assert received == []
    assert "Unknown state" not in caplog.text


# GetLog replies captured from a Yale lock: a LockOperation (0x00) record and
# the GetLogError (0x80) that ends the log.
KEYPAD_LOCK_BUTTON = bytes.fromhex("bb2d0056000b0500a0a176a3df14194a0200")
END_OF_LOG = bytes.fromhex("bb2d00de800200009aa176a3a8a176a30200")


def test_op_code_refuses_a_value_that_is_not_an_int() -> None:
    """Only an int becomes an UNKNOWN member; anything else is a ValueError."""
    with pytest.raises(ValueError, match="not a valid OpCode"):
        OpCode("0x0D")


def test_op_code_holds_the_vendor_table() -> None:
    """OpCode holds the vendor's opCode table, with no member for 0x0D or 0x16."""
    assert {member.name: member.value for member in OpCode} == {
        "DOOR_STATE_CHANGED": 0x00,
        "DOOR_MANUAL_STATE_CHANGE": 0x01,
        "KNOCK_RECEIVED": 0x02,
        "BLUETOOTH_RECEIVED": 0x03,
        "ANOMALY": 0x04,
        "AUTO_RELOCK": 0x05,
        "AUTO_RETRY": 0x06,
        "OVER_TEMP": 0x07,
        "BURN_IN": 0x08,
        "HOME_KIT": 0x09,
        "Z_WAVE": 0x0A,
        "ONE_TOUCH": 0x0B,
        "INSIDE_BUTTON": 0x0C,
        "DOOR_SENSE": 0x0E,
        "LOW_BAT_AUTO_UNLOCK": 0x0F,
        "ESCAPE_UNLOCK": 0x10,
        "UWB": 0x11,
        "EXTERNAL_MODULE_OPERATION": 0x12,
        "SHABBAT_MODE": 0x13,
        "SCHEDULED_OPERATION": 0x14,
        "MATTER": 0x15,
        "DOUBLE_PRESS": 0x17,
        "ALIRO": 0x18,
        "UNDEFINED": 0xFF,
    }
    # A plain Enum, so DOOR_STATE_CHANGED (0) is truthy like every other member.
    assert all(OpCode)
    assert "OpCode" in yalexs_ble.__all__


def test_log_type_get_log_error_is_the_log_type_of_the_get_log_error() -> None:
    """The package exports LOG_TYPE_GET_LOG_ERROR, byte[4] of a GetLogError reply."""
    assert yalexs_ble.LOG_TYPE_GET_LOG_ERROR == END_OF_LOG[0x04] == 0x80
    assert "LOG_TYPE_GET_LOG_ERROR" in yalexs_ble.__all__


def test_the_dirty_bit_is_set_in_a_racing_reply_and_clear_at_the_logs_end() -> None:
    """The package exports GET_LOG_ERROR_DIRTY_BIT, bit 3 of a GetLogError's byte[5]."""
    # A GetLogError captured from a Yale lock, answering a GetLog that raced the
    # lock's write of a door record.
    racing = bytes.fromhex("bb2d00f0800a0000c542dd6ac542dd6a0200")
    assert racing[0x05] & yalexs_ble.GET_LOG_ERROR_DIRTY_BIT
    assert not END_OF_LOG[0x05] & yalexs_ble.GET_LOG_ERROR_DIRTY_BIT
    assert "GET_LOG_ERROR_DIRTY_BIT" in yalexs_ble.__all__


@pytest.mark.asyncio
async def test_get_log_sends_getlog_and_returns_the_matched_reply() -> None:
    """One GETLOG is sent and the reply its matcher takes is returned unchanged."""
    lock, session = _keycode_lock([KEYPAD_LOCK_BUTTON])
    assert await lock.get_log() is KEYPAD_LOCK_BUTTON
    assert [command[0x01] for command in session.sent] == [Commands.GETLOG.value]


@pytest.mark.asyncio
async def test_get_log_requires_a_connection() -> None:
    """Reading a record from a disconnected lock raises."""
    with pytest.raises(DisconnectedError):
        await _make_lock().get_log()


def test_ack_matcher_matches_only_the_written_operation() -> None:
    """The ack matcher keys on 0xAA + the written opcode + operation byte."""
    matches = _ack_matcher(0x0B, 0x04)

    assert matches(SECUREMODE_ACK)
    assert not matches(LOCK_ACK)  # same opcode, plain-lock operation byte
    assert not matches(UNLOCK_ACK)
    # An op-response (0xBB), not an acknowledgment.
    assert not matches(bytes.fromhex("bb0b00450400000000000000000000000200"))


def test_operation_response_matcher_matches_only_its_opcode() -> None:
    """The op-response matcher keys on 0xBB + the sent opcode, full length."""
    matches = _operation_response_matcher(0x0A)

    # An 18-byte 0xBB 0x0A op-response.
    assert matches(bytes.fromhex("bb0a00000000000000000000000000000200"))
    # Wrong opcode (0x0B).
    assert not matches(bytes.fromhex("bb0b00000000000000000000000000000200"))
    # An acknowledgment (0xAA), not an op-response.
    assert not matches(bytes.fromhex("aa0a00000000000000000000000000000200"))
    # Truncated: byte[15] (the result) is not present.
    assert not matches(bytes.fromhex("bb0a0000000000000000"))


def test_response_matcher_takes_only_a_response_frame_with_its_opcode() -> None:
    """Row 37. With magic not given, the matcher takes 0xBB and the opcode only."""
    matches = response_matcher(0x0A)

    assert matches(with_checksum("bb0a00000000000000000000000000000200"))
    assert matches(bytes.fromhex("bb0a"))
    assert not matches(with_checksum("aa0a00000000000000000000000000000200"))
    assert not matches(with_checksum("ee0a00000000000000000000000000000200"))
    assert not matches(with_checksum("bb0b00000000000000000000000000000200"))
    assert not matches(bytes.fromhex("bb"))


@pytest.mark.parametrize("min_length", [2, 16, RESPONSE_FRAME_LEN])
def test_response_matcher_takes_a_frame_of_at_least_its_least_length(
    min_length: int,
) -> None:
    """Row 37. A frame one byte shorter than min_length is not taken."""
    matches = response_matcher(0x0A, min_length=min_length)
    frame = with_checksum("bb0a00000000000000000000000000000200")

    assert matches(frame[:min_length])
    assert not matches(frame[: min_length - 1])


@pytest.mark.parametrize(
    ("field", "taken", "refused"),
    [
        pytest.param(
            {"value": 0x0F},
            ["bb0200000f", "bb0200000fff"],
            ["bb0200000e", "bb020000"],
            id="one-byte-at-byte-4",
        ),
        pytest.param(
            {"length": 2, "value": 0x1234},
            ["bb0200003412"],
            ["bb0200001234", "bb0200003413", "bb02000034"],
            id="two-bytes-little-endian-at-bytes-4-to-5",
        ),
        pytest.param(
            {"length": 2, "value": 0},
            ["bb0200000000"],
            ["bb02000000"],
            id="a-zero-field-cut-short-by-the-frame-end",
        ),
    ],
)
def test_response_matcher_takes_a_frame_whose_field_equals_the_value(
    field: dict[str, Any], taken: list[str], refused: list[str]
) -> None:
    """Row 38. The field must also be in the frame and equal the value."""
    matches = response_matcher(0x02, offset=0x04, **field)

    assert all(matches(bytes.fromhex(frame)) for frame in taken)
    assert not any(matches(bytes.fromhex(frame)) for frame in refused)


@pytest.mark.parametrize(
    ("magic", "taken"),
    [
        (Magic.ACKNOWLEDGE, {Magic.ACKNOWLEDGE}),
        ((Magic.ACKNOWLEDGE, Magic.RESPONSE), {Magic.ACKNOWLEDGE, Magic.RESPONSE}),
    ],
)
def test_response_matcher_takes_the_magic_it_is_given(
    magic: Magic | tuple[Magic, ...], taken: set[Magic]
) -> None:
    """Row 39. The matcher takes 0xAA, or 0xAA or 0xBB, at byte 0."""
    matches = response_matcher(0x10, magic=magic)

    assert {member for member in Magic if matches(bytes([member, 0x10]))} == taken


@pytest.mark.parametrize(
    ("refused", "accepted", "message"),
    [
        pytest.param(
            {"offset": 0x04},
            {"offset": 0x04, "value": 0},
            "Field needs both offset and value: offset 4, value None",
            id="an-offset-without-a-value",
        ),
        pytest.param(
            {"value": 0},
            {"offset": 0x04, "value": 0},
            "Field needs both offset and value: offset None, value 0",
            id="a-value-without-an-offset",
        ),
        pytest.param(
            {"length": 2},
            {"length": 1},
            "Field length needs offset and value: length 2",
            id="a-length-without-a-field",
        ),
        pytest.param(
            {"opcode": -1},
            {"opcode": 0},
            "Opcode is not an unsigned one-byte value (0 to 0xFF): -1",
            id="an-opcode-below-0",
        ),
        pytest.param(
            {"opcode": 0x100},
            {"opcode": 0xFF},
            "Opcode is not an unsigned one-byte value (0 to 0xFF): 256",
            id="an-opcode-above-0xff",
        ),
        pytest.param(
            {"magic": ()},
            {"magic": (Magic.RESPONSE,)},
            "Magic tuple is empty: ()",
            id="an-empty-magic-tuple",
        ),
        pytest.param(
            {"magic": [Magic.ACKNOWLEDGE, Magic.RESPONSE]},
            {"magic": (Magic.ACKNOWLEDGE, Magic.RESPONSE)},
            "Magic is not a Magic member or a tuple of members: "
            "[<Magic.ACKNOWLEDGE: 170>, <Magic.RESPONSE: 187>]",
            id="a-magic-list",
        ),
        pytest.param(
            {"magic": 0xBB},
            {"magic": Magic.RESPONSE},
            "Magic is not a Magic member or a tuple of members: 187",
            id="a-plain-int-equal-to-a-member",
        ),
        pytest.param(
            {"magic": 0x1BB},
            {"magic": Magic.RESPONSE},
            "Magic is not a Magic member or a tuple of members: 443",
            id="an-int-that-is-no-member",
        ),
        pytest.param(
            {"magic": (Magic.ACKNOWLEDGE, 0xBB)},
            {"magic": (Magic.ACKNOWLEDGE, Magic.RESPONSE)},
            "Magic is not a Magic member or a tuple of members: "
            "(<Magic.ACKNOWLEDGE: 170>, 187)",
            id="a-magic-tuple-holding-a-plain-int",
        ),
        pytest.param(
            {"offset": 0x04, "length": 0, "value": 0},
            {"offset": 0x04, "length": 1, "value": 0},
            "Field length is below 1: 0",
            id="a-length-below-1",
        ),
        pytest.param(
            {"offset": -1, "value": 0},
            {"offset": 0, "value": 0},
            "Field outside the frame's 18 bytes: offset -1, length 1",
            id="a-negative-offset",
        ),
        pytest.param(
            {"offset": 17, "length": 2, "value": 0},
            {"offset": 16, "length": 2, "value": 0},
            "Field outside the frame's 18 bytes: offset 17, length 2",
            id="a-field-ending-past-byte-18",
        ),
        pytest.param(
            {"offset": 0x04, "value": -1},
            {"offset": 0x04, "value": 0},
            "Field value is not an unsigned 1-byte value (0 to 0xFF): -1",
            id="a-value-below-0",
        ),
        pytest.param(
            {"offset": 0x04, "value": 0x100},
            {"offset": 0x04, "value": 0xFF},
            "Field value is not an unsigned 1-byte value (0 to 0xFF): 256",
            id="a-value-above-one-byte",
        ),
        pytest.param(
            {"offset": 0x04, "length": 2, "value": 0x10000},
            {"offset": 0x04, "length": 2, "value": 0xFFFF},
            "Field value is not an unsigned 2-byte value (0 to 0xFFFF): 65536",
            id="a-value-above-two-bytes",
        ),
        pytest.param(
            {"min_length": 1},
            {"min_length": 2},
            "Least frame length out of range (2 to 18): 1",
            id="a-min-length-below-2",
        ),
        pytest.param(
            {"offset": 0x04, "value": 0, "min_length": 4},
            {"offset": 0x04, "value": 0, "min_length": 5},
            "Least frame length out of range (5 to 18): 4",
            id="a-min-length-below-the-field-end",
        ),
        pytest.param(
            {"offset": 0, "value": 0xBB, "min_length": 1},
            {"offset": 0, "value": 0xBB, "min_length": 2},
            "Least frame length out of range (2 to 18): 1",
            id="a-min-length-below-2-with-a-field-at-byte-0",
        ),
        pytest.param(
            {"min_length": 19},
            {"min_length": 18},
            "Least frame length out of range (2 to 18): 19",
            id="a-min-length-above-18",
        ),
    ],
)
def test_response_matcher_refuses_a_call_formed_wrongly(
    refused: dict[str, Any], accepted: dict[str, Any], message: str
) -> None:
    """Row 48. Each case raises ValueError, and its boundary value builds a matcher."""
    with pytest.raises(ValueError) as excinfo:
        response_matcher(**{"opcode": 0x02, **refused})

    assert excinfo.type is ValueError
    assert str(excinfo.value) == message
    assert callable(response_matcher(**{"opcode": 0x02, **accepted}))


def test_response_matcher_with_a_field_at_byte_0_takes_a_frame_from_2_bytes() -> None:
    """Row 48. With no min_length, a field at byte 0 leaves the least length at 2."""
    matches = response_matcher(0x02, offset=0, value=0xBB)

    assert matches(bytes([0xBB, 0x02]))
    assert not matches(bytes([0xBB]))


@pytest.mark.parametrize(
    ("matches", "frame", "least"),
    [
        pytest.param(
            _parameter_response_matcher(Commands.READSETTING.value, 0x28),
            SETTINGS_READ_RESPONSE,
            12,
            id="parameter",
        ),
        pytest.param(
            _poll_response_matcher(Commands.GETSTATUS.value, StatusType.BATTERY.value),
            BATTERY_FRAME,
            5,
            id="poll",
        ),
        pytest.param(
            _poll_response_matcher(Commands.GETLOG.value),
            ACTIVITY_FRAME,
            5,
            id="poll-without-a-status-type",
        ),
        pytest.param(
            _operation_response_matcher(0x0A),
            with_checksum("bb0a00000000000000000000000000000200"),
            16,
            id="operation",
        ),
        pytest.param(_ack_matcher(0x0B, 0x04), SECUREMODE_ACK, 5, id="ack"),
        pytest.param(
            _first_reply_matcher(Commands.SETRTC.value),
            CLOCK_WRITE_ACK,
            2,
            id="first-reply",
        ),
        pytest.param(
            _keycode_reply_matcher(_keycode_command(Commands.KEYCODE_CLEAR.value)),
            with_checksum("bb2800000000000000000000000000000000"),
            16,
            id="keycode-reply",
        ),
    ],
)
def test_each_builder_takes_a_frame_from_its_least_length(
    matches: Callable[[bytes], bool], frame: bytes, least: int
) -> None:
    """Row 40. Each builder takes a frame of its least length, not one byte shorter."""
    assert matches(frame[:least])
    assert not matches(frame[: least - 1])


async def _spin_until(predicate: Callable[[], bool]) -> None:
    """Yield to the event loop until predicate() holds (bounded)."""
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition was never reached")


def _make_connected_lock_with_session(
    state_callback: Callable[[Iterable[LockStateValue]], None] = lambda _: None,
) -> Lock:
    """Connected Lock over a real Session: pass-through decrypt, real encryptor."""
    lock = _make_lock(state_callback)
    client = MagicMock()
    client.is_connected = True
    client.write_gatt_char = AsyncMock()
    client.disconnect = AsyncMock()
    lock.client = client
    lock.secure_session = MagicMock()
    session = Session(
        client,
        "mylock",
        asyncio.Lock(),
        set(),
        lock._failed_write_disconnects,
        lock._internal_state_callback,
    )
    session.cipher_encrypt = Cipher(
        algorithms.AES(bytes(16)),
        modes.CBC(bytes(16)),
    ).encryptor()
    lock.session = session
    return lock


# --------------------------------------------------------------------------- #
# Mechanical operations through the staged session wait
# --------------------------------------------------------------------------- #


def _ack_frame(opcode: int, operation_byte: int) -> bytes:
    """A 0xAA acknowledgment carrying an operation's opcode and operation byte."""
    frame = bytearray(0x12)
    frame[0x00] = 0xAA
    frame[0x01] = opcode
    frame[0x04] = operation_byte
    frame[0x10] = 0x02
    return with_checksum(frame.hex())


UNLATCH_ACK = _ack_frame(Commands.UNLOCK, UNLATCH_OPERATION_BYTE)


def _op_response_frame(opcode: int, result: int = OperationError.COMM_SUCCESS) -> bytes:
    """A 0xBB op-response carrying the operation result in byte[15]."""
    frame = bytearray(0x12)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x0F] = result
    return with_checksum(frame.hex())


async def _drive_operation(
    lock: Lock,
    op_attr: str,
    opcode: int,
    ack: bytes | None,
    before_ack: bytes | None = None,
    before_response: bytes | None = None,
    result: int = OperationError.COMM_SUCCESS,
    raises: type[Exception] | None = None,
) -> list[str]:
    """Run a force_* method, feeding its ack then op-response through notify.

    Returns the order of the write-success and result callbacks and the fed
    frames. Optional before_* frames must leave the stage they precede armed;
    result is the op-response's result byte. When raises is set the call must
    raise it; the events are returned either way.
    """
    session = lock.session
    assert session is not None
    events: list[str] = []

    async def feed() -> None:
        await _spin_until(lambda: session._ack_future is not None)
        if before_ack is not None:
            session._notify(0, bytearray(before_ack))
            assert session._ack_future is not None, "taken for the acknowledgment"
            await asyncio.sleep(0)
        if ack is not None:
            session._notify(0, bytearray(ack))
            assert session._ack_future is None, "the acknowledgment was not matched"
            events.append("ack")
            await asyncio.sleep(0)
        if before_response is not None:
            session._notify(0, bytearray(before_response))
            assert session._notify_future is not None, "taken for the op-response"
        session._notify(0, bytearray(_op_response_frame(opcode, result)))
        events.append("op_response")

    feeder = asyncio.create_task(feed())
    call = getattr(lock, op_attr)(
        write_success_callback=lambda: events.append("write_success"),
        result_callback=lambda succeeded: events.append(f"result {succeeded}"),
    )
    with pytest.raises(raises) if raises is not None else contextlib.nullcontext():
        await call
    await feeder
    return events


def test_parse_operation_ack_reports_no_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Operation acks (0xAA LOCK/UNLOCK) are recognized but carry no state."""
    states: list[list[LockStateValue]] = []
    lock = _make_lock(lambda s: states.append(list(s)))

    with caplog.at_level("INFO", logger="yalexs_ble.lock"):
        for frame in (LOCK_ACK, UNLOCK_ACK):
            result = lock._parse_state(frame)
            assert result is not None
            assert list(result) == []
            lock._internal_state_callback(frame)

    assert states == []  # the state callback was never invoked
    assert "Unknown state" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("op_attr", "opcode", "ack"),
    [
        ("force_lock", Commands.LOCK, LOCK_ACK),
        ("force_unlock", Commands.UNLOCK, UNLOCK_ACK),
        ("force_securemode", Commands.LOCK, SECUREMODE_ACK),
        ("force_unlatch", Commands.UNLOCK, UNLATCH_ACK),
    ],
    ids=["lock", "unlock", "securemode", "unlatch"],
)
async def test_force_operations_complete_on_ack_then_op_response(
    op_attr: str, opcode: int, ack: bytes
) -> None:
    """Each force_* sees write-success, matches its ack, and completes on the result."""
    lock = _make_connected_lock_with_session()
    events = await _drive_operation(lock, op_attr, opcode, ack)
    assert events == ["write_success", "ack", "result True", "op_response"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "succeeded"),
    [(OperationError.COMM_SUCCESS, True), (OperationError.MECH_POSITION, False)],
    ids=["success", "failure"],
)
async def test_the_result_callback_is_told_whether_the_op_response_reported_success(
    result: int, succeeded: bool
) -> None:
    """The result byte of the op-response decides what the result callback is told."""
    lock = _make_connected_lock_with_session()
    events = await _drive_operation(
        lock,
        "force_lock",
        Commands.LOCK,
        LOCK_ACK,
        result=result,
        raises=None if succeeded else OperationFailedError,
    )
    assert f"result {succeeded}" in events


@pytest.mark.asyncio
async def test_an_op_response_for_another_opcode_does_not_complete_the_wait() -> None:
    """Only the op-response carrying the sent opcode completes the wait."""
    lock = _make_connected_lock_with_session()
    foreign = _op_response_frame(Commands.UNLOCK, OperationError.MECH_POSITION)
    await _drive_operation(
        lock, "force_lock", Commands.LOCK, LOCK_ACK, before_response=foreign
    )


@pytest.mark.asyncio
async def test_a_door_push_does_not_answer_the_acknowledgment_stage() -> None:
    """A door push mid-operation leaves the acknowledgment stage armed."""
    states: list[list[LockStateValue]] = []
    lock = _make_connected_lock_with_session(lambda s: states.append(list(s)))
    await _drive_operation(
        lock, "force_lock", Commands.LOCK, LOCK_ACK, before_ack=DOOR_FRAME
    )
    assert states == [[DoorStatus.CLOSED]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wrapper", "force_attr", "target_status"),
    [
        ("securemode", "force_securemode", LockStatus.SECUREMODE),
        ("lock", "force_lock", LockStatus.LOCKED),
        ("unlock", "force_unlock", LockStatus.UNLOCKED),
    ],
    ids=["securemode", "lock", "unlock"],
)
@pytest.mark.parametrize("in_target_state", [False, True])
async def test_convenience_wrappers_run_the_operation_outside_the_target_state(
    wrapper: str, force_attr: str, target_status: LockStatus, in_target_state: bool
) -> None:
    """A wrapper runs its force_* unless the lock is already in the target state."""
    lock = _make_lock()
    current = target_status if in_target_state else LockStatus.UNKNOWN
    with (
        patch.object(lock, "lock_status", AsyncMock(return_value=current)),
        patch.object(lock, force_attr, AsyncMock()) as mock_force,
    ):
        await getattr(lock, wrapper)()
    assert mock_force.await_count == (0 if in_target_state else 1)


@pytest.mark.asyncio
async def test_public_unlatch_wrapper_runs_force_unlatch() -> None:
    """Lock.unlatch() always runs force_unlatch, without reading the status."""
    lock = _make_lock()
    with (
        patch.object(lock, "lock_status", AsyncMock()) as mock_status,
        patch.object(lock, "force_unlatch", AsyncMock()) as mock_force,
    ):
        await lock.unlatch()
    mock_force.assert_awaited_once()
    mock_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_unlatch_completes_without_an_acknowledgment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unlatch with no acknowledgment completes on its op-response and logs it."""
    lock = _make_connected_lock_with_session()
    with caplog.at_level("INFO", logger="yalexs_ble.session"):
        events = await _drive_operation(lock, "force_unlatch", Commands.UNLOCK, None)
    assert events == ["write_success", "result True", "op_response"]
    assert "completed on its op-response; no acknowledgment was received" in caplog.text


@pytest.mark.asyncio
async def test_force_unlatch_does_not_retry_a_raising_write() -> None:
    """A raising GATT write ends an unlatch as OperationIncompleteError."""
    lock = _make_connected_lock_with_session()
    assert lock.client is not None
    lock.client.write_gatt_char = AsyncMock(side_effect=BleakError("write failed"))

    with pytest.raises(OperationIncompleteError) as excinfo:
        await lock.force_unlatch()
    assert isinstance(excinfo.value.__cause__, BleakError)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("Commands", Commands),
        ("ExchangeTimes", ExchangeTimes),
        ("LEASE_MAX_TIME", LEASE_MAX_TIME),
        ("LEASE_WATCHDOG", LEASE_WATCHDOG),
        ("LeaseEndedError", LeaseEndedError),
        ("LeasedLock", LeasedLock),
        ("Magic", Magic),
        ("NotRunningError", NotRunningError),
        ("OperationFailedError", OperationFailedError),
        ("ResponseError", ResponseError),
        ("ResultUnknownError", ResultUnknownError),
        ("RtcWrite", RtcWrite),
        ("StatusReply", StatusReply),
        ("StatusType", StatusType),
        ("UnityParameterError", UnityParameterError),
        ("response_matcher", response_matcher),
    ],
)
def test_a_public_name_is_reachable_from_the_package_root(
    name: str, value: object
) -> None:
    """The name is exported from the package root."""
    assert getattr(yalexs_ble, name) is value
    assert name in yalexs_ble.__all__


@pytest.mark.asyncio
async def test_force_lock_failure_op_response_raises_operation_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A mechanical failure after write-success raises OperationFailedError.

    The frame logs at DEBUG and the error names the reported result.
    """
    lock = _make_connected_lock_with_session()
    session = lock.session
    assert session is not None

    async def feed() -> None:
        await _spin_until(lambda: session._ack_future is not None)
        session._notify(0, bytearray(LOCK_ACK))
        await asyncio.sleep(0)
        session._notify(
            0,
            bytearray(_op_response_frame(Commands.LOCK, OperationError.MECH_POSITION)),
        )

    feeder = asyncio.create_task(feed())
    with (
        caplog.at_level("DEBUG", logger="yalexs_ble.lock"),
        pytest.raises(OperationFailedError, match="MECH_POSITION") as excinfo,
    ):
        await lock.force_lock()
    await feeder
    assert excinfo.value.error is OperationError.MECH_POSITION
    assert _failure_log_levels(caplog) == ["DEBUG"]


@pytest.mark.asyncio
async def test_a_failure_after_our_op_response_logs_at_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A same-opcode failure handled right after our op-response logs at warning."""
    states: list[list[LockStateValue]] = []
    lock = _make_connected_lock_with_session(lambda s: states.append(list(s)))
    session = lock.session
    assert session is not None

    async def feed() -> None:
        await _spin_until(lambda: session._ack_future is not None)
        session._notify(0, bytearray(LOCK_ACK))
        await asyncio.sleep(0)
        session._notify(0, bytearray(_op_response_frame(Commands.LOCK)))
        session._notify(
            0,
            bytearray(_op_response_frame(Commands.LOCK, OperationError.MECH_POSITION)),
        )

    feeder = asyncio.create_task(feed())
    with caplog.at_level("DEBUG", logger="yalexs_ble.lock"):
        await lock.force_lock()
    await feeder
    assert _failure_log_levels(caplog) == ["WARNING"]
    assert states == [[LockStatus.JAMMED]]


@pytest.mark.asyncio
async def test_a_failure_after_an_op_response_during_the_write_logs_at_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Once the op-response landed during the write, a later failure is unsolicited."""
    lock = _make_connected_lock_with_session()
    session = lock.session
    assert session is not None

    async def _write(*args: object, **kwargs: object) -> None:
        session._notify(0, bytearray(_op_response_frame(Commands.LOCK)))

    def _on_write_success() -> None:
        session._notify(
            0,
            bytearray(_op_response_frame(Commands.LOCK, OperationError.MECH_POSITION)),
        )

    assert lock.client is not None
    lock.client.write_gatt_char = AsyncMock(side_effect=_write)
    with caplog.at_level("DEBUG", logger="yalexs_ble.lock"):
        await lock.force_lock(write_success_callback=_on_write_success)
    assert _failure_log_levels(caplog) == ["WARNING"]


def test_op_response_callback_fires_on_op_responses_not_acks() -> None:
    """op_response_callback fires for success and failure op-responses, not acks."""
    op_calls: list[int] = []
    lock = _make_lock(op_response_callback=lambda: op_calls.append(1))

    lock._parse_state(LOCK_ACK)
    lock._parse_state(UNLOCK_ACK)

    assert op_calls == []

    lock._parse_state(_op_response_frame(Commands.UNLOCK))
    lock._parse_state(_op_response_frame(Commands.UNLOCK, OperationError.MECH_POSITION))

    assert op_calls == [1, 1]


class _TwoChannelClient:
    """A connected client whose stop_notify ends a characteristic's notifications.

    A secure write is answered with 0x8B, and a stop_notify of the command session
    raises command_stop_notify_error when it is set. Writes, delivered frames and
    stop_notify calls are logged in events.
    """

    def __init__(self) -> None:
        self.is_connected = True
        self.command_stop_notify_error: Exception | None = None
        self.events: list[str] = []
        self.callbacks: dict[str, Callable[[int, bytearray], None]] = {}
        self.services = MagicMock(get_characteristic=lambda uuid: uuid)
        self.disconnect = AsyncMock()
        self.written = asyncio.Event()

    async def start_notify(
        self, char: str, callback: Callable[[int, bytearray], None]
    ) -> None:
        self.callbacks[char] = callback

    async def stop_notify(self, char: str) -> None:
        self.events.append(f"stop notify {char}")
        if char == READ_CHARACTERISTIC and self.command_stop_notify_error:
            raise self.command_stop_notify_error
        del self.callbacks[char]

    async def write_gatt_char(self, char: str, data: bytes, _response: bool) -> None:
        self.events.append(f"write {char}")
        self.written.set()
        if char == SECURE_WRITE_CHARACTERISTIC:
            reply = bytearray(data)
            reply[0x00] = 0x8B
            reply[0x0C:0x10] = util._security_checksum(reply).to_bytes(4, "little")
            asyncio.get_running_loop().call_soon(self.deliver, char, bytes(reply))

    def deliver(self, char: str, frame: bytes) -> None:
        """Deliver frame on the read characteristic paired with char, if notifying."""
        read = (
            SECURE_READ_CHARACTERISTIC
            if char == SECURE_WRITE_CHARACTERISTIC
            else READ_CHARACTERISTIC
        )
        if callback := self.callbacks.get(read):
            self.events.append(f"frame {frame[0x00]:02x} on {read}")
            callback(0, bytearray(frame))


async def _lock_on_two_channels() -> tuple[Lock, _TwoChannelClient]:
    """A connected secure Lock over a real Session and SecureSession, both notifying."""
    lock = _make_lock()
    client = _TwoChannelClient()
    lock.client = client
    lock.session = Session(
        client,
        "mylock",
        lock._lock,
        lock._disconnected_futures,
        lock._failed_write_disconnects,
        lock._internal_state_callback,
    )
    lock.secure_session = SecureSession(
        client,
        "mylock",
        lock._lock,
        lock._disconnected_futures,
        lock._failed_write_disconnects,
        1,
    )
    for session in (lock.session, lock.secure_session):
        session.cipher_encrypt = MagicMock(update=bytes)
        await session.start_notify()
    lock.is_secure = True
    return lock, client


@pytest.mark.asyncio
async def test_a_disconnect_lets_the_operation_in_flight_finish() -> None:
    """An operation waiting for its acknowledgment at a disconnect returns its result.

    The shutdown command is written after the operation's frames.
    """
    lock, client = await _lock_on_two_channels()
    assert lock.secure_session is not None
    shutdown_started = asyncio.Event()
    execute = lock.secure_session.execute

    async def shutdown(*args: Any) -> bytes:
        shutdown_started.set()
        return await execute(*args)

    results: list[bool] = []
    operation = asyncio.create_task(lock.force_lock(result_callback=results.append))
    await asyncio.wait_for(client.written.wait(), 1)
    with patch.object(lock.secure_session, "execute", shutdown):
        disconnect = asyncio.create_task(lock.disconnect())
        await asyncio.wait_for(shutdown_started.wait(), 1)

        client.deliver(WRITE_CHARACTERISTIC, LOCK_ACK)
        await asyncio.sleep(0)
        client.deliver(WRITE_CHARACTERISTIC, _op_response_frame(Commands.LOCK))
        await asyncio.wait_for(operation, 1)
        await asyncio.wait_for(disconnect, 1)

    assert results == [True]
    assert client.events == [
        f"write {WRITE_CHARACTERISTIC}",
        f"frame aa on {READ_CHARACTERISTIC}",
        f"frame bb on {READ_CHARACTERISTIC}",
        f"write {SECURE_WRITE_CHARACTERISTIC}",
        f"frame 8b on {SECURE_READ_CHARACTERISTIC}",
        f"stop notify {SECURE_READ_CHARACTERISTIC}",
        f"stop notify {READ_CHARACTERISTIC}",
    ]


@pytest.mark.asyncio
async def test_a_disconnect_sends_the_shutdown_once_and_stops_both_notifications() -> (
    None
):
    """A disconnect with no command in flight sends 0x05 once.

    It stops both sessions' notifications.
    """
    lock, client = await _lock_on_two_channels()

    await lock.disconnect()

    assert client.events.count(f"write {SECURE_WRITE_CHARACTERISTIC}") == 1
    assert not client.callbacks


@pytest.mark.asyncio
async def test_a_disconnect_of_a_lock_not_secure_stops_the_command_notifications() -> (
    None
):
    """A disconnect of a lock not secure stops the command session's notifications."""
    lock, client = await _lock_on_two_channels()
    lock.is_secure = False

    await lock.disconnect()

    assert client.events == [f"stop notify {READ_CHARACTERISTIC}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TimeoutError(), DisconnectedError("gone")])
async def test_a_failed_shutdown_stops_the_command_notifications(
    error: Exception,
) -> None:
    """A shutdown command that fails still stops the command session's notifications."""
    lock, client = await _lock_on_two_channels()
    assert lock.secure_session is not None

    with patch.object(lock.secure_session, "execute", AsyncMock(side_effect=error)):
        await lock.disconnect()

    assert client.events == [f"stop notify {READ_CHARACTERISTIC}"]


def _failures(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """Return the level and message of each "Failed" record."""
    return [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if "Failed" in record.getMessage()
    ]


@pytest.mark.asyncio
async def test_a_failed_stop_notify_after_the_shutdown_is_logged_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The command session's stop_notify failing after a shutdown is logged at DEBUG."""
    lock, client = await _lock_on_two_channels()
    client.command_stop_notify_error = TimeoutError("stop failed")

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.lock"):
        await lock.disconnect()

    assert _failures(caplog) == [
        (logging.DEBUG, "mylock: Failed to cleanly disconnect from lock: stop failed")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_error", [TimeoutError("stop failed"), BrokenPipeError("stop failed")]
)
async def test_a_failed_stop_notify_does_not_replace_a_failed_shutdown(
    caplog: pytest.LogCaptureFixture, stop_error: Exception
) -> None:
    """A failed shutdown is handled as such when stop_notify then fails too.

    The stop_notify failure is logged at DEBUG.
    """
    lock, client = await _lock_on_two_channels()
    assert lock.secure_session is not None
    client.command_stop_notify_error = stop_error
    failed_shutdown = AsyncMock(side_effect=YaleXSBLEError("no answer"))

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.lock"),
        patch.object(lock.secure_session, "execute", failed_shutdown),
    ):
        await lock.disconnect()

    assert _failures(caplog) == [
        (logging.DEBUG, "mylock: Failed to stop notify: stop failed"),
        (logging.DEBUG, "mylock: Failed to cleanly disconnect from lock: no answer"),
    ]


@pytest.mark.asyncio
async def test_a_disconnect_canceled_in_the_shutdown_stays_canceled() -> None:
    """A disconnect canceled in the shutdown stays canceled.

    The command session's stop_notify is not called, and no disconnect is requested.
    """
    lock, client = await _lock_on_two_channels()
    assert lock.secure_session is not None
    started = asyncio.Event()

    async def unanswered_shutdown(*_args: Any) -> None:
        started.set()
        await asyncio.Event().wait()

    with patch.object(lock.secure_session, "execute", unanswered_shutdown):
        disconnect = asyncio.create_task(lock.disconnect())
        await asyncio.wait_for(started.wait(), 1)
        disconnect.cancel()
        with pytest.raises(asyncio.CancelledError):
            await disconnect

    assert client.events == []
    client.disconnect.assert_not_awaited()


def _settings_frame(opcode: int, parameter: int, value: int) -> bytes:
    """Build the 0xBB settings response with the opcode, the id, and the value."""
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04] = parameter
    frame[0x08:0x0C] = value.to_bytes(4, "little")
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


def _unity_frame(opcode: int, parameter: int, value: int) -> bytes:
    """Build the 0xBB Unity reply with entry 0 set and entries 1 to 3 zero."""
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04:0x07] = bytes((parameter, value, 0))
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


def _answered_by(session: Session, *frames: bytes) -> AsyncMock:
    """Deliver frames on the notify path when the command is written."""

    async def deliver(*_args: object, **_kwargs: object) -> None:
        for frame in frames:
            session._notify(0, bytearray(frame))

    return AsyncMock(side_effect=deliver)


# The offset that makes sync_rtc write CLOCK_WRITE_TIME half a second after HOST_START,
# and what sync_rtc returns for that write when the lock answers at once.
CLOCK_WRITE_OFFSET = CLOCK_WRITE_TIME - HOST_START - 0.5
CLOCK_WRITE = RtcWrite(
    CLOCK_WRITE_TIME, ExchangeTimes(HOST_START + 0.5, HOST_START + 0.5)
)
# A constructed SetRTC 0xBB reply.
CLOCK_WRITE_RESPONSE = with_checksum("bb1000000000000000000000000000000000")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_notify_error", "shutdown_error", "logger", "logged"),
    [
        pytest.param(
            EOFError(),
            None,
            "yalexs_ble.session",
            "mylock: D-Bus stopping notify: EOFError",
            id="stop-notify-eof",
        ),
        pytest.param(
            BleakError(),
            None,
            "yalexs_ble.session",
            "mylock: Bleak error stopping notify: BleakError",
            id="stop-notify-bleak",
        ),
        pytest.param(
            None,
            TimeoutError(),
            "yalexs_ble.lock",
            "mylock: Failed to cleanly disconnect from lock: TimeoutError",
            id="shutdown-command-timeout",
        ),
        pytest.param(
            None,
            ResponseError("bad frame"),
            "yalexs_ble.lock",
            "mylock: Failed to cleanly disconnect from lock: bad frame",
            id="shutdown-command-library-error-with-message",
        ),
    ],
)
async def test_a_shutdown_step_that_fails_logs_its_cause(
    stop_notify_error: Exception | None,
    shutdown_error: Exception | None,
    logger: str,
    logged: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A disconnect logs a shutdown step's failure with its message or type name."""
    lock, session = _connected_lock()
    client = lock.client
    assert isinstance(client, MagicMock)
    client.start_notify = AsyncMock()
    client.stop_notify = AsyncMock(side_effect=stop_notify_error)
    await session.start_notify()
    lock.is_secure = True
    lock.secure_session = MagicMock(
        build_command=MagicMock(return_value=bytearray(RESPONSE_FRAME_LEN)),
        execute=AsyncMock(side_effect=shutdown_error, return_value=None),
        stop_notify=AsyncMock(),
    )

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble"):
        await lock.disconnect()

    assert (logger, logging.DEBUG, logged) in caplog.record_tuples


@pytest.mark.asyncio
async def test_a_wrong_reply_to_the_key_exchange_raises_auth_error_naming_the_command(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A key exchange answered by a frame other than 0x02 raises AuthError."""
    key = bytes(range(16))
    lock = Lock(
        lambda: BLEDevice("aa:bb:cc:dd:ee:ff", "lock", details=None),
        key.hex(),
        1,
        "mylock",
        lambda _: None,
    )
    # A constructed SEC_INITIALIZATION_RESPONSE, valid but not the key exchange reply.
    reply = bytearray(RESPONSE_FRAME_LEN)
    reply[0x00] = 0x04
    reply[0x0C:0x10] = util._security_checksum(reply).to_bytes(4, "little")
    encryptor = Cipher(algorithms.AES(key), modes.ECB()).encryptor()  # nosec
    on_air = encryptor.update(bytes(reply[0x00:0x10])) + bytes(reply[0x10:])
    client = MagicMock(is_connected=True, start_notify=AsyncMock())

    async def deliver(*_args: object, **_kwargs: object) -> None:
        notify = client.start_notify.call_args.args[1]
        notify(0, bytearray(on_air))

    client.write_gatt_char = AsyncMock(side_effect=deliver)

    with (
        patch("yalexs_ble.lock.establish_connection", AsyncMock(return_value=client)),
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.session"),
        pytest.raises(AuthError) as excinfo,
    ):
        await lock.connect()

    assert str(excinfo.value) == (
        "Authentication error: key or slot (key index) is incorrect: "
        f"unexpected response to SEC_MOBILE_TO_LOCK_KEY_EXCHANGE: {reply.hex()}"
    )
    assert any(
        record.levelno == logging.DEBUG
        and record.getMessage().startswith(
            "mylock: Writing command SEC_MOBILE_TO_LOCK_KEY_EXCHANGE to "
        )
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "cause"),
    [(BleakError(), "BleakError"), (BleakError("no link"), "no link")],
    ids=["no-message", "message"],
)
async def test_a_start_notify_that_fails_names_its_cause(
    error: BleakError, cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A start notify that fails logs its cause at DEBUG."""
    lock, session = _connected_lock()
    client = lock.client
    assert isinstance(client, MagicMock)
    client.start_notify = AsyncMock(side_effect=error)

    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.session"),
        pytest.raises(BleakError),
    ):
        await session.start_notify()

    assert (
        "yalexs_ble.session",
        logging.DEBUG,
        f"mylock: Failed to start notify: {cause}",
    ) in caplog.record_tuples


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "frames", "value", "states"),
    [
        pytest.param(
            "get_status",
            (StatusType.RTC,),
            [RTC_FRAME],
            StatusReply(1793448000, AT_HOST_START),
            [],
            id="status-rtc-answer",
        ),
        pytest.param(
            "get_status",
            (StatusType.LOCK_ONLY,),
            [
                bb_frame(
                    Commands.GETSTATUS.value,
                    StatusType.LOCK_ONLY.value,
                    value=LockStatus.LOCKED.value,
                )
            ],
            StatusReply(LockStatus.LOCKED.value, AT_HOST_START),
            [[LockStatus.LOCKED]],
            id="status-lock-only-answer",
        ),
        pytest.param(
            "unread_event_count",
            (),
            [DEPTH_FRAME],
            242,
            [],
            id="unread-event-count-answer",
        ),
        pytest.param(
            "get_status",
            (StatusType.RTC,),
            [
                # Constructed status push reporting UNLOCKED.
                with_checksum("bb0200000200000003000000000000000000"),
                RTC_FRAME,
            ],
            StatusReply(1793448000, AT_HOST_START),
            [[LockStatus.UNLOCKED]],
            id="status-push-of-another-type-first",
        ),
        pytest.param(
            "get_status",
            (0x08,),
            [LOCK_EVENTS_FRAME],
            StatusReply(3735928559, AT_HOST_START),
            [],
            id="status-filler-answer",
        ),
        pytest.param(
            "get_status",
            (StatusType.RTC,),
            [bb_frame(Commands.GETSTATUS.value, StatusType.RTC.value, 0x00000000)],
            StatusReply(0, AT_HOST_START),
            [],
            id="status-lowest-value",
        ),
        pytest.param(
            "get_status",
            (StatusType.RTC,),
            [bb_frame(Commands.GETSTATUS.value, StatusType.RTC.value, 0xFFFFFFFF)],
            StatusReply(4294967295, AT_HOST_START),
            [],
            id="status-highest-value",
        ),
        pytest.param(
            "sync_rtc",
            {"offset": CLOCK_WRITE_OFFSET},
            [CLOCK_WRITE_ACK],
            CLOCK_WRITE,
            [],
            id="clock-aa-frame",
        ),
        pytest.param(
            "sync_rtc",
            {"offset": CLOCK_WRITE_OFFSET},
            [CLOCK_WRITE_RESPONSE],
            CLOCK_WRITE,
            [],
            id="clock-bb-frame",
        ),
        pytest.param(
            "sync_rtc",
            {"offset": CLOCK_WRITE_OFFSET},
            [
                # Constructed status push reporting UNLOCKED.
                with_checksum("bb0200000200000003000000000000000000"),
                LOCK_ACK,
                CLOCK_WRITE_ACK,
            ],
            CLOCK_WRITE,
            [[LockStatus.UNLOCKED]],
            id="clock-status-push-and-another-ack-first",
        ),
        pytest.param(
            "set_timezone_info",
            (ZONE_PAYLOAD,),
            [ZONE_REPLY],
            ZONE_REPLY[0x04:0x10],
            [],
            id="zone-bb-frame",
        ),
        pytest.param(
            "set_timezone_info",
            (ZONE_PAYLOAD,),
            [ZONE_ACK, ZONE_REPLY],
            ZONE_REPLY[0x04:0x10],
            [],
            id="zone-ack-first",
        ),
        pytest.param(
            "set_timezone_info",
            (ZONE_PAYLOAD,),
            [CLOCK_WRITE_RESPONSE, ZONE_REPLY],
            ZONE_REPLY[0x04:0x10],
            [],
            id="zone-clock-reply-first",
        ),
    ],
)
@pytest.mark.usefixtures("host_clock")
async def test_a_command_that_moves_no_motor_completes_on_its_own_reply(
    method: str,
    args: tuple[object, ...] | dict[str, float],
    frames: list[bytes],
    value: object,
    states: list[list[LockStateValue]],
) -> None:
    """The command completes on its own reply and not on a frame of another command."""
    received: list[list[LockStateValue]] = []
    lock, session = _connected_lock(lambda s: received.append(list(s)))
    session.client.write_gatt_char = _answered_by(session, *frames)

    assert await call_method(lock, method, args) == value
    assert received == states


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "frames", "value", "states"),
    [
        pytest.param(
            "get_parameter",
            (0x28,),
            [SETTINGS_READ_ACK, SETTINGS_READ_RESPONSE],
            0x07080708,
            [],
            id="read-ack-then-answer",
        ),
        pytest.param(
            "set_parameter",
            (0x28, 0x005A005A),
            [
                SETTINGS_WRITE_ACK,
                _settings_frame(Commands.WRITESETTING.value, 0x28, value=5),
            ],
            5,
            [],
            id="write-ack-then-answer-reporting-another-value",
        ),
        pytest.param(
            "get_parameter",
            (0xB2,),
            [_settings_frame(Commands.READSETTING.value, 0xB2, value=30)],
            30,
            [],
            id="read-lone-answer",
        ),
        pytest.param(
            "get_parameter",
            (0xB2,),
            [
                _settings_frame(Commands.READSETTING.value, 0x84, value=4000),
                _settings_frame(Commands.READSETTING.value, 0xB2, value=30),
            ],
            30,
            [],
            id="read-answer-for-another-id-first",
        ),
        pytest.param(
            "get_parameter",
            (0xB2,),
            [
                LOCK_FRAME,
                _settings_frame(Commands.READSETTING.value, 0xB2, value=30),
            ],
            30,
            [[LockStatus.UNLOCKED]],
            id="read-status-push-first",
        ),
        pytest.param(
            "get_parameter",
            (0xB2,),
            [
                # Failure op-response with no operation in flight.
                _op_response_frame(Commands.LOCK, OperationError.MECH_POSITION),
                _settings_frame(Commands.READSETTING.value, 0xB2, value=30),
            ],
            30,
            [[LockStatus.JAMMED]],
            id="read-op-response-first",
        ),
        pytest.param(
            "get_parameter",
            (0xB2,),
            # Captured answer to a LATCH_PULL_TIME read on a lock without unlatch.
            [bytes.fromhex("bb04008db20200005aa55aa5000000000200")],
            0xA55AA55A,
            [],
            id="read-latch-pull-time-without-unlatch",
        ),
        pytest.param(
            "get_unity_parameter",
            (0x01,),
            [_unity_frame(Commands.GETUNITY.value, 0x01, value=2)],
            2,
            [],
            id="unity-read-lone-answer",
        ),
        pytest.param(
            "get_unity_parameter",
            (0x01,),
            [UNITY_READ_ACK, _unity_frame(Commands.GETUNITY.value, 0x01, value=2)],
            2,
            [],
            id="unity-read-ack-then-answer",
        ),
        pytest.param(
            "set_unity_parameter",
            (0x01, 0x02),
            [
                UNITY_WRITE_ACK,
                _unity_frame(Commands.SETUNITY.value, 0x01, value=5),
            ],
            5,
            [],
            id="unity-write-ack-then-answer-reporting-another-value",
        ),
        pytest.param(
            "get_unity_parameter",
            (0x01,),
            [
                _unity_frame(Commands.GETUNITY.value, 0x08, value=1),
                _unity_frame(Commands.GETUNITY.value, 0x01, value=2),
            ],
            2,
            [],
            id="unity-read-answer-for-another-id-first",
        ),
        pytest.param(
            "get_unity_parameter",
            (0x01,),
            [
                _unity_frame(Commands.SETUNITY.value, 0x01, value=5),
                _unity_frame(Commands.GETUNITY.value, 0x01, value=2),
            ],
            2,
            [],
            id="unity-read-setunity-reply-first",
        ),
        pytest.param(
            "set_unity_parameter",
            (0x0D, 0xFF),
            [_unity_frame(Commands.SETUNITY.value, 0x0D, value=0xFF)],
            0xFF,
            [],
            id="unity-write-lone-answer",
        ),
    ],
)
async def test_a_parameter_command_completes_on_its_own_bb_frame(
    method: str,
    args: tuple[int, ...],
    frames: list[bytes],
    value: int,
    states: list[list[LockStateValue]],
) -> None:
    """The command returns the value field of the 0xBB frame with its opcode and id."""
    received: list[list[LockStateValue]] = []
    lock, session = _connected_lock(lambda s: received.append(list(s)))
    session.client.write_gatt_char = _answered_by(session, *frames)

    assert await getattr(lock, method)(*args) == value
    assert received == states


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_type", "byte_4"),
    [
        pytest.param(StatusType.LOCK_ONLY, 0x02, id="LOCK_ONLY"),
        pytest.param(StatusType.LOCK_EVENTS_UNREAD, 0x09, id="LOCK_EVENTS_UNREAD"),
        pytest.param(StatusType.RTC, 0x0A, id="RTC"),
        pytest.param(StatusType.BATTERY, 0x0F, id="BATTERY"),
        pytest.param(StatusType.DOOR_ONLY, 0x2E, id="DOOR_ONLY"),
        pytest.param(StatusType.DOOR_AND_LOCK, 0x2F, id="DOOR_AND_LOCK"),
        pytest.param(0x00, 0x00, id="lowest-id"),
        pytest.param(0xFF, 0xFF, id="highest-id"),
    ],
)
async def test_get_status_sends_the_type_in_byte_4(
    status_type: int, byte_4: int
) -> None:
    """The GetStatus frame holds the status type at byte 4."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = _answered_by(
        session, bb_frame(Commands.GETSTATUS.value, status_type, value=0)
    )

    assert (await lock.get_status(status_type)).value == 0

    (written,) = (
        call.args[1] for call in session.client.write_gatt_char.await_args_list
    )
    assert (written[0x01], written[0x04]) == (Commands.GETSTATUS.value, byte_4)


def test_status_type_has_one_name_per_status_type() -> None:
    """StatusType has these six members and no alias."""
    assert {name: member.value for name, member in StatusType.__members__.items()} == {
        "LOCK_ONLY": 0x02,
        "DOOR_ONLY": 0x2E,
        "DOOR_AND_LOCK": 0x2F,
        "BATTERY": 0x0F,
        "LOCK_EVENTS_UNREAD": 0x09,
        "RTC": 0x0A,
    }


# RTC_FRAME with its checksum broken, so the session refuses it and writes again.
CORRUPT_RTC_FRAME = bytes([*RTC_FRAME[:3], RTC_FRAME[3] ^ 0x01, *RTC_FRAME[4:]])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame_before", "answers", "after_write", "times"),
    [
        pytest.param(
            None, [(0.35, RTC_FRAME)], False, (1000.0, 1000.35), id="answered"
        ),
        pytest.param(
            None,
            [(0.35, RTC_FRAME)],
            True,
            (1000.0, 1000.35),
            id="answered-after-the-write-returns",
        ),
        pytest.param(
            None,
            [(0.1, CORRUPT_RTC_FRAME), (0.35, RTC_FRAME)],
            False,
            # The second write waits out COOLDOWN_TIME after the refused frame.
            (1000.35, 1000.7),
            id="answered-on-the-second-write",
        ),
        pytest.param(
            0.1,
            [(0.35, RTC_FRAME)],
            False,
            (1000.0 - 0.1 + COOLDOWN_TIME, 1000.5),
            id="a-frame-0.1-s-before",
        ),
    ],
)
async def test_a_status_poll_returns_the_host_times_of_its_answered_write(
    host_clock: HostClock,
    frame_before: float | None,
    answers: list[tuple[float, bytes]],
    after_write: bool,
    times: tuple[float, float],
) -> None:
    """The times are the host's at the write the lock answered and at its answer."""
    lock, session = _connected_lock()
    session.enable_cooldown()
    if frame_before is not None:
        host_clock.now -= frame_before
        # Constructed status push reporting UNLOCKED.
        session._notify(
            0, bytearray(with_checksum("bb0200000200000003000000000000000000"))
        )
        host_clock.now += frame_before
    written_at: list[float] = []

    def answer(delay: float, frame: bytes) -> None:
        host_clock.advance(delay)
        session._notify(0, bytearray(frame))

    async def write_gatt_char(*_: object) -> None:
        written_at.append(host_clock.now)
        if after_write:
            asyncio.get_running_loop().call_soon(answer, *answers.pop(0))
        else:
            answer(*answers.pop(0))

    session.client.write_gatt_char = write_gatt_char

    reply = await lock.get_status(StatusType.RTC)

    assert reply.value == 1793448000
    assert (reply.times.request_written, reply.times.reply_received) == pytest.approx(
        times
    )
    assert reply.times.request_written == written_at[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "second", "frames", "value"),
    [
        pytest.param(
            ("get_status", (StatusType.RTC,)),
            ("get_status", (StatusType.RTC,)),
            [
                RTC_FRAME,
                bb_frame(Commands.GETSTATUS.value, StatusType.RTC.value, 1793448060),
            ],
            StatusReply(1793448000, AT_HOST_START),
            id="get-status-then-get-status",
        ),
        pytest.param(
            ("door_status", ()),
            ("get_status", (StatusType.DOOR_ONLY,)),
            [
                DOOR_FRAME,
                bb_frame(
                    Commands.GETSTATUS.value,
                    StatusType.DOOR_ONLY.value,
                    DoorStatus.OPENED.value,
                ),
            ],
            StatusReply(DoorStatus.CLOSED.value, AT_HOST_START),
            id="door-status-then-get-status",
        ),
        pytest.param(
            ("get_status", (StatusType.DOOR_ONLY,)),
            ("door_status", ()),
            [
                DOOR_FRAME,
                bb_frame(
                    Commands.GETSTATUS.value,
                    StatusType.DOOR_ONLY.value,
                    DoorStatus.OPENED.value,
                ),
            ],
            DoorStatus.CLOSED,
            id="get-status-then-door-status",
        ),
    ],
)
@pytest.mark.usefixtures("host_clock")
async def test_a_late_status_answer_completes_the_next_status_poll_of_its_type(
    first: tuple[str, tuple[int, ...]],
    second: tuple[str, tuple[int, ...]],
    frames: list[bytes],
    value: object,
) -> None:
    """Known limit: a status poll takes a late answer to an earlier poll of its type."""
    lock, session = _connected_lock()
    writes = 0

    async def write_gatt_char(*_: object) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            # The first poll's late answer arrives ahead of the second poll's own.
            for frame in frames:
                session._notify(0, bytearray(frame))

    session.client.write_gatt_char = write_gatt_char

    with patch("yalexs_ble.util.asyncio_timeout", lambda _: asyncio.timeout(0.01)):
        with pytest.raises(TimeoutError):
            await getattr(lock, first[0])(*first[1])
        assert await getattr(lock, second[0])(*second[1]) == value

    assert writes == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parameter", "value", "value_bytes"),
    [
        pytest.param(0xB2, 0x80000001, "01000080", id="little-endian"),
        pytest.param(0x00, 0, "00000000", id="lowest-id-and-value"),
        pytest.param(0xFF, 0xFFFFFFFF, "ffffffff", id="highest-id-and-value"),
    ],
)
async def test_set_parameter_writes_the_value_little_endian_and_returns_the_answer(
    parameter: int, value: int, value_bytes: str
) -> None:
    """The frame holds the id at byte 4 and the value little-endian at bytes 8 to 11."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = _answered_by(
        session,
        _settings_frame(Commands.WRITESETTING.value, parameter, value=value),
    )

    assert await lock.set_parameter(parameter, value) == value

    (written,) = (
        call.args[1] for call in session.client.write_gatt_char.await_args_list
    )
    assert written[0x00] == 0xEE
    assert written[0x01] == Commands.WRITESETTING.value
    assert written[0x04] == parameter
    assert written[0x08:0x0C] == bytes.fromhex(value_bytes)
    assert written[0x10] == 0x02
    assert len(written) == RESPONSE_FRAME_LEN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seconds", "time_bytes"),
    [
        pytest.param(0, "00000000", id="lowest"),
        pytest.param(1, "01000000", id="one"),
        pytest.param(1791043200, "8026c16a", id="little-endian"),
        pytest.param(0xFFFFFFFF, "ffffffff", id="highest"),
    ],
)
@pytest.mark.usefixtures("host_clock")
async def test_sync_rtc_writes_the_time_little_endian_at_bytes_4_to_7(
    seconds: int, time_bytes: str
) -> None:
    """The SetRTC frame holds the time at bytes 4 to 7 and zero from byte 8 to 15."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = _answered_by(session, CLOCK_WRITE_ACK)

    await lock.sync_rtc(offset=seconds - HOST_START - 0.5)

    (written,) = (
        call.args[1] for call in session.client.write_gatt_char.await_args_list
    )
    assert written[0x00] == 0xEE
    assert written[0x01] == Commands.SETRTC.value
    assert written[0x04:0x08] == bytes.fromhex(time_bytes)
    assert written[0x08:0x10] == bytes(8)
    assert written[0x10] == 0x02
    assert len(written) == RESPONSE_FRAME_LEN
    assert _simple_checksum(written) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "method", "args", "frames_at", "seconds", "written_at"),
    [
        pytest.param(1000.3, "sync_rtc", {}, [], 1001, 1001.0, id="host-time"),
        pytest.param(
            1000.3,
            "sync_rtc",
            {"offset": -0.4},
            [],
            1000,
            1000.4,
            id="behind-the-host",
        ),
        pytest.param(
            1000.3,
            "sync_rtc",
            {"offset": 2.5},
            [],
            1003,
            1000.5,
            id="ahead-of-the-host",
        ),
        pytest.param(
            1000.3,
            "sync_rtc",
            {"offset": 2},
            [],
            1003,
            1001.0,
            id="an-int-offset",
        ),
        pytest.param(
            1001.0 - RTC_SEND_LEAD / 2,
            "sync_rtc",
            {},
            [],
            1002,
            1002.0,
            id="within-the-lead",
        ),
        pytest.param(
            1000.3,
            "sync_rtc",
            {},
            [1000.5],
            1001,
            1001.0,
            id="a-frame-0.5-s-before-the-moment",
        ),
        pytest.param(
            1000.3,
            "sync_rtc",
            {},
            [1000.9],
            1002,
            1002.0,
            id="a-frame-0.1-s-before-the-moment",
        ),
        pytest.param(
            1000.3, "set_rtc", {"timestamp": 0}, [], 0, 1000.3, id="a-timestamp-of-zero"
        ),
        pytest.param(
            1000.3, "set_rtc", (1003,), [], 1003, 1000.3, id="a-timestamp-ahead"
        ),
    ],
)
async def test_sync_rtc_writes_at_its_moment_and_set_rtc_at_once(
    host_clock: HostClock,
    start: float,
    method: str,
    args: tuple[int, ...] | dict[str, float],
    frames_at: list[float],
    seconds: int,
    written_at: float,
) -> None:
    """A frame that leaves the cooldown running at the moment moves it a second."""
    lock, session = _connected_lock()
    session.enable_cooldown()
    host_clock.now = start
    for at in frames_at:
        host_clock.due.append(
            (
                at,
                # Constructed status push reporting UNLOCKED.
                lambda: session._notify(
                    0, bytearray(with_checksum("bb0200000200000003000000000000000000"))
                ),
            )
        )
    writes: list[tuple[float, bytes]] = []

    async def write_gatt_char(_char: object, frame: bytes, _response: bool) -> None:
        writes.append((host_clock.now, bytes(frame)))
        host_clock.advance(0.35)
        session._notify(0, bytearray(CLOCK_WRITE_ACK))

    session.client.write_gatt_char = write_gatt_char

    rtc_write = await call_method(lock, method, args)

    ((at, frame),) = writes
    assert at == pytest.approx(written_at)
    assert frame[0x04:0x08] == seconds.to_bytes(4, "little")
    assert rtc_write.second == seconds
    assert (
        rtc_write.times.request_written,
        rtc_write.times.reply_received,
    ) == pytest.approx((written_at, written_at + 0.35))


# CLOCK_WRITE_ACK with its checksum broken, so the session rejects it and tries again.
CORRUPT_CLOCK_WRITE_ACK = bytes(
    [*CLOCK_WRITE_ACK[:3], CLOCK_WRITE_ACK[3] ^ 0x01, *CLOCK_WRITE_ACK[4:]]
)
CLOCK_KEY = bytes(range(16))


def _keyed_lock() -> tuple[Lock, Session, Callable[[bytes], bytes]]:
    """Return a Lock on a real Session keyed with CLOCK_KEY, and the lock's decryption
    of a written frame.
    """
    lock = _make_lock()
    client = MagicMock(is_connected=True, disconnect=AsyncMock())
    session = Session(
        client,
        "mylock",
        asyncio.Lock(),
        set(),
        lock._failed_write_disconnects,
        lock._internal_state_callback,
    )
    session.set_key(CLOCK_KEY)
    lock.client = client
    lock.session = session
    lock.secure_session = MagicMock()
    lock_decryptor = Cipher(algorithms.AES(CLOCK_KEY), modes.CBC(bytes(16))).decryptor()
    return lock, session, lambda frame: lock_decryptor.update(frame[:16]) + frame[16:]


def _lock_encryptor() -> Callable[[bytes], bytes]:
    """Return a function that encrypts frames as the lock keyed with CLOCK_KEY does."""
    encryptor = Cipher(algorithms.AES(CLOCK_KEY), modes.CBC(bytes(16))).encryptor()
    return lambda frame: encryptor.update(frame[:16]) + frame[16:]


def _clock_frame(session: Session, second: int) -> bytes:
    """The unencrypted SetRTC frame for second, with its checksum."""
    frame = session.build_command(Commands.SETRTC)
    frame[0x04:0x08] = second.to_bytes(4, "little")
    session._write_checksum(frame)
    return bytes(frame)


@pytest.mark.asyncio
async def test_a_sync_rtc_re_send_holds_the_second_for_its_own_moment(
    host_clock: HostClock,
) -> None:
    """A write re-sent after a frame that fails validation holds the second for its
    own moment.
    """
    lock, session, decrypt_at_the_lock = _keyed_lock()
    session.enable_cooldown()
    encrypt_at_the_lock = _lock_encryptor()
    host_clock.now = 1000.3
    replies = [CORRUPT_CLOCK_WRITE_ACK, CLOCK_WRITE_ACK]
    at_the_lock: list[tuple[float, bytes]] = []

    async def write_gatt_char(_char: object, frame: bytes, _response: bool) -> None:
        at_the_lock.append((host_clock.now, decrypt_at_the_lock(frame)))
        host_clock.advance(0.35)
        session._notify(0, bytearray(encrypt_at_the_lock(replies.pop(0))))

    session.client.write_gatt_char = write_gatt_char

    rtc_write = await lock.sync_rtc()

    assert [frame for _, frame in at_the_lock] == [
        _clock_frame(session, 1001),
        _clock_frame(session, 1002),
    ]
    assert [at for at, _ in at_the_lock] == pytest.approx([1001.0, 1002.0])
    assert rtc_write.second == 1002
    assert (
        rtc_write.times.request_written,
        rtc_write.times.reply_received,
    ) == pytest.approx((1002.0, 1002.35))


def _stop_waits_at_their_due_call(
    host_clock: HostClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Patch the sleep so a wait reaching a due call makes that call and then pends."""
    clock_sleep = asyncio.sleep

    async def sleep(delay: float) -> None:
        # A wait still running when the frame arrives never ends on its own.
        if host_clock.due and host_clock.due[0][0] <= host_clock.now + delay:
            host_clock.advance(host_clock.due[0][0] - host_clock.now)
            await asyncio.Event().wait()
        await clock_sleep(delay)

    monkeypatch.setattr("yalexs_ble.session.asyncio.sleep", sleep)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_at", "sleep_ends_at_the_reply", "reply_received"),
    [
        pytest.param(1001.8, True, 1001.8, id="during-the-wait-for-the-moment"),
        pytest.param(1002.0, False, 1002.0, id="at-the-moment-before-the-write"),
    ],
)
async def test_a_reply_before_the_re_send_is_written_completes_the_sync_rtc(
    host_clock: HostClock,
    monkeypatch: pytest.MonkeyPatch,
    reply_at: float,
    sleep_ends_at_the_reply: bool,
    reply_received: float,
) -> None:
    """The first write's reply arriving before the re-send is written ends the call."""
    lock, session = _connected_lock()
    session.enable_cooldown()
    host_clock.now = 1000.3
    if sleep_ends_at_the_reply:
        host_clock.due.append(
            (reply_at, lambda: session._notify(0, bytearray(CLOCK_WRITE_ACK)))
        )
        _stop_waits_at_their_due_call(host_clock, monkeypatch)
    else:
        loop = asyncio.get_running_loop()

        def reply_two_passes_later() -> None:
            # By then the prepare has filled its copy, and the re-send is not yet
            # written.
            loop.call_soon(
                loop.call_soon, session._notify, 0, bytearray(CLOCK_WRITE_ACK)
            )

        host_clock.due.append((reply_at, reply_two_passes_later))
    writes: list[tuple[float, bytes]] = []

    async def write_gatt_char(_char: object, frame: bytes, _response: bool) -> None:
        writes.append((host_clock.now, bytes(frame)))
        host_clock.advance(0.35)
        session._notify(0, bytearray(CORRUPT_CLOCK_WRITE_ACK))

    session.client.write_gatt_char = write_gatt_char

    rtc_write = await lock.sync_rtc()

    ((at, frame),) = writes
    assert at == pytest.approx(1001.0)
    assert frame[0x04:0x08] == (1001).to_bytes(4, "little")
    assert rtc_write.second == 1001
    assert (
        rtc_write.times.request_written,
        rtc_write.times.reply_received,
    ) == pytest.approx((1001.0, reply_received))
    # One pass of the loop lets a cancelled prepare end, and none outlives the call.
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == {asyncio.current_task()}


@pytest.mark.asyncio
async def test_an_attempt_ended_during_its_wait_for_the_moment_writes_nothing(
    host_clock: HostClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An attempt ended during a re-send's wait for its moment writes nothing.

    A frame that fails validation ends it, and the next attempt writes the second
    for its own moment.
    """
    lock, session, decrypt_at_the_lock = _keyed_lock()
    session.enable_cooldown()
    encrypt_at_the_lock = _lock_encryptor()
    host_clock.now = 1000.3
    host_clock.due.append(
        (
            1001.8,
            lambda: session._notify(
                0, bytearray(encrypt_at_the_lock(CORRUPT_CLOCK_WRITE_ACK))
            ),
        )
    )
    _stop_waits_at_their_due_call(host_clock, monkeypatch)
    replies = [CORRUPT_CLOCK_WRITE_ACK, CLOCK_WRITE_ACK]
    at_the_lock: list[tuple[float, bytes]] = []

    async def write_gatt_char(_char: object, frame: bytes, _response: bool) -> None:
        at_the_lock.append((host_clock.now, decrypt_at_the_lock(frame)))
        host_clock.advance(0.35)
        session._notify(0, bytearray(encrypt_at_the_lock(replies.pop(0))))

    session.client.write_gatt_char = write_gatt_char

    rtc_write = await lock.sync_rtc()

    assert [frame for _, frame in at_the_lock] == [
        _clock_frame(session, 1001),
        _clock_frame(session, 1003),
    ]
    assert [at for at, _ in at_the_lock] == pytest.approx([1001.0, 1003.0])
    assert rtc_write.second == 1003
    assert (
        rtc_write.times.request_written,
        rtc_write.times.reply_received,
    ) == pytest.approx((1003.0, 1003.35))


@pytest.mark.asyncio
async def test_a_re_send_chooses_its_second_once_the_cooldown_pause_is_over(
    host_clock: HostClock,
) -> None:
    """A re-send's second is chosen after the cooldown that the rejected frame restarts.

    The frame arrives 0.252 s before a whole second, so the pause ends less than
    RTC_SEND_LEAD before it, and the re-send takes the second after.
    """
    lock, session = _connected_lock()
    session.enable_cooldown()
    host_clock.now = 1000.3
    replies = [CORRUPT_CLOCK_WRITE_ACK, CLOCK_WRITE_ACK]
    writes: list[tuple[float, bytes]] = []

    async def write_gatt_char(_char: object, frame: bytes, _response: bool) -> None:
        writes.append((host_clock.now, bytes(frame)))
        host_clock.advance(0.748)
        session._notify(0, bytearray(replies.pop(0)))

    session.client.write_gatt_char = write_gatt_char

    rtc_write = await lock.sync_rtc()

    assert [frame[0x04:0x08] for _, frame in writes] == [
        (1001).to_bytes(4, "little"),
        (1003).to_bytes(4, "little"),
    ]
    assert [at for at, _ in writes] == pytest.approx([1001.0, 1003.0])
    assert rtc_write.second == 1003


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_clock")
async def test_a_sync_rtc_re_send_past_the_last_second_raises_and_is_not_written() -> (
    None
):
    """A re-send whose second does not fit four unsigned bytes raises ValueError."""
    lock, session = _connected_lock()
    session.enable_cooldown()
    session.client.write_gatt_char = _answered_by(session, CORRUPT_CLOCK_WRITE_ACK)

    with pytest.raises(ValueError, match=r"\(0 to 0xFFFFFFFF\): 4294967296$"):
        await lock.sync_rtc(offset=0xFFFFFFFF - HOST_START - 0.5)

    assert session.client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_clock")
async def test_a_re_send_that_fails_as_the_reply_arrives_logs_nothing() -> None:
    """The reply completes the call, and the re-send's failed prepare is not logged."""
    lock, session = _connected_lock()
    session.enable_cooldown()
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    async def write_gatt_char(_char: object, _frame: bytes, _response: bool) -> None:
        session._notify(0, bytearray(CORRUPT_CLOCK_WRITE_ACK))
        # Delivered in the loop pass in which the re-send's prepare raises.
        loop.call_soon(session._notify, 0, bytearray(CLOCK_WRITE_ACK))

    session.client.write_gatt_char = AsyncMock(side_effect=write_gatt_char)

    try:
        rtc_write = await lock.sync_rtc(offset=0xFFFFFFFF - HOST_START - 0.5)
        gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert rtc_write.second == 0xFFFFFFFF
    assert session.client.write_gatt_char.await_count == 1
    assert unhandled == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_clock")
async def test_a_set_rtc_re_send_decrypts_at_the_lock_to_the_callers_value() -> None:
    """Each set_rtc write, a re-send after a frame that fails validation included,
    decrypts at the lock to the caller's value.
    """
    lock, session, decrypt_at_the_lock = _keyed_lock()
    session.enable_cooldown()
    encrypt_at_the_lock = _lock_encryptor()
    replies = [CORRUPT_CLOCK_WRITE_ACK, CLOCK_WRITE_ACK]
    writes: list[bytes] = []

    async def write_gatt_char(_char: object, frame: bytes, _response: bool) -> None:
        writes.append(bytes(frame))
        session._notify(0, bytearray(encrypt_at_the_lock(replies.pop(0))))

    session.client.write_gatt_char = write_gatt_char

    await lock.set_rtc(1003)

    assert [decrypt_at_the_lock(frame) for frame in writes] == [
        _clock_frame(session, 1003)
    ] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(bytes(12), id="all-zero"),
        pytest.param(ZONE_PAYLOAD, id="every-byte-distinct"),
        pytest.param(bytearray(ZONE_PAYLOAD), id="a-bytearray"),
    ],
)
async def test_set_timezone_info_writes_the_payload_at_bytes_4_to_15(
    payload: bytes,
) -> None:
    """The TimeZone_Info frame holds the payload at bytes 4 to 15 as given."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = _answered_by(session, ZONE_REPLY)

    assert await lock.set_timezone_info(payload) == ZONE_REPLY[0x04:0x10]

    (written,) = (
        call.args[1] for call in session.client.write_gatt_char.await_args_list
    )
    assert written[0x00] == 0xEE
    assert written[0x01] == Commands.TIMEZONE_INFO.value
    assert written[0x04:0x10] == payload
    assert written[0x10] == 0x02
    assert len(written) == RESPONSE_FRAME_LEN


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_clock")
async def test_sync_rtc_is_not_answered_by_a_frame_of_another_opcode() -> None:
    """A status push or another command's acknowledgment does not answer SetRTC."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = _answered_by(
        session,
        # Constructed status push reporting UNLOCKED.
        with_checksum("bb0200000200000003000000000000000000"),
        LOCK_ACK,
    )

    with (
        patch("yalexs_ble.util.asyncio_timeout", lambda _: asyncio.timeout(0.01)),
        pytest.raises(TimeoutError),
    ):
        await lock.sync_rtc()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("sync_rtc", {"offset": CLOCK_WRITE_OFFSET}),
        ("set_rtc", (CLOCK_WRITE_TIME,)),
    ],
)
@pytest.mark.usefixtures("host_clock")
async def test_a_clock_write_names_its_call_in_the_session_log(
    method: str,
    args: tuple[int, ...] | dict[str, float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The session's debug line for the SetRTC write names the call."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = _answered_by(session, CLOCK_WRITE_ACK)

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.session"):
        await call_method(lock, method, args)

    assert f"Writing command {method} to " in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "error", "match"),
    [
        (
            "get_status",
            (-1,),
            ValueError,
            "Status type is not an unsigned one-byte value",
        ),
        (
            "get_status",
            (0x100,),
            ValueError,
            "Status type is not an unsigned one-byte value",
        ),
        # An offset that puts the second to write just outside four unsigned bytes.
        (
            "sync_rtc",
            {"offset": -HOST_START - 1.5},
            ValueError,
            r"four-byte value \(0 to 0xFFFFFFFF\): -1$",
        ),
        (
            "sync_rtc",
            {"offset": 0x100000000 - HOST_START - 0.5},
            ValueError,
            r"four-byte value \(0 to 0xFFFFFFFF\): 4294967296$",
        ),
        pytest.param("sync_rtc", (0.5,), TypeError, None, id="an-offset-by-position"),
        pytest.param(
            "sync_rtc",
            {"timestamp": 1793750707},
            TypeError,
            None,
            id="a-timestamp-to-sync-rtc",
        ),
        *CLOCK_OFFSET_BAD_ARGUMENTS,
        pytest.param("set_rtc", (), TypeError, None, id="no-timestamp"),
        pytest.param(
            "set_rtc",
            {"timestamp": 1793750707, "offset": 0.5},
            TypeError,
            None,
            id="an-offset-to-set-rtc",
        ),
        pytest.param(
            "set_rtc",
            (1793750707.0,),
            TypeError,
            "Clock timestamp has type float, not int: 1793750707.0",
            id="a-float",
        ),
        pytest.param(
            "set_rtc",
            (datetime.fromtimestamp(1793750707, UTC),),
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
        (
            "set_rtc",
            {"timestamp": -1},
            ValueError,
            r"four-byte value \(0 to 0xFFFFFFFF\): -1$",
        ),
        (
            "set_rtc",
            (0x100000000,),
            ValueError,
            r"four-byte value \(0 to 0xFFFFFFFF\): 4294967296$",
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
@pytest.mark.usefixtures("host_clock")
async def test_commands_refuse_a_bad_argument_and_write_nothing(
    method: str,
    args: tuple[object, ...] | dict[str, object],
    error: type[Exception],
    match: str | None,
) -> None:
    """A bad argument raises and nothing is written."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = AsyncMock()

    with pytest.raises(error, match=match):
        await call_method(lock, method, args)

    session.client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "match"),
    [
        ("get_parameter", (-1,), "not an unsigned one-byte value"),
        ("get_parameter", (0x100,), "not an unsigned one-byte value"),
        ("set_parameter", (0x100, 30), "not an unsigned one-byte value"),
        ("set_parameter", (0xB2, -1), "not an unsigned four-byte value"),
        ("set_parameter", (0xB2, 0x100000000), "not an unsigned four-byte value"),
        ("get_unity_parameter", (-1,), "Parameter id is not an unsigned one-byte"),
        ("get_unity_parameter", (0x100,), "Parameter id is not an unsigned one-byte"),
        ("set_unity_parameter", (-1, 2), "Parameter id is not an unsigned one-byte"),
        ("set_unity_parameter", (0x100, 2), "Parameter id is not an unsigned one-byte"),
        ("set_unity_parameter", (0x01, -1), "value is not an unsigned one-byte"),
        ("set_unity_parameter", (0x01, 0x100), "value is not an unsigned one-byte"),
    ],
)
async def test_parameter_commands_reject_an_argument_the_frame_cannot_hold(
    method: str, args: tuple[int, ...], match: str
) -> None:
    """An argument outside its field raises ValueError and nothing is written."""
    lock, session = _connected_lock()
    session.client.write_gatt_char = AsyncMock()

    with pytest.raises(ValueError, match=match):
        await getattr(lock, method)(*args)

    session.client.write_gatt_char.assert_not_awaited()
