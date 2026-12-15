"""Frames and helpers shared by the lock, push and session tests."""

import math
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from yalexs_ble.const import RESPONSE_FRAME_LEN, Commands, StatusType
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


def call_method(
    target: object, method: str, args: tuple[Any, ...] | dict[str, Any]
) -> Any:
    """Call a method with a tuple as positional or a dict as keyword arguments."""
    if isinstance(args, dict):
        return getattr(target, method)(**args)
    return getattr(target, method)(*args)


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
# Keycode calls whose slot, PIN, credential type or schedule the frame cannot hold,
# refused by Lock and PushLock.
KEYCODE_BAD_ARGUMENTS = [
    pytest.param(
        "get_keycode",
        (-1,),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): -1$",
        id="get-keycode-a-slot-below-zero",
    ),
    pytest.param(
        "get_keycode",
        (0x10000,),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): 65536$",
        id="get-keycode-a-slot-past-two-bytes",
    ),
    pytest.param(
        "clear_keycode",
        (-1,),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): -1$",
        id="clear-keycode-a-slot-below-zero",
    ),
    pytest.param(
        "clear_keycode",
        (0x10000,),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): 65536$",
        id="clear-keycode-a-slot-past-two-bytes",
    ),
    pytest.param(
        "set_keycode",
        (-1, "135790"),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): -1$",
        id="set-keycode-a-slot-below-zero",
    ),
    pytest.param(
        "set_keycode",
        (0x10000, "135790"),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): 65536$",
        id="set-keycode-a-slot-past-two-bytes",
    ),
    pytest.param(
        "set_keycode_schedule",
        (-1,),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): -1$",
        id="set-keycode-schedule-a-slot-below-zero",
    ),
    pytest.param(
        "set_keycode_schedule",
        (0x10000,),
        ValueError,
        r"Keycode slot is not an unsigned two-byte value \(0 to 0xFFFF\): 65536$",
        id="set-keycode-schedule-a-slot-past-two-bytes",
    ),
    pytest.param(
        "get_keycode",
        (1.0,),
        TypeError,
        "Keycode slot has type float, not int",
        id="get-keycode-a-float-slot",
    ),
    pytest.param(
        "get_keycode",
        (True,),
        TypeError,
        "Keycode slot has type bool, not int",
        id="get-keycode-a-bool-slot",
    ),
    pytest.param(
        "clear_keycode",
        (1.0,),
        TypeError,
        "Keycode slot has type float, not int",
        id="clear-keycode-a-float-slot",
    ),
    pytest.param(
        "clear_keycode",
        (True,),
        TypeError,
        "Keycode slot has type bool, not int",
        id="clear-keycode-a-bool-slot",
    ),
    pytest.param(
        "set_keycode",
        (1.0, "135790"),
        TypeError,
        "Keycode slot has type float, not int",
        id="set-keycode-a-float-slot",
    ),
    pytest.param(
        "set_keycode",
        (True, "135790"),
        TypeError,
        "Keycode slot has type bool, not int",
        id="set-keycode-a-bool-slot",
    ),
    pytest.param(
        "set_keycode_schedule",
        (1.0,),
        TypeError,
        "Keycode slot has type float, not int",
        id="set-keycode-schedule-a-float-slot",
    ),
    pytest.param(
        "set_keycode_schedule",
        (True,),
        TypeError,
        "Keycode slot has type bool, not int",
        id="set-keycode-schedule-a-bool-slot",
    ),
    pytest.param(
        "set_keycode",
        (1, ""),
        ValueError,
        "PIN must be",
        id="set-keycode-an-empty-pin",
    ),
    pytest.param(
        "set_keycode",
        (1, "12a4"),
        ValueError,
        "PIN must be",
        id="set-keycode-a-pin-with-a-letter",
    ),
    pytest.param(
        "set_keycode",
        (1, "1" * 15),
        ValueError,
        "PIN must be",
        id="set-keycode-a-pin-past-14-digits",
    ),
    pytest.param(
        "set_keycode",
        (1, "12 4"),
        ValueError,
        "PIN must be",
        id="set-keycode-a-pin-with-a-space",
    ),
    pytest.param(
        "set_keycode",
        (1, "١٢٣٤"),
        ValueError,
        "PIN must be",
        id="set-keycode-a-pin-of-arabic-digits",
    ),
    pytest.param(
        "clear_keycode",
        (1, ""),
        ValueError,
        "PIN must be",
        id="clear-keycode-an-empty-pin",
    ),
    pytest.param(
        "clear_keycode",
        (1, "12a4"),
        ValueError,
        "PIN must be",
        id="clear-keycode-a-pin-with-a-letter",
    ),
    pytest.param(
        "clear_keycode",
        (1, "1" * 15),
        ValueError,
        "PIN must be",
        id="clear-keycode-a-pin-past-14-digits",
    ),
    pytest.param(
        "clear_keycode",
        (1, "12 4"),
        ValueError,
        "PIN must be",
        id="clear-keycode-a-pin-with-a-space",
    ),
    pytest.param(
        "clear_keycode",
        (1, "١٢٣٤"),
        ValueError,
        "PIN must be",
        id="clear-keycode-a-pin-of-arabic-digits",
    ),
    pytest.param(
        "set_keycode_schedule",
        (1, -1),
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): -1$",
        id="a-credential-type-below-zero",
    ),
    pytest.param(
        "set_keycode_schedule",
        (1, 0x100),
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        id="a-credential-type-past-one-byte",
    ),
    pytest.param(
        "set_keycode_schedule",
        (1, 1.0),
        TypeError,
        "Credential type has type float, not int",
        id="a-float-credential-type",
    ),
    pytest.param(
        "set_keycode_schedule",
        (1, True),
        TypeError,
        "Credential type has type bool, not int",
        id="a-bool-credential-type",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "credential_type": -1},
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): -1$",
        id="set-keycode-a-credential-type-below-zero",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "credential_type": 0x100},
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        id="set-keycode-a-credential-type-past-one-byte",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "credential_type": 1.0},
        TypeError,
        "Credential type has type float, not int",
        id="set-keycode-a-float-credential-type",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "credential_type": True},
        TypeError,
        "Credential type has type bool, not int",
        id="set-keycode-a-bool-credential-type",
    ),
    pytest.param(
        "clear_keycode",
        {"slot": 1, "credential_type": -1},
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): -1$",
        id="clear-keycode-a-credential-type-below-zero",
    ),
    pytest.param(
        "clear_keycode",
        {"slot": 1, "credential_type": 0x100},
        ValueError,
        r"Credential type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        id="clear-keycode-a-credential-type-past-one-byte",
    ),
    pytest.param(
        "clear_keycode",
        {"slot": 1, "credential_type": 1.0},
        TypeError,
        "Credential type has type float, not int",
        id="clear-keycode-a-float-credential-type",
    ),
    pytest.param(
        "clear_keycode",
        {"slot": 1, "credential_type": True},
        TypeError,
        "Credential type has type bool, not int",
        id="clear-keycode-a-bool-credential-type",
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
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "access_type": -1},
        ValueError,
        r"access_type is not an unsigned one-byte value \(0 to 0xFF\): -1$",
        id="set-keycode-an-access-type-below-zero",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "access_type": 0x100},
        ValueError,
        r"access_type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        id="set-keycode-an-access-type-past-one-byte",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "access_type": True},
        TypeError,
        "access_type has type bool, not int: True",
        id="set-keycode-a-bool-access-type",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "start_time": -1},
        ValueError,
        r"start_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): -1$",
        id="set-keycode-a-start-time-below-zero",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "start_time": 0x1_0000_0000},
        ValueError,
        r"start_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): "
        r"4294967296$",
        id="set-keycode-a-start-time-past-four-bytes",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "end_time": 0x1_0000_0000},
        ValueError,
        r"end_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): "
        r"4294967296$",
        id="set-keycode-an-end-time-past-four-bytes",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "start_time": False},
        TypeError,
        "start_time has type bool, not int: False",
        id="set-keycode-a-bool-start-time",
    ),
    pytest.param(
        "set_keycode",
        {"slot": 1, "pin": "135790", "end_time": "100"},
        TypeError,
        "end_time has type str, not int: '100'",
        id="set-keycode-a-str-end-time",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "access_type": -1},
        ValueError,
        r"access_type is not an unsigned one-byte value \(0 to 0xFF\): -1$",
        id="set-keycode-schedule-an-access-type-below-zero",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "access_type": 0x100},
        ValueError,
        r"access_type is not an unsigned one-byte value \(0 to 0xFF\): 256$",
        id="set-keycode-schedule-an-access-type-past-one-byte",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "access_type": True},
        TypeError,
        "access_type has type bool, not int: True",
        id="set-keycode-schedule-a-bool-access-type",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "start_time": -1},
        ValueError,
        r"start_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): -1$",
        id="set-keycode-schedule-a-start-time-below-zero",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "start_time": 0x1_0000_0000},
        ValueError,
        r"start_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): "
        r"4294967296$",
        id="set-keycode-schedule-a-start-time-past-four-bytes",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "end_time": 0x1_0000_0000},
        ValueError,
        r"end_time is not an unsigned four-byte value \(0 to 0xFFFFFFFF\): "
        r"4294967296$",
        id="set-keycode-schedule-an-end-time-past-four-bytes",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "start_time": False},
        TypeError,
        "start_time has type bool, not int: False",
        id="set-keycode-schedule-a-bool-start-time",
    ),
    pytest.param(
        "set_keycode_schedule",
        {"slot": 1, "end_time": "100"},
        TypeError,
        "end_time has type str, not int: '100'",
        id="set-keycode-schedule-a-str-end-time",
    ),
]
