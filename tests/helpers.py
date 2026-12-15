"""Frames and helpers shared by the lock, push and session tests."""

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
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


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
