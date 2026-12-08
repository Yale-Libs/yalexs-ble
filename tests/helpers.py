"""Frames and helpers shared by the lock and push tests."""

import pytest

from yalexs_ble.const import RESPONSE_FRAME_LEN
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


def unity_frame(opcode: int, parameter: int, value: int, error: int = 0) -> bytes:
    """Build a 0xBB Unity reply with entry 0 set and entries 1 to 3 zero."""
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xBB
    frame[0x01] = opcode
    frame[0x04:0x07] = bytes((parameter, value, error))
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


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
