import logging
import time
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from yalexs_ble.activity_capture import log_record, logger_for
from yalexs_ble.const import DoorStatus, ExchangeTimes, LockStatus, LogRead

# The capture's clock: 2026-10-24 12:00:00.250 in Sydney.
_CAPTURED = 1792803600.25

# Captured GetLog replies from a Yale YRD256 whose clock reads 2056: a
# LockOperation (0x00) record and the GetLogError (0x80) that ends the log.
_LOCK_OPERATION = "bb2d0056000b0500a0a176a3df14194a0200"
_GET_LOG_ERROR = "bb2d00de800200009aa176a3a8a176a30200"
# A GetLog reply captured from a Yale Unity on 2026-10-25: a CredentialOperation
# (0x0E) with an RF credential in slot 7 and no credential error.
_CREDENTIAL_OPERATION = "bb2d00300e51addd6a01070013421f170200"
# Built GetLog replies with the time stamp 0x12345678: an AccessoryEvent (0x11) of
# type 5, a log_type 0x17, a CodeAddedv2 (0x0A), and a KeypadOpen (0x01) with the
# code 123456.
_ACCESSORY_EVENT = "bb2d00de1178563412050000100000000000"
_PRODUCT_MESSAGE = "bb2d00981778563412341201020304050000"
_CODE_ADDED_V2 = "bb2d00d40a78563412010240e20100000000"
_KEYPAD_OPEN = "bb2d006b0178563412123456ffffffff0000"

# The frames' time stamps in Sydney time, with daylight saving time in November
# 2056 and October 2026 and not in September 1979.
_TIME_2056 = "2056-11-26T21:40:{:02d}.000+11:00"
_TIME_2026 = "2026-10-25T18:18:41.000+11:00"
_TIME_1979 = "1979-09-06T08:51:36.000+10:00"


@pytest.fixture(autouse=True)
def _sydney_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the test in Sydney's time zone, so each local time has one spelling."""
    monkeypatch.setenv("TZ", "AEST-10AEDT,M10.1.0,M4.1.0/3")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize(
    ("frame", "log_type", "lock_time", "lag", "decoded"),
    [
        (
            _LOCK_OPERATION,
            "0x00",
            _TIME_2056.format(32),
            "-949657231.750",
            "LockOperation(op_code=ONE_TOUCH,current_lock_state=LOCKED,"
            f"key_slot=0,time_stamp={_TIME_2056.format(32)},"
            "battery_level=5343,temperature=25,battery_level_percent=74)",
        ),
        (
            _CREDENTIAL_OPERATION,
            "0x0E",
            _TIME_2026,
            "-109120.750",
            f"CredentialOperation(time_stamp={_TIME_2026},credential_type=RF,"
            "slot=7,credential_error=-,current_lock_state=UNLOCKED,"
            "current_door_state=CLOSED,battery_level=5919,battery_level_percent=66)",
        ),
        (
            _GET_LOG_ERROR,
            "0x80",
            "-",
            "-",
            "GetLogError(error=2,key_slot=0,log_count=0,dirty_bit=0,"
            f"dirty_bit_set_time={_TIME_2056.format(26)},"
            f"dirty_bit_cleared_time={_TIME_2056.format(40)})",
        ),
        (
            _ACCESSORY_EVENT,
            "0x11",
            _TIME_1979,
            "1487383704.250",
            f"AccessoryEvent(time_stamp={_TIME_1979},accessory_event_type=5)",
        ),
        (_PRODUCT_MESSAGE, "0x17", "-", "-", "LogRecord()"),
        (
            _CODE_ADDED_V2,
            "0x0A",
            _TIME_1979,
            "1487383704.250",
            f"CodeAddedv2(time_stamp={_TIME_1979},slot=513,code=000000000001E240(123456))",
        ),
        (
            _KEYPAD_OPEN,
            "0x01",
            _TIME_1979,
            "1487383704.250",
            f"KeypadOpen(time_stamp={_TIME_1979},keycode=123456FFFFFFFFFF)",
        ),
    ],
    ids=[
        "LockOperation",
        "CredentialOperation",
        "GetLogError",
        "AccessoryEvent",
        "a log_type the brands number differently",
        "CodeAddedv2",
        "KeypadOpen",
    ],
)
def test_the_capture_line_splits_on_spaces_into_its_fields_in_order(
    frame: str,
    log_type: str,
    lock_time: str,
    lag: str,
    decoded: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One debug line per reply, with the reply's decode as its record."""
    with (
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.activity_capture"),
        patch(
            "yalexs_ble.activity_capture.time",
            SimpleNamespace(time=lambda: _CAPTURED),
        ),
    ):
        log_record(
            logger_for("AA:BB:CC:DD:EE:FF"),
            "Test Lock",
            LogRead(bytes.fromhex(frame), True, ExchangeTimes(_CAPTURED, _CAPTURED)),
            1.25,
            LockStatus.LOCKED,
            DoorStatus.CLOSED,
        )

    [record] = caplog.records
    assert record.levelno == logging.DEBUG
    prefix, _, fields = record.getMessage().partition(": activity record ")
    assert prefix == "Test Lock"
    assert [tuple(field.split("=", 1)) for field in fields.split(" ")] == [
        ("captured", "2026-10-24T12:00:00.250+11:00"),
        ("log_type", log_type),
        ("lock_time", lock_time),
        ("lag", lag),
        ("since_change", "1.250"),
        ("lock", "LOCKED"),
        ("door", "CLOSED"),
        ("backlog", "True"),
        ("raw", frame),
        ("record", decoded),
    ]
