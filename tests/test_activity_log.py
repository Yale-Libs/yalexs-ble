from collections.abc import Callable

import pytest

import yalexs_ble
from yalexs_ble.activity_log import (
    AccessoryEvent,
    AllCodesDeleted,
    BCMTest,
    CodeAdded,
    CodeAddedv2,
    CodeDeleted,
    CodeDeletedv2,
    CodeOperation,
    CredentialAdded,
    CredentialDeleted,
    CredentialOperation,
    DialogReboot,
    DoorStateChanged,
    DPSInfo,
    FactoryReset,
    GetLogError,
    HomekeyOperation,
    KeypadClose,
    KeypadInfo,
    KeypadOpen,
    KeypadWrongCode,
    LockOperation,
    LogRecord,
    Tamper,
    _parse_log_event_packet,
)
from yalexs_ble.const import (
    RESPONSE_FRAME_LEN,
    DoorStatus,
    LockCred,
    LockStatus,
    OpCode,
    TamperType,
)
from yalexs_ble.util import _simple_checksum

# Captured GetLog replies.
KEYPAD_UNLOCK_SLOT_205 = bytes.fromhex("bb2d0072079aa176a333004bea14cd000200")
KEYPAD_UNLOCK_SLOT_200 = bytes.fromhex("bb2d00a4077a9e76a333004cdf14c8000200")
KEYPAD_UNLOCK_SLOT_UNKNOWN = bytes.fromhex("bb2d00d007299c76a3330049e414eeff0200")
KEYPAD_LOCK_BUTTON = bytes.fromhex("bb2d0056000b0500a0a176a3df14194a0200")
END_OF_LOG = bytes.fromhex("bb2d00de800200009aa176a3a8a176a30200")

# Captured GetLog replies from a Yale Unity L9000ER on 2026-10-25.
AUTO_RELOCK_LOCKED = bytes.fromhex("bb2d000e000505007baddd6a2017193f0200")
DOOR_STATE_CHANGED_SLOT_0 = bytes.fromhex("bb2d00080000030093aedd6a1f1719340200")
CREDENTIAL_OPERATION_RF_SLOT_7 = bytes.fromhex("bb2d00300e51addd6a01070013421f170200")
DOOR_CLOSED = bytes.fromhex("bb2d00a4205daddd6a010000000000000200")
DOOR_OPENED = bytes.fromhex("bb2d00ab2054addd6a030000000000000200")
# Captured from a Yale Unity L9000K3 on 2026-10-25.
INSIDE_BUTTON_LOCKED = bytes.fromhex("bb2d00d4000c0500a7eedd6a1914190f0200")
# Captured GetLog replies from a Yale Unity L9000ER on 2026-10-27.
DOOR_STATE_CHANGED_SLOT_255 = bytes.fromhex("bb2d001c000005ff0433e06a0817193d0200")
KEYPAD_INFO = bytes.fromhex("bb2d00c404922fe06ac30000008000000200")
CODE_OPERATION_SLOT_1 = bytes.fromhex("bb2d001d07fc2fe06a1300470b1701000200")

# The time stamp written into built frames, as hex in the frame and as a number.
TIME = "78563412"
TIME_STAMP = 0x12345678

# Bytes 5 to 15 of a built frame.
BODY = "0102030405060708090a0b"

# The fields of a built credential record: rf, slot 65518, unlocked and closed.
CREDENTIAL_FIELDS = {5: TIME, 9: "01", 10: "eeff", 12: "13", 13: "4b", 14: "ea14"}


def _built(log_type: int, fields: dict[int, str] | None = None) -> bytes:
    """Build a reply from the record layout; no lock sent a built frame.

    fields maps a byte offset to the hex written from that offset on.
    """
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0] = 0xBB
    frame[1] = 0x2D
    frame[4] = log_type
    for offset, value in (fields or {}).items():
        data = bytes.fromhex(value)
        frame[offset : offset + len(data)] = data
    frame[3] = _simple_checksum(frame)
    return bytes(frame)


def _case(
    record: Callable[..., LogRecord], frame: bytes, **values: object
) -> tuple[bytes, LogRecord]:
    """A captured or built frame and the record its bytes decode to."""
    return frame, record(raw=frame, **values)


def _case_id(case: tuple[bytes, LogRecord]) -> str:
    return type(case[1]).__name__


def _assert_record(record: LogRecord, expected: LogRecord) -> None:
    """Compare two records; the repr tells an enumeration member from its integer."""
    assert record == expected
    assert repr(record) == repr(expected)


@pytest.mark.parametrize(
    ("frame", "time_stamp", "battery_level_percent", "battery_level", "slot"),
    [
        (KEYPAD_UNLOCK_SLOT_205, 0xA376A19A, 75, 5354, 205),
        (KEYPAD_UNLOCK_SLOT_200, 0xA3769E7A, 76, 5343, 200),
        (KEYPAD_UNLOCK_SLOT_UNKNOWN, 0xA3769C29, 73, 5348, 65518),
    ],
)
def test_captured_code_operation_records(
    frame: bytes,
    time_stamp: int,
    battery_level_percent: int,
    battery_level: int,
    slot: int,
) -> None:
    """Captured frames: the three CodeOperation records."""
    _assert_record(
        _parse_log_event_packet(frame),
        CodeOperation(
            raw=frame,
            time_stamp=time_stamp,
            current_lock_state=LockStatus.UNLOCKED,
            current_door_state=DoorStatus.OPENED,
            slot=slot,
            error=0,
            battery_level=battery_level,
            battery_level_percent=battery_level_percent,
        ),
    )


def test_captured_lock_operation_record() -> None:
    """Captured frame: byte 15 is battery_level_percent (the vendor also says error)."""
    _assert_record(
        _parse_log_event_packet(KEYPAD_LOCK_BUTTON),
        LockOperation(
            raw=KEYPAD_LOCK_BUTTON,
            op_code=OpCode.ONE_TOUCH,
            current_lock_state=LockStatus.LOCKED,
            key_slot=0,
            time_stamp=0xA376A1A0,
            battery_level=5343,
            temperature=25,
            battery_level_percent=74,
        ),
    )


def test_captured_get_log_error_record() -> None:
    """Captured frame: the record an empty log answers with."""
    _assert_record(
        _parse_log_event_packet(END_OF_LOG),
        GetLogError(
            raw=END_OF_LOG,
            error=2,
            key_slot=0,
            log_count=0,
            dirty_bit=0,
            dirty_bit_set_time=0xA376A19A,
            dirty_bit_cleared_time=0xA376A1A8,
        ),
    )


def test_code_operation_reads_both_states_and_the_error() -> None:
    """Built frame: byte 9 holds the lock state low and the door state high."""
    frame = _built(0x07, {5: TIME, 9: "15", 10: "05"})
    record = _parse_log_event_packet(frame)
    assert isinstance(record, CodeOperation)
    assert record.current_lock_state is LockStatus.LOCKED
    assert record.current_door_state is DoorStatus.CLOSED
    assert record.error == 5


@pytest.mark.parametrize(
    ("log_type", "record_class"),
    [
        (0x0C, CredentialAdded),
        (0x0D, CredentialDeleted),
        (0x0E, CredentialOperation),
    ],
    ids=["CredentialAdded", "CredentialDeleted", "CredentialOperation"],
)
def test_credential_records_with_states(
    log_type: int, record_class: Callable[..., LogRecord]
) -> None:
    """Built frames: byte 12 holds the two states and the slot is two bytes."""
    frame = _built(log_type, CREDENTIAL_FIELDS)
    _assert_record(
        _parse_log_event_packet(frame),
        record_class(
            raw=frame,
            time_stamp=TIME_STAMP,
            credential_type=LockCred.RF,
            slot=65518,
            credential_error=None,
            current_lock_state=LockStatus.UNLOCKED,
            current_door_state=DoorStatus.CLOSED,
            battery_level=5354,
            battery_level_percent=75,
        ),
    )


def test_credential_operation_with_an_error() -> None:
    """Built frame: a high nibble of 0xF makes byte 12 the credential error."""
    record = _parse_log_event_packet(_built(0x0E, {12: "f3"}))
    assert isinstance(record, CredentialOperation)
    assert record.credential_error == 0xF3
    assert record.current_lock_state is None
    assert record.current_door_state is None


def test_credential_type_without_a_member_is_kept_as_unknown() -> None:
    """Built frame: credential type 3 has no name."""
    record = _parse_log_event_packet(_built(0x0E, {9: "03"}))
    assert isinstance(record, CredentialOperation)
    assert record.credential_type is LockCred(3)
    assert record.credential_type == 3
    assert record.credential_type.name == "UNKNOWN_03"


def test_an_open_enumeration_refuses_a_value_that_is_not_an_int() -> None:
    """Only an int becomes an UNKNOWN member; anything else is a ValueError."""
    with pytest.raises(ValueError, match="not a valid LockCred"):
        LockCred("03")  # type: ignore[arg-type]


def test_lock_operation_with_an_unnamed_op_code_is_returned() -> None:
    """Built frame: opCode 0x0D has no named member and is kept as UNKNOWN_0D."""
    record = _parse_log_event_packet(_built(0x00, {5: "0d", 6: "05"}))
    assert isinstance(record, LockOperation)
    assert record.op_code is OpCode(0x0D)
    assert record.op_code.value == 13
    assert record.op_code.name == "UNKNOWN_0D"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0x0B, LockStatus.INTEGRATED_OTHER_SYSTEM),
        (0x0D, LockStatus.MASTER_CODE_NOT_SET),
        (0x0E, LockStatus.DEFAULT_MASTER_CODE_SET),
        (0x0F, LockStatus.LOCK_NOT_HANDED),
        (0x10, LockStatus.SHABBAT_MODE),
        (0x11, LockStatus.INTERNAL_FORCED_LOCKED),
        (0x08, LockStatus.UNKNOWN),
    ],
    ids=["0x0b", "0x0d", "0x0e", "0x0f", "0x10", "0x11", "0x08"],
)
def test_lock_operation_lock_state_decodes_to_its_lock_status(
    value: int, expected: LockStatus
) -> None:
    """Built frames: a named lock state is its member, and 0x08 reads UNKNOWN."""
    record = _parse_log_event_packet(_built(0x00, {5: "0b", 6: f"{value:02x}"}))
    assert isinstance(record, LockOperation)
    assert record.current_lock_state is expected


def test_get_log_error_bit_fields() -> None:
    """Built frame: log_count crosses the byte boundary of the two bytes at 5."""
    record = _parse_log_event_packet(_built(0x80, {5: "ea2b"}))
    assert isinstance(record, GetLogError)
    assert record.error == 2
    assert record.dirty_bit == 1
    assert record.log_count == 0x2BE


def test_log_type_get_log_error_is_the_log_type_of_the_get_log_error() -> None:
    """The package exports LOG_TYPE_GET_LOG_ERROR, byte[4] of a GetLogError reply."""
    assert yalexs_ble.LOG_TYPE_GET_LOG_ERROR == END_OF_LOG[0x04] == 0x80


def test_the_dirty_bit_is_set_in_a_racing_reply_and_clear_at_the_logs_end() -> None:
    """The package exports GET_LOG_ERROR_DIRTY_BIT, bit 3 of a GetLogError's byte[5]."""
    # A GetLogError captured from a Yale lock, answering a GetLog that raced the
    # lock's write of a door record.
    racing = bytes.fromhex("bb2d00f0800a0000c542dd6ac542dd6a0200")
    assert racing[0x05] & yalexs_ble.GET_LOG_ERROR_DIRTY_BIT
    assert not END_OF_LOG[0x05] & yalexs_ble.GET_LOG_ERROR_DIRTY_BIT


@pytest.mark.parametrize("log_type", [0x00, 0x80], ids=["LockOperation", "GetLogError"])
def test_key_slot_is_byte_7(log_type: int) -> None:
    """Built frames: byte 7 is key_slot in a LockOperation and a GetLogError record."""
    record = _parse_log_event_packet(_built(log_type, {7: "07"}))
    assert isinstance(record, (LockOperation, GetLogError))
    assert record.key_slot == 7


def test_keypad_open_keycode() -> None:
    """Built frame: the seven code bytes print as 16 hex digits."""
    frame = _built(0x01, {5: TIME, 9: "123456ffffffff"})
    _assert_record(
        _parse_log_event_packet(frame),
        KeypadOpen(raw=frame, time_stamp=TIME_STAMP, keycode="123456FFFFFFFFFF"),
    )


def test_code_added_slot_and_code() -> None:
    """Built frame: the six code bytes are padded to 16 hex digits."""
    frame = _built(0x03, {5: TIME, 9: "07", 10: "1234ffffffff"})
    _assert_record(
        _parse_log_event_packet(frame),
        CodeAdded(
            raw=frame,
            time_stamp=TIME_STAMP,
            slot=7,
            code="1234FFFFFFFFFFFF",
        ),
    )


def test_code_added_v2_holds_its_code_in_hex_then_in_decimal() -> None:
    """Built frame: the code is one little-endian number, in hex, then in decimal."""
    frame = _built(0x0A, {5: TIME, 9: "0102", 11: "40e2010001"})
    _assert_record(
        _parse_log_event_packet(frame),
        CodeAddedv2(
            raw=frame,
            time_stamp=TIME_STAMP,
            slot=0x0201,
            code="000000010001E240(4295090752)",
        ),
    )


@pytest.mark.parametrize(
    "case",
    [
        _case(
            LockOperation,
            AUTO_RELOCK_LOCKED,
            op_code=OpCode.AUTO_RELOCK,
            current_lock_state=LockStatus.LOCKED,
            key_slot=0,
            time_stamp=0x6ADDAD7B,
            battery_level=5920,
            temperature=25,
            battery_level_percent=63,
        ),
        _case(
            LockOperation,
            INSIDE_BUTTON_LOCKED,
            op_code=OpCode.INSIDE_BUTTON,
            current_lock_state=LockStatus.LOCKED,
            key_slot=0,
            time_stamp=0x6ADDEEA7,
            battery_level=5145,
            temperature=25,
            battery_level_percent=15,
        ),
        _case(
            LockOperation,
            DOOR_STATE_CHANGED_SLOT_0,
            op_code=OpCode.DOOR_STATE_CHANGED,
            current_lock_state=LockStatus.UNLOCKED,
            key_slot=0,
            time_stamp=0x6ADDAE93,
            battery_level=5919,
            temperature=25,
            battery_level_percent=52,
        ),
        _case(
            LockOperation,
            DOOR_STATE_CHANGED_SLOT_255,
            op_code=OpCode.DOOR_STATE_CHANGED,
            current_lock_state=LockStatus.LOCKED,
            key_slot=255,
            time_stamp=0x6AE03304,
            battery_level=5896,
            temperature=25,
            battery_level_percent=61,
        ),
        _case(
            KeypadWrongCode,
            _built(0x02, {5: TIME, 9: "987654321fffff"}),
            time_stamp=TIME_STAMP,
            keycode="987654321FFFFFFF",
        ),
        _case(
            KeypadInfo,
            KEYPAD_INFO,
            time_stamp=0x6AE02F92,
            battery_level=195,
            stats=0x80000000,
        ),
        _case(
            CodeDeleted, _built(0x05, {5: TIME, 9: "07"}), time_stamp=TIME_STAMP, slot=7
        ),
        _case(AllCodesDeleted, _built(0x06, {5: TIME, 9: "01"}), time_stamp=TIME_STAMP),
        _case(
            CodeOperation,
            CODE_OPERATION_SLOT_1,
            time_stamp=0x6AE02FFC,
            current_lock_state=LockStatus.UNLOCKED,
            current_door_state=DoorStatus.CLOSED,
            slot=1,
            error=0,
            battery_level=5899,
            battery_level_percent=71,
        ),
        _case(
            KeypadClose,
            _built(0x08, {5: TIME, 9: "1234ffffffffff"}),
            time_stamp=TIME_STAMP,
            keycode="1234FFFFFFFFFFFF",
        ),
        _case(
            FactoryReset,
            _built(0x09, {5: TIME, 9: "01"}),
            time_stamp=TIME_STAMP,
            reset_source=1,
        ),
        _case(
            CodeDeletedv2,
            _built(0x0B, {5: TIME, 9: "eeff"}),
            time_stamp=TIME_STAMP,
            slot=65518,
        ),
        _case(
            CredentialOperation,
            CREDENTIAL_OPERATION_RF_SLOT_7,
            time_stamp=0x6ADDAD51,
            credential_type=LockCred.RF,
            slot=7,
            credential_error=None,
            current_lock_state=LockStatus.UNLOCKED,
            current_door_state=DoorStatus.CLOSED,
            battery_level=5919,
            battery_level_percent=66,
        ),
        _case(
            Tamper,
            _built(0x0F, {5: TIME, 9: "0e00"}),
            time_stamp=TIME_STAMP,
            tamper_type=TamperType.TOO_MANY_AUTH_ERRORS_FACE_SCAN_CLEARED,
        ),
        _case(
            Tamper,
            _built(0x0F, {5: TIME, 9: "0f01"}),
            time_stamp=TIME_STAMP,
            tamper_type=TamperType(0x10F),
        ),
        _case(
            BCMTest,
            _built(0x10, {5: TIME, 9: "03", 10: "3412", 12: "04030201"}),
            time_stamp=TIME_STAMP,
            error=3,
            seconds=0x1234,
            adv_counter=0x01020304,
        ),
        _case(
            AccessoryEvent,
            _built(0x11, {5: TIME, 9: "07", 10: "aabbccddeeff"}),
            time_stamp=TIME_STAMP,
            accessory_event_type=7,
        ),
        _case(
            HomekeyOperation,
            _built(0x12, {5: TIME, 9: "15", 10: "02", 11: "3c", 12: "04030201"}),
            time_stamp=TIME_STAMP,
            current_lock_state=LockStatus.LOCKED,
            door_lock_state_high_nibble=1,
            battery_level_decivolt=60,
            key_id=0x01020304,
            error=2,
        ),
        _case(
            DPSInfo,
            _built(0x13, {5: TIME, 9: "4b"}),
            time_stamp=TIME_STAMP,
            battery_level_percent=75,
        ),
        _case(
            DoorStateChanged,
            DOOR_CLOSED,
            time_stamp=0x6ADDAD5D,
            current_door_state=DoorStatus.CLOSED,
        ),
        _case(
            DoorStateChanged,
            DOOR_OPENED,
            time_stamp=0x6ADDAD54,
            current_door_state=DoorStatus.OPENED,
        ),
        _case(
            DoorStateChanged,
            _built(0x20, {5: TIME, 9: "02"}),
            time_stamp=TIME_STAMP,
            current_door_state=DoorStatus.AJAR,
        ),
        _case(
            DoorStateChanged,
            _built(0x20, {5: TIME, 9: "07"}),
            time_stamp=TIME_STAMP,
            current_door_state=DoorStatus.UNKNOWN,
        ),
        _case(
            DialogReboot,
            _built(0x40, {5: TIME, 9: "15", 10: "23", 11: "07", 12: "04030201"}),
            time_stamp=TIME_STAMP,
            lock_state=LockStatus.LOCKED,
            door_state=DoorStatus.CLOSED,
            num_ble_conn=2,
            reboot_reason=3,
            task_id=7,
            pc=0x01020304,
        ),
    ],
    ids=_case_id,
)
def test_each_other_record_reads_its_layout(case: tuple[bytes, LogRecord]) -> None:
    """Captured frames where a lock sent one, built frames otherwise."""
    frame, expected = case
    _assert_record(_parse_log_event_packet(frame), expected)


@pytest.mark.parametrize(
    ("log_type", "record_class"),
    [
        (0x00, LockOperation),
        (0x01, KeypadOpen),
        (0x02, KeypadWrongCode),
        (0x03, CodeAdded),
        (0x04, KeypadInfo),
        (0x05, CodeDeleted),
        (0x06, AllCodesDeleted),
        (0x07, CodeOperation),
        (0x08, KeypadClose),
        (0x09, FactoryReset),
        (0x0A, CodeAddedv2),
        (0x0B, CodeDeletedv2),
        (0x0C, CredentialAdded),
        (0x0D, CredentialDeleted),
        (0x0E, CredentialOperation),
        (0x0F, Tamper),
        (0x10, BCMTest),
        (0x11, AccessoryEvent),
        (0x12, HomekeyOperation),
        (0x13, DPSInfo),
        (0x20, DoorStateChanged),
        (0x40, DialogReboot),
        (0x80, GetLogError),
        (0x14, LogRecord),
        (0x15, LogRecord),
        (0x16, LogRecord),
        (0x17, LogRecord),
        (0x18, LogRecord),
        (0x19, LogRecord),
        (0x1A, LogRecord),
        (0x1D, LogRecord),
        (0x1E, LogRecord),
    ],
    ids=lambda value: f"0x{value:02X}" if isinstance(value, int) else value.__name__,
)
def test_a_common_log_type_gives_its_record_and_any_other_a_plain_one(
    log_type: int, record_class: type[LogRecord]
) -> None:
    """Built frames: a common log_type gives its record, any other a plain LogRecord."""
    frame = _built(log_type, {5: BODY})
    record = _parse_log_event_packet(frame)
    assert type(record) is record_class
    assert record.raw == frame


def test_lock_operation_reads_op_code_0x13_and_lock_state_0x11_as_their_members() -> (
    None
):
    """Built frame: opCode 0x13 and lock state 0x11 read as their members."""
    record = _parse_log_event_packet(_built(0x00, {5: "13", 6: "11"}))
    assert isinstance(record, LockOperation)
    assert record.op_code is OpCode.SHABBAT_MODE
    assert record.current_lock_state is LockStatus.INTERNAL_FORCED_LOCKED
