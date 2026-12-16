from __future__ import annotations

import asyncio
import bisect
import logging
import math
import os
from collections.abc import AsyncGenerator, Callable, Iterable
from itertools import takewhile
from time import time
from typing import Any, TypeVar, cast

from bleak import BleakError
from bleak.backends import BleakBackend
from bleak_retry_connector import (
    BLEAK_RETRY_EXCEPTIONS,
    MAX_CONNECT_ATTEMPTS,
    BleakClientWithServiceCache,
    BLEDevice,
    establish_connection,
)

from . import util
from .const import (
    FIRMWARE_REVISION_CHARACTERISTIC,
    LOG_TYPE_GET_LOG_ERROR,
    MECHANICAL_OPERATION_ERRORS,
    MODEL_NUMBER_CHARACTERISTIC,
    RESPONSE_FRAME_LEN,
    SERIAL_NUMBER_CHARACTERISTIC,
    VALUE_TO_DOOR_STATUS,
    VALUE_TO_LOCK_STATUS,
    VALUE_TO_OPERATION_ERROR,
    BatteryState,
    Commands,
    DoorStatus,
    ExchangeTimes,
    LockInfo,
    LockStateValue,
    LockStatus,
    Magic,
    OperationError,
    RtcWrite,
    StatusReply,
    StatusType,
)
from .secure_session import SecureSession
from .session import (
    OPERATION_RESPONSE_TIMEOUT,
    AuthError,
    DisconnectedError,
    KeycodeError,
    OperationFailedError,
    OperationProgress,
    ResponseError,
    Session,
    UnityParameterError,
    YaleXSBLEError,
    _disconnect_client,
)

_LOGGER = logging.getLogger(__name__)

LOCK_INFO_TIMEOUT = 3
LOCK_INFO_ATTEMPTS = 2

# Upper bound on the records read in one drain of the activity log
MAX_ACTIVITY_RECORDS = 32

# Operation byte that makes an Unlock command an unlatch (retract the latch).
UNLATCH_OPERATION_BYTE = 0x0A

# Operation byte (byte[4]) that makes a Lock command securemode.
SECUREMODE_OPERATION_BYTE = 0x04

# The least time sync_rtc leaves between choosing its second and that second's
# moment; chosen, not measured.
RTC_SEND_LEAD = 0.005

AA_BATTERY_VOLTAGE_TO_PERCENTAGE = (
    (1.55, 100),
    (1.549, 97),
    (1.548, 95),
    (1.547, 94),  # confirmed
    (1.49075, 93),  # confirmed
    (1.49, 90),
    (1.471, 85),  # confirmed
    (1.46, 80),
    (1.45, 75),
    (1.40, 70),
    (1.39, 65),
    (1.38, 60),
    (1.37, 55),
    (1.36, 50),
    (1.35, 45),
    (1.34, 40),
    (1.33, 35),
    (1.32, 30),
    (1.31, 28),
    (1.30, 27),
    (1.29, 25),
    (1.28, 20),
    (1.27, 15),
    (1.26, 10),
    (1.25, 5),
    (1.24, 0),
)
AA_BATTERY_VOLTAGE_LIST = [
    voltage for voltage, _ in sorted(AA_BATTERY_VOLTAGE_TO_PERCENTAGE)
]
AA_BATTERY_VOLTAGE_MAP = dict(AA_BATTERY_VOLTAGE_TO_PERCENTAGE)
WrapFuncType = TypeVar("WrapFuncType", bound=Callable[..., Any])


def raise_if_not_connected(func: WrapFuncType) -> WrapFuncType:
    """Define a wrapper to raise if we are not connected to the lock."""

    async def _async_wrap_connected_operation(
        self: Lock, *args: Any, **kwargs: Any
    ) -> None:
        """Wrap a function to make sure the lock is connected."""
        if not self.is_connected:
            raise DisconnectedError("Lock is not connected")
        return await func(self, *args, **kwargs)

    return cast(WrapFuncType, _async_wrap_connected_operation)


def convert_voltage_to_percentage(voltage: float) -> int:
    """Convert voltage to percentage."""
    pos = bisect.bisect_left(AA_BATTERY_VOLTAGE_LIST, voltage)
    if pos != 0:
        pos -= 1
    return AA_BATTERY_VOLTAGE_MAP[AA_BATTERY_VOLTAGE_LIST[pos]]


def response_matcher(
    opcode: int,
    *,
    magic: Magic | tuple[Magic, ...] = Magic.RESPONSE,
    offset: int | None = None,
    length: int = 1,
    value: int | None = None,
    min_length: int | None = None,
) -> Callable[[bytes], bool]:
    """Return a matcher for a frame with magic at byte 0 and opcode at byte 1.

    offset, length and value name one field, read little-endian, that must also equal
    value. min_length defaults to the bytes the match reads. Raises TypeError for a
    bool or a non-int opcode, offset, length, value or min_length, and ValueError for a
    call formed wrongly.
    """
    magics = magic if isinstance(magic, tuple) else (magic,)
    _validate_unsigned(opcode, 1, "Opcode")
    _validate_int(length, "Field length")
    if offset is not None:
        _validate_int(offset, "Field offset")
    if value is not None:
        _validate_int(value, "Field value")
    if min_length is not None:
        _validate_int(min_length, "Least frame length")
    if (offset is None) != (value is None):
        raise ValueError(
            f"Field needs both offset and value: offset {offset}, value {value}"
        )
    if offset is None and length != 1:
        raise ValueError(f"Field length needs offset and value: length {length}")
    if not magics:
        raise ValueError(f"Magic tuple is empty: {magic}")
    if not all(isinstance(member, Magic) for member in magics):
        raise ValueError(f"Magic is not a Magic member or a tuple of members: {magic}")
    if length < 1:
        raise ValueError(f"Field length is below 1: {length}")
    end = None if offset is None else offset + length
    least = 0x02 if end is None else max(0x02, end)
    if offset is not None and not 0 <= offset <= RESPONSE_FRAME_LEN - length:
        raise ValueError(
            f"Field outside the frame's {RESPONSE_FRAME_LEN} bytes: "
            f"offset {offset}, length {length}"
        )
    if value is not None and not 0 <= value < 1 << 8 * length:
        raise ValueError(
            f"Field value is not an unsigned {length}-byte value "
            f"(0 to 0x{(1 << 8 * length) - 1:X}): {value}"
        )
    if min_length is None:
        min_length = least
    elif not least <= min_length <= RESPONSE_FRAME_LEN:
        raise ValueError(
            f"Least frame length out of range ({least} to {RESPONSE_FRAME_LEN}): "
            f"{min_length}"
        )
    field = None if value is None else value.to_bytes(length, "little")

    def matches(data: bytes) -> bool:
        return (
            len(data) >= min_length
            and data[0x00] in magics
            and data[0x01] == opcode
            and (field is None or data[offset:end] == field)
        )

    return matches


def _parameter_response_matcher(opcode: int, parameter: int) -> Callable[[bytes], bool]:
    """Match the Magic.RESPONSE reply with a command's opcode at byte 1.

    The reply also has the command's id at byte 4. A command's acknowledgment
    (Magic.ACKNOWLEDGE), which may precede the response, is not matched: its value
    field holds zero on a read and the written value on a write.
    """
    return response_matcher(opcode, offset=0x04, value=parameter, min_length=0x0C)


def _poll_response_matcher(
    opcode: int, subtype: int | None = None
) -> Callable[[bytes], bool]:
    """Match the Magic.RESPONSE frame answering one status poll.

    An answer carries the polled opcode in byte[1] and declares its own status
    type in byte[4], which the poll compares against the one it asked for.

    The plain wait accepts the first valid frame, so an unsolicited push
    arriving mid-wait was taken as the poll answer and read at the offsets the
    poll expected: a door-status push answering a battery poll had its door
    byte read as a voltage, which is the recurring near-zero battery reading
    seen in the field. Typing every status-poll wait keeps a foreign frame on
    the state callback path where it belongs, and the response timeout is the
    backstop for a poll the lock never answers. GETLOG declares a record
    type in byte[4] rather than a status type, so it matches on the opcode
    alone; an acknowledgment carries back the request's own byte[4], which is
    zero for that command and reads as a lock operation record, so requiring
    the Magic.RESPONSE frame keeps an acknowledgment from being returned as a record.
    """
    if subtype is None:
        return response_matcher(opcode, min_length=0x05)
    return response_matcher(opcode, offset=0x04, value=subtype)


# Opcodes whose frames carry no lock state; their results go to the waiting command.
NO_STATE_OPCODES = frozenset(
    {
        Commands.KEYCODE_SET.value,
        Commands.KEYCODE_CLEAR.value,
        Commands.KEYCODE_CLEAR_ALL.value,
        Commands.KEYCODE_ACCESS.value,
        Commands.KEYCODE_COMMIT.value,
        Commands.KEYCODE_GET.value,
        Commands.GETLOG.value,
        Commands.SETRTC.value,
        Commands.TIMEZONE_INFO.value,
        Commands.READSETTING.value,
        Commands.WRITESETTING.value,
        Commands.SETUNITY.value,
        Commands.GETUNITY.value,
    }
)
KEYCODE_ACCESS_ALWAYS = 0x80
KEYCODE_CREDENTIAL_PIN = 0x00
KEYCODE_CREDENTIAL_INSIDE_DOOR_PIN = 0x05
# Every credential type, and the type set_keycode_schedule sends by default.
KEYCODE_CREDENTIAL_ALL = 0xFF
# Result code of a Magic.RESPONSE op-response or keycode result.
RESULT_BYTE = 0x0F


# The fields of a keycode reply that must equal the command's, by opcode (the Set's PIN
# field on its digits); for the Set, Access and Commit, each is a field one of the
# vendor's apps compares.
_KEYCODE_REPLY_FIELDS: dict[int, tuple[slice, ...]] = {
    Commands.KEYCODE_SET.value: (slice(0x04, 0x0B),),
    Commands.KEYCODE_ACCESS.value: (slice(0x04, 0x0D),),
    Commands.KEYCODE_COMMIT.value: (slice(0x0B, 0x0E),),
    Commands.KEYCODE_GET.value: (slice(0x04, 0x06),),
    Commands.KEYCODE_CLEAR.value: (),
    Commands.KEYCODE_CLEAR_ALL.value: (),
}
# The keycode replies that hold a result at byte 15; the Set and Access replies do not.
_KEYCODE_RESULT_OPCODES = frozenset(
    {
        Commands.KEYCODE_CLEAR.value,
        Commands.KEYCODE_CLEAR_ALL.value,
        Commands.KEYCODE_COMMIT.value,
        Commands.KEYCODE_GET.value,
    }
)
# set_keycode_schedule's reply must also return the slot at bytes 14 and 15; neither
# of the vendor's apps compares the credential type at byte 13.
_KEYCODE_SCHEDULE_REPLY_FIELDS = (
    *_KEYCODE_REPLY_FIELDS[Commands.KEYCODE_ACCESS.value],
    slice(0x0E, 0x10),
)


def _keycode_digits(encoded: bytes | bytearray) -> str:
    """Return a PIN field's digits, its nibbles before the first one above 9."""
    return "".join(takewhile(str.isdigit, encoded.hex()))


def _keycode_fields_match(
    command: bytearray, fields: tuple[slice, ...] | None = None
) -> Callable[[bytes], bool]:
    """Compare a keycode reply's fields with the command's, by _KEYCODE_REPLY_FIELDS.

    fields replaces the opcode's entry.
    """
    if fields is None:
        fields = _KEYCODE_REPLY_FIELDS[command[0x01]]
    value: Callable[[bytes | bytearray], object] = (
        _keycode_digits if command[0x01] == Commands.KEYCODE_SET.value else bytes
    )

    def matches(data: bytes) -> bool:
        return all(value(data[field]) == value(command[field]) for field in fields)

    return matches


def validate_keycode_slot(slot: int) -> None:
    """Raise TypeError or ValueError for a keycode slot the frame cannot hold."""
    _validate_unsigned(slot, 2, "Keycode slot")


def validate_credential_type(credential_type: int) -> None:
    """Raise TypeError or ValueError for a credential type the frame cannot hold."""
    _validate_unsigned(credential_type, 1, "Credential type")


def validate_keycode_access(access_type: int, start_time: int, end_time: int) -> None:
    """Check only that each value fits its field.

    What a value means is between the consumer and its lock.
    """
    _validate_unsigned(access_type, 1, "access_type")
    _validate_unsigned(start_time, 4, "start_time")
    _validate_unsigned(end_time, 4, "end_time")


def _type_error(name: str, value: object, expected: str) -> TypeError:
    """Return the TypeError for name's value, which is not of the expected type."""
    return TypeError(
        f"{name} has type {type(value).__name__}, not {expected}: {value!r}"
    )


def _validate_int(value: object, name: str) -> int:
    """Return value, or raise TypeError for a bool or a value that is not an int."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise _type_error(name, value, "int")
    return value


def _validate_int_or_float(value: object, name: str) -> float:
    """Return value, or raise TypeError for a bool or a value that is not an int or
    float."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _type_error(name, value, "int or float")
    return value


def _validate_unsigned(value: object, length: int, name: str) -> None:
    """Raise TypeError for a bool or a non-int, and ValueError for a value outside
    length unsigned bytes."""
    maximum = (1 << 8 * length) - 1
    if not 0 <= _validate_int(value, name) <= maximum:
        word = {1: "one", 2: "two", 4: "four"}[length]
        raise ValueError(
            f"{name} is not an unsigned {word}-byte value (0 to 0x{maximum:X}): {value}"
        )


def validate_parameter_id(parameter: int) -> None:
    """Raise TypeError or ValueError for a parameter id the frame cannot hold."""
    _validate_unsigned(parameter, 1, "Parameter id")


def validate_parameter_value(value: int) -> None:
    """Raise TypeError or ValueError for a parameter value the frame cannot hold."""
    _validate_unsigned(value, 4, "Parameter value")


def validate_unity_parameter_value(value: int) -> None:
    """Raise TypeError or ValueError for a Unity parameter value a byte cannot hold."""
    _validate_unsigned(value, 1, "Unity parameter value")


def validate_status_type(status_type: int) -> None:
    """Raise TypeError or ValueError for a status type the frame cannot hold."""
    _validate_unsigned(status_type, 1, "Status type")


def validate_rtc_timestamp(timestamp: int) -> None:
    """Raise TypeError or ValueError for a timestamp set_rtc does not accept."""
    _validate_unsigned(timestamp, 4, "Clock timestamp")


def validate_rtc_offset(offset: float) -> None:
    """Raise TypeError or ValueError for an offset sync_rtc does not accept."""
    if not math.isfinite(_validate_int_or_float(offset, "Clock offset")):
        raise ValueError(f"Clock offset is not finite: {offset}")


def validate_timezone_info(payload: bytes | bytearray) -> None:
    """Raise TypeError or ValueError for a time zone payload that is not 12 bytes."""
    if not isinstance(payload, bytes | bytearray):
        raise _type_error("Time zone payload", payload, "bytes or bytearray")
    if len(payload) != 12:
        raise ValueError(f"Time zone payload is not 12 bytes: {len(payload)}")


def _ack_matcher(opcode: int, operation_byte: int) -> Callable[[bytes], bool]:
    """Match a command's acknowledgment (Magic.ACKNOWLEDGE + opcode + operation byte).

    The operation byte tells a securemode acknowledgment from a plain lock's.
    """
    return response_matcher(
        opcode, magic=Magic.ACKNOWLEDGE, offset=0x04, value=operation_byte
    )


def _operation_response_matcher(opcode: int) -> Callable[[bytes], bool]:
    """Match the Magic.RESPONSE result frame for opcode.

    The floor admits the result byte. The operation byte is not matched: a
    securemode command has 0x04 there and its op-response has 0x00.
    """
    return response_matcher(opcode, min_length=RESULT_BYTE + 1)


def _first_reply_matcher(opcode: int) -> Callable[[bytes], bool]:
    """Match a Magic.ACKNOWLEDGE or Magic.RESPONSE frame whose byte 1 is opcode.

    Byte 4 is not matched, whatever it holds.
    """
    return response_matcher(opcode, magic=(Magic.ACKNOWLEDGE, Magic.RESPONSE))


class ActivityLogOverrunError(ResponseError):
    """The activity log did not end within the read cap."""


_GETLOG_MATCHER = _poll_response_matcher(Commands.GETLOG.value)
_SETRTC_REPLY_MATCHER = _first_reply_matcher(Commands.SETRTC.value)
_SHUTDOWN_END_ERRORS = (*BLEAK_RETRY_EXCEPTIONS, YaleXSBLEError)


class Lock:
    def __init__(
        self,
        ble_device_callback: Callable[[], BLEDevice],
        keyString: str,
        keyIndex: int,
        name: str,
        state_callback: Callable[[Iterable[LockStateValue]], None],
        info: LockInfo | None = None,
        disconnect_callback: Callable[[], None] | None = None,
        op_response_callback: Callable[[], None] | None = None,
    ) -> None:
        self.ble_device_callback = ble_device_callback
        self.key = bytes.fromhex(keyString)
        self.key_index = keyIndex
        self.name = name
        self.session: Session | None = None
        self.secure_session: SecureSession | None = None
        self.is_secure = False
        self._lock = asyncio.Lock()
        self._lock_info = info
        # Set while a lease holds the lock, whose frames are the holder's traffic.
        self._leased = False
        self.client: BleakClientWithServiceCache | None = None
        self._state_callback = state_callback
        # Called on every LOCK/UNLOCK op-response, ours or not.
        self._op_response_callback = op_response_callback
        self._disconnected = False
        self._connect_unfinished = False
        self._disconnect_callback = disconnect_callback
        self._disconnected_futures: set[asyncio.Future[None]] = set()
        self._failed_write_disconnects: set[asyncio.Task[None]] = set()
        self._closing = asyncio.Event()
        # Set once a disconnect request on a BlueZ client has raised.
        self._disconnect_request_raised = False
        self._second_disconnect: asyncio.Task[None] | None = None

    def set_name(self, name: str) -> None:
        self.name = name

    def disconnected(self, *args: Any, **kwargs: Any) -> None:
        _LOGGER.debug("%s: Disconnected from lock callback", self.name)
        self._disconnected = True
        self.interrupt_exchanges()
        self._disconnected_futures.clear()
        if self._disconnect_request_raised and self._second_disconnect is None:
            self._start_second_disconnect()
        if self._disconnect_callback:
            self._disconnect_callback()

    def mark_closing(self) -> None:
        """Refuse every later write of either session but the close's own."""
        self._closing.set()

    def interrupt_exchanges(self) -> None:
        """End every exchange waiting on either session with DisconnectedError."""
        for future in self._disconnected_futures:
            if not future.done():
                future.set_result(None)

    async def connect(self, max_attempts: int = MAX_CONNECT_ATTEMPTS) -> None:
        """Connect to the lock."""
        _LOGGER.debug(
            "%s: Connecting to the lock",
            self.name,
        )
        self._connect_unfinished = True
        try:
            self.client = await establish_connection(
                BleakClientWithServiceCache,
                self.ble_device_callback(),
                self.name,
                self.disconnected,
                use_services_cache=True,
                ble_device_callback=self.ble_device_callback,
                max_attempts=max_attempts,
            )
        except (TimeoutError, BleakError) as err:
            # The caller gets the failure and decides whether to retry, so it
            # is logged at debug.
            _LOGGER.debug(
                "%s: Failed to connect to the lock: %s",
                self.name,
                util._exc_cause(err),
            )
            raise
        _LOGGER.debug("%s: Connected", self.name)

        self.session = Session(
            self.client,
            self.name,
            self._lock,
            self._disconnected_futures,
            self._failed_write_disconnects,
            self._closing,
            self._internal_state_callback,
            self._after_failed_disconnect,
        )
        self.secure_session = SecureSession(
            self.client,
            self.name,
            self._lock,
            self._disconnected_futures,
            self._failed_write_disconnects,
            self._closing,
            self.key_index,
            self._after_failed_disconnect,
        )
        session = self.session
        secure_session = self.secure_session
        _char_map = {
            session._read_characteristic: session.read_characteristic,
            session._write_characteristic: session.write_characteristic,
            secure_session._read_characteristic: secure_session.read_characteristic,
            secure_session._write_characteristic: secure_session.write_characteristic,
        }
        for char_uuid, char in _char_map.items():
            if not char:
                await self._handle_missing_characteristic(char_uuid)

        # Order matters here, we must start notify for the secure session before
        # the non-secure session
        await self.secure_session.start_notify()
        try:
            await self._setup_session()
        except BleakError as err:
            error_desc = str(err).lower()
            if "invalid handle" in error_desc:
                await self._handle_missing_characteristic(error_desc)
            raise
        await self.session.start_notify()
        self._connect_unfinished = False

    async def _handle_missing_characteristic(self, char_uuid: str) -> None:
        """Handle missing characteristic."""
        self.secure_session = None
        self.session = None
        client = cast(BleakClientWithServiceCache, self.client)
        _LOGGER.warning(
            "%s: Missing characteristic %s; Clearing cache", self.name, char_uuid
        )
        await client.clear_cache()
        raise BleakError(f"Missing characteristic {char_uuid}")

    def _parse_state(self, state: bytes) -> Iterable[LockStateValue] | None:
        if (
            state[0] in (Magic.ACKNOWLEDGE, Magic.RESPONSE)
            and state[1] in NO_STATE_OPCODES
        ):
            return ()  # Answered to the waiting command; carries no state
        if state[0] == Magic.RESPONSE:
            # Op-response for LOCK/UNLOCK (Magic.RESPONSE + 0x0A/0x0B), emitted when the
            # motor stops. The operation result is byte[15]: 0x00 = success,
            # any non-zero = failure (0x1E-0x23 = MECH_* motor stall / jam).
            if (
                state[1] in (Commands.LOCK.value, Commands.UNLOCK.value)
                and len(state) > RESULT_BYTE
            ):
                result = state[RESULT_BYTE]
                if self._op_response_callback is not None:
                    self._op_response_callback()
                if result != OperationError.COMM_SUCCESS:
                    solicited = self.session is not None and (
                        self.session.awaits_op_response(state)
                    )
                    if solicited and result in MECHANICAL_OPERATION_ERRORS:
                        # The caller learns of this failure from
                        # OperationFailedError; debug is enough here.
                        level = logging.DEBUG
                    else:
                        level = logging.WARNING
                    error = VALUE_TO_OPERATION_ERROR.get(result)
                    _LOGGER.log(
                        level,
                        "%s: Operation failed with result 0x%02X (%s)",
                        self.name,
                        result,
                        error.name if error else "unknown",
                    )
                    # Every failure needs a person at the lock, so all
                    # display as JAMMED.
                    return [LockStatus.JAMMED]
                return ()  # success: recognized, no state update
            if state[1] == Commands.GETSTATUS.value:
                if state[4] == StatusType.LOCK_ONLY.value:
                    return [self._parse_lock_status(state[0x08])]
                if state[4] == StatusType.DOOR_ONLY.value:
                    return [self._parse_door_status(state[0x08])]
                if state[4] == StatusType.DOOR_AND_LOCK.value:
                    return self._parse_lock_and_door_state(state)
                if state[4] == StatusType.BATTERY.value:
                    return [self._parse_battery_state(state)]
                # Any other status type holds no lock state, so the reply
                # publishes nothing; the call waiting for it returns its value.
                return ()
        elif state[0] == Magic.ACKNOWLEDGE and state[1] in (
            Commands.UNLOCK.value,
            Commands.LOCK.value,
        ):
            return ()  # Operation ack; state arrives in the Magic.RESPONSE op-response
        return None

    def _internal_state_callback(self, state: bytes) -> None:
        """Handle state change."""
        _LOGGER.debug("%s: State changed: %s", self.name, state.hex())
        parsed_state = self._parse_state(state)
        if parsed_state is None:
            # Unrecognized frame - surface it for diagnosis.
            _LOGGER.log(
                logging.DEBUG if self._leased else logging.INFO,
                "%s: Unknown state: %s",
                self.name,
                state.hex(),
            )
        elif parsed_state:
            # Non-empty iterable - emit the state(s) to the consumer.
            self._state_callback(parsed_state)
        # else: empty () - a recognized frame that carries no state update; ignore.

    async def _setup_session(self) -> None:
        """Setup the session."""
        assert self.session is not None  # nosec
        assert self.secure_session is not None  # nosec
        _LOGGER.debug("%s: Setting up the session", self.name)
        self.secure_session.set_key(self.key)
        handshake_keys = os.urandom(16)

        cmd = self.secure_session.build_command(0x01)
        util._copy(cmd, handshake_keys[0x00:0x08], destLocation=0x04)
        response = await self.secure_session.execute(
            cmd, "SEC_MOBILE_TO_LOCK_KEY_EXCHANGE"
        )
        if response[0x00] != 0x02:
            raise AuthError(
                "Authentication error: key or slot (key index) is incorrect: "
                "unexpected response to SEC_MOBILE_TO_LOCK_KEY_EXCHANGE: "
                + response.hex()
            )

        self.is_secure = True

        session_key = bytearray(16)
        util._copy(session_key, handshake_keys[0x00:0x08])
        util._copy(session_key, response[0x04:0x0C], destLocation=0x08)
        self.secure_session.set_key(session_key)

        # Send SEC_INITIALIZATION_COMMAND
        cmd = self.secure_session.build_command(0x03)
        util._copy(cmd, handshake_keys[0x08:0x10], destLocation=0x04)
        response = await self.secure_session.execute(cmd, "SEC_INITIALIZATION_COMMAND")
        if response[0] != 0x04:
            raise AuthError(
                "Authentication error: key or slot (key index) is incorrect: "
                "unexpected response to SEC_INITIALIZATION_COMMAND: " + response.hex()
            )
        self.session.set_key(session_key)
        self.secure_session.enable_cooldown()
        self.session.enable_cooldown()

    @raise_if_not_connected
    async def lock_info(self) -> LockInfo:
        """Probe the lock for information."""
        _LOGGER.debug("%s: Probing the lock", self.name)
        assert self.client is not None  # nosec
        # Read model first since it drives battery and door sense behavior.
        # Manufacturer name is not read because newer locks have a BLE
        # controller bug that corrupts ACL packets when reading that
        # characteristic, which kills the connection.
        char_uuids = (
            MODEL_NUMBER_CHARACTERISTIC,
            SERIAL_NUMBER_CHARACTERISTIC,
            FIRMWARE_REVISION_CHARACTERISTIC,
        )
        results: dict[str, str] = {}
        # Retried once: an empty model reads as no door sense, and the
        # consumer caches the result.
        missing: set[str] = set()
        for attempt in range(1, LOCK_INFO_ATTEMPTS + 1):
            timed_out = False
            try:
                async with util.asyncio_timeout(LOCK_INFO_TIMEOUT):
                    for char_uuid in char_uuids:
                        if char_uuid in results or char_uuid in missing:
                            continue
                        char = self.client.services.get_characteristic(char_uuid)
                        if not char:
                            missing.add(char_uuid)
                            _LOGGER.warning(
                                "%s: Characteristic %s not found", self.name, char_uuid
                            )
                            continue
                        try:
                            results[char_uuid] = (
                                (await self.client.read_gatt_char(char))
                                .decode()
                                .split("\0")[0]
                            )
                        # The read is radio input too: the BLE controller bug
                        # noted above corrupts packets, so the bytes may not be
                        # UTF-8. A bad read degrades to the fallback for that
                        # characteristic, like a failed one.
                        except (BleakError, UnicodeDecodeError) as err:
                            _LOGGER.warning(
                                "%s: Failed to read characteristic %s: %s",
                                self.name,
                                char_uuid,
                                util._exc_cause(err),
                            )
            except TimeoutError:
                timed_out = True
            model_known = (
                MODEL_NUMBER_CHARACTERISTIC in results
                or MODEL_NUMBER_CHARACTERISTIC in missing
            )
            if model_known and not timed_out:
                break
            if attempt == LOCK_INFO_ATTEMPTS:
                _LOGGER.warning(
                    "%s: Lock info incomplete after %d attempts, using %d partial "
                    "results",
                    self.name,
                    attempt,
                    len(results),
                )
            else:
                _LOGGER.debug(
                    "%s: Lock info incomplete with %d partial results, retrying",
                    self.name,
                    len(results),
                )
        # Use the BLE address as fallback serial to keep devices unique
        # in Home Assistant when the characteristic read fails.
        serial_fallback = self.ble_device_callback().address
        self._lock_info = LockInfo(
            manufacturer="Yale/August",
            model=results.get(MODEL_NUMBER_CHARACTERISTIC, ""),
            serial=results.get(SERIAL_NUMBER_CHARACTERISTIC, serial_fallback),
            firmware=results.get(FIRMWARE_REVISION_CHARACTERISTIC, "Unknown"),
        )
        return self._lock_info

    async def _execute_operation(
        self,
        opcode: int,
        operation_byte: int,
        command_name: str,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bool], None] | None = None,
        retry_after_write: bool = True,
    ) -> None:
        """Run a mechanical operation.

        Raises OperationFailedError on a reported failure. result_callback is
        told whether the op-response reported success, as the frame is handled.
        """
        assert self.session is not None  # nosec
        _LOGGER.debug("%s: Executing %s", self.name, command_name)

        def _on_result(response: bytes) -> None:
            if result_callback is not None:
                result_callback(response[RESULT_BYTE] == OperationError.COMM_SUCCESS)

        response = await self.session.execute_operation(
            self.session.build_operation_command(opcode, operation_byte),
            command_name,
            ack_matcher=_ack_matcher(opcode, operation_byte),
            response_matcher=_operation_response_matcher(opcode),
            response_timeout=OPERATION_RESPONSE_TIMEOUT,
            progress=OperationProgress(),
            write_success_callback=write_success_callback,
            result_callback=_on_result,
            retry_after_write=retry_after_write,
        )
        result = response[RESULT_BYTE]
        if result != OperationError.COMM_SUCCESS:
            raise OperationFailedError(
                command_name, VALUE_TO_OPERATION_ERROR.get(result, result)
            )
        _LOGGER.debug("%s: Finished %s", self.name, command_name)

    @raise_if_not_connected
    async def force_securemode(
        self,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bool], None] | None = None,
    ) -> None:
        """Force the lock into securemode; raises OperationFailedError on a failure."""
        await self._execute_operation(
            Commands.LOCK,
            SECUREMODE_OPERATION_BYTE,
            "force_securemode",
            write_success_callback,
            result_callback,
        )

    @raise_if_not_connected
    async def force_lock(
        self,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bool], None] | None = None,
    ) -> None:
        """Force the lock to lock; raises OperationFailedError on a failure."""
        await self._execute_operation(
            Commands.LOCK, 0x00, "force_lock", write_success_callback, result_callback
        )

    @raise_if_not_connected
    async def force_unlock(
        self,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bool], None] | None = None,
    ) -> None:
        """Force the lock to unlock; raises OperationFailedError on a failure."""
        await self._execute_operation(
            Commands.UNLOCK,
            0x00,
            "force_unlock",
            write_success_callback,
            result_callback,
        )

    @raise_if_not_connected
    async def force_unlatch(
        self,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bool], None] | None = None,
    ) -> None:
        """Retract the latch (momentary open).

        Returns on the latch pull, before the cycle ends. A failure after the
        write raises OperationIncompleteError, as a repeat opens the door again;
        a reported failure raises OperationFailedError.
        """
        await self._execute_operation(
            Commands.UNLOCK,
            UNLATCH_OPERATION_BYTE,
            "force_unlatch",
            write_success_callback,
            result_callback,
            retry_after_write=False,
        )

    async def _send_keycode(
        self, command: bytearray, fields: tuple[slice, ...] | None = None
    ) -> bytes:
        """Send a keycode command and return the reply its matcher takes.

        Raises KeycodeError when a reply that holds a result reports a failure.
        """
        assert self.session is not None  # nosec
        opcode = Commands(command[0x01])
        has_opcode = _operation_response_matcher(command[0x01])
        has_fields = _keycode_fields_match(command, fields)
        other_fields = False

        def matcher(data: bytes) -> bool:
            nonlocal other_fields
            if not has_opcode(data):
                return False
            if has_fields(data):
                return True
            other_fields = True
            return False

        try:
            reply = await self.session.execute(command, opcode.name, matcher)
        except TimeoutError as err:
            if other_fields:
                raise TimeoutError(f"no matching {opcode.name} reply") from err
            raise TimeoutError(f"no {opcode.name} reply") from err
        if (
            opcode in _KEYCODE_RESULT_OPCODES
            and (result := reply[RESULT_BYTE]) != OperationError.COMM_SUCCESS
        ):
            raise KeycodeError(opcode, VALUE_TO_OPERATION_ERROR.get(result, result))
        return reply

    def _keycode_slot_command(
        self, opcode: int, encoded: bytes, slot: int, credential_type: int
    ) -> bytearray:
        """Build the CLEAR or COMMIT frame: PIN field, slot and credential type."""
        assert self.session is not None  # nosec
        cmd = self.session.build_command(opcode)
        util._copy(cmd, encoded, destLocation=0x04)
        cmd[0x0B] = slot & 0xFF
        cmd[0x0C] = credential_type
        cmd[0x0D] = slot >> 8
        return cmd

    def _keycode_access_command(
        self, credential_type: int, access_type: int, start_time: int, end_time: int
    ) -> bytearray:
        """Build the KeyCode_Access frame: schedule and credential type."""
        assert self.session is not None  # nosec
        cmd = self.session.build_command(Commands.KEYCODE_ACCESS)
        cmd[0x04:0x08] = util._int_to_bytes(start_time, 4)
        cmd[0x08:0x0C] = util._int_to_bytes(end_time, 4)
        cmd[0x0C] = access_type
        cmd[0x0D] = credential_type
        return cmd

    @raise_if_not_connected
    async def get_keycode(self, slot: int) -> str | None:
        """Read the PIN in a keypad slot; None for a PIN field of seven 0xFF."""
        validate_keycode_slot(slot)
        assert self.session is not None  # nosec
        cmd = self.session.build_command(Commands.KEYCODE_GET)
        cmd[0x04:0x06] = util._int_to_bytes(slot, 2)
        response = await self._send_keycode(cmd)
        return util.decode_keycode_pin(response[0x06:0x0D])

    @raise_if_not_connected
    async def clear_keycode(
        self,
        slot: int,
        pin: str | None = None,
        *,
        credential_type: int = KEYCODE_CREDENTIAL_PIN,
    ) -> None:
        """Clear a keypad slot; the PIN field is pin, or seven 0xFF when pin is None."""
        validate_keycode_slot(slot)
        validate_credential_type(credential_type)
        if pin is None:
            encoded = b"\xff" * util.KEYCODE_PIN_BYTES
        else:
            encoded = util.encode_keycode_pin(pin)
        cmd = self._keycode_slot_command(
            Commands.KEYCODE_CLEAR, encoded, slot, credential_type
        )
        await self._send_keycode(cmd)

    @raise_if_not_connected
    async def clear_all_keycodes(self) -> None:
        """Clear the lock's keypad PINs with KeyCode_ClearAll."""
        assert self.session is not None  # nosec
        cmd = self.session.build_command(Commands.KEYCODE_CLEAR_ALL)
        await self._send_keycode(cmd)

    @raise_if_not_connected
    async def set_keycode(
        self,
        slot: int,
        pin: str,
        *,
        credential_type: int = KEYCODE_CREDENTIAL_PIN,
        access_type: int = KEYCODE_ACCESS_ALWAYS,
        start_time: int = 0,
        end_time: int = 0,
    ) -> None:
        """Program a PIN into a keypad slot.

        Sends KeyCode_Set, KeyCode_Access, and KeyCode_Commit; the slot is not
        cleared first. ``credential_type`` goes into all three frames.
        """
        validate_keycode_slot(slot)
        validate_credential_type(credential_type)
        encoded = util.encode_keycode_pin(pin)
        validate_keycode_access(access_type, start_time, end_time)
        assert self.session is not None  # nosec

        cmd = self.session.build_command(Commands.KEYCODE_SET)
        util._copy(cmd, encoded, destLocation=0x04)
        cmd[0x0C] = credential_type
        await self._send_keycode(cmd)

        cmd = self._keycode_access_command(
            credential_type, access_type, start_time, end_time
        )
        await self._send_keycode(cmd)

        cmd = self._keycode_slot_command(
            Commands.KEYCODE_COMMIT, encoded, slot, credential_type
        )
        await self._send_keycode(cmd)

    @raise_if_not_connected
    async def set_keycode_schedule(
        self,
        slot: int,
        credential_type: int = KEYCODE_CREDENTIAL_ALL,
        *,
        access_type: int = KEYCODE_ACCESS_ALWAYS,
        start_time: int = 0,
        end_time: int = 0,
    ) -> None:
        """Send a KeyCode_Access with the schedule, the credential type and the slot.

        The reply holds no result byte, so the call does not raise a KeycodeError.
        """
        validate_keycode_slot(slot)
        validate_credential_type(credential_type)
        validate_keycode_access(access_type, start_time, end_time)
        cmd = self._keycode_access_command(
            credential_type, access_type, start_time, end_time
        )
        cmd[0x0E:0x10] = util._int_to_bytes(slot, 2)
        await self._send_keycode(cmd, _KEYCODE_SCHEDULE_REPLY_FIELDS)

    async def securemode(self) -> None:
        """Set securemode unless already set; raises OperationFailedError on failure."""
        if (await self.lock_status()) != LockStatus.SECUREMODE:
            await self.force_securemode()

    async def lock(self) -> None:
        """Lock unless already locked; raises OperationFailedError on a failure."""
        if (await self.lock_status()) != LockStatus.LOCKED:
            await self.force_lock()

    async def unlock(self) -> None:
        """Unlock unless already unlocked; raises OperationFailedError on a failure."""
        if (await self.lock_status()) != LockStatus.UNLOCKED:
            await self.force_unlock()

    async def unlatch(self) -> None:
        """Unlatch; always runs, and raises OperationFailedError on a failure."""
        await self.force_unlatch()

    async def _execute_command(
        self,
        opcode: int,
        cmd_byte: int,
        command_name: str,
        response_matcher: Callable[[bytes], bool],
    ) -> tuple[bytes, ExchangeTimes]:
        assert self.session is not None  # nosec
        command = self.session.build_operation_command(opcode, cmd_byte)
        _LOGGER.debug("%s: send: [%s] [%s]", self.name, command.hex(), hex(cmd_byte))
        response, times = await self.session.execute_timed(
            command, command_name, response_matcher
        )
        _LOGGER.debug(
            "%s: response: [%s] [%s]", self.name, response.hex(), hex(cmd_byte)
        )
        return response, times

    def _parse_lock_and_door_state(
        self, response: bytes
    ) -> tuple[LockStatus, DoorStatus]:
        """Parse the lock and door state from the response."""
        return self._parse_lock_status(response[0x08]), self._parse_door_status(
            response[0x09]
        )

    def _parse_lock_status(self, lock_status: int) -> LockStatus:
        """Parse the lock state from the response."""
        lock_status_enum = VALUE_TO_LOCK_STATUS.get(lock_status, LockStatus.UNKNOWN)
        if lock_status_enum == LockStatus.UNKNOWN:
            _LOGGER.info(
                "%s: Unrecognized lock_status_str code: %s", self.name, hex(lock_status)
            )
        return lock_status_enum

    def _parse_door_status(self, door_status: int) -> DoorStatus:
        """Parse the door state from the response."""
        door_status_enum = VALUE_TO_DOOR_STATUS.get(door_status, DoorStatus.UNKNOWN)
        if door_status_enum == DoorStatus.UNKNOWN:
            _LOGGER.info(
                "%s: Unrecognized door_status_str code: %s", self.name, hex(door_status)
            )
        return door_status_enum

    @raise_if_not_connected
    async def lock_status(self) -> LockStatus:
        # We used to use 0x2F here but it seems to be broken on some locks
        response = await self._poll_status(StatusType.LOCK_ONLY, "lock_status")
        # The answering frame was already decoded and logged on the notify
        # path, so the bare lookup here keeps the unrecognized-code
        # diagnostic to one line per frame.
        return VALUE_TO_LOCK_STATUS.get(response[0x08], LockStatus.UNKNOWN)

    @raise_if_not_connected
    async def door_status(self) -> DoorStatus:
        # We used to use 0x2F here but it seems to be broken on some locks
        response = await self._poll_status(StatusType.DOOR_ONLY, "door_status")
        # The answering frame was already decoded and logged on the notify
        # path, so the bare lookup here keeps the unrecognized-code
        # diagnostic to one line per frame.
        return VALUE_TO_DOOR_STATUS.get(response[0x08], DoorStatus.UNKNOWN)

    def _parse_battery_state(self, response: bytes) -> BatteryState:
        """Parse the battery state from the response."""
        voltage = util._bytes_to_int(response[0x08:0x0A]) / 1000
        # The voltage is divided by 4 in the lock
        # since it uses 4 AA batteries. For the Li-ion
        # battery, this is likely wrong, but since we don't
        # currently have a way to detect the battery type,
        # this is the best we can do for now.
        percentage = convert_voltage_to_percentage(voltage / 4)
        return BatteryState(voltage, percentage)

    async def _poll_status(self, status_type: StatusType, name: str) -> bytes:
        """Send a GetStatus for status_type and return the reply of that subtype."""
        _LOGGER.debug("%s: Executing %s", self.name, name)
        response, _ = await self._execute_command(
            Commands.GETSTATUS,
            status_type,
            name,
            _poll_response_matcher(Commands.GETSTATUS.value, status_type.value),
        )
        _LOGGER.debug("%s: Finished executing %s", self.name, name)
        return response

    @raise_if_not_connected
    async def unread_event_count(self) -> int:
        """Read the activity log's unread count; the read removes no record.

        A negative count, signed at bytes 8 to 11, is not a depth and raises.
        """
        response = await self._poll_status(
            StatusType.LOCK_EVENTS_UNREAD, "unread_event_count"
        )
        count = util._bytes_to_int(response[0x08:0x0C], signed=True)
        if count < 0:
            raise ResponseError(f"Unread count {count} is not a depth")
        return count

    @raise_if_not_connected
    async def battery(self) -> BatteryState:
        response = await self._poll_status(StatusType.BATTERY, "battery")
        return self._parse_battery_state(response)

    @raise_if_not_connected
    async def get_parameter(self, parameter: int) -> int:
        """Read one parameter and return the value the lock reports."""
        validate_parameter_id(parameter)
        _LOGGER.debug("%s: Reading parameter 0x%02X", self.name, parameter)
        response, _ = await self._execute_command(
            Commands.READSETTING,
            parameter,
            "get_parameter",
            _parameter_response_matcher(Commands.READSETTING.value, parameter),
        )
        # Byte 5 is not read, because its meaning in a parameter response is not known.
        value = util._bytes_to_int(response[0x08:0x0C])
        _LOGGER.debug("%s: Parameter 0x%02X reads 0x%08X", self.name, parameter, value)
        return value

    @raise_if_not_connected
    async def set_parameter(self, parameter: int, value: int) -> int:
        """Write one parameter and return the value field of the lock's reply."""
        validate_parameter_id(parameter)
        validate_parameter_value(value)
        _LOGGER.debug(
            "%s: Writing parameter 0x%02X as 0x%08X", self.name, parameter, value
        )
        assert self.session is not None  # nosec
        command = self.session.build_operation_command(Commands.WRITESETTING, parameter)
        command[0x08:0x0C] = util._int_to_bytes(value, 4)
        response = await self.session.execute(
            command,
            "set_parameter",
            _parameter_response_matcher(Commands.WRITESETTING.value, parameter),
        )
        # Byte 5 is not read, as in get_parameter, and the reply's value is not
        # compared with the value written, because the library interprets no
        # parameter.
        answered = util._bytes_to_int(response[0x08:0x0C])
        _LOGGER.debug(
            "%s: Parameter 0x%02X write answered with 0x%08X",
            self.name,
            parameter,
            answered,
        )
        return answered

    @raise_if_not_connected
    async def get_unity_parameter(self, parameter: int) -> int:
        """Read one Unity parameter and return the value the lock reports.

        Raises UnityParameterError when the lock reports an error for the parameter.
        """
        validate_parameter_id(parameter)
        _LOGGER.debug("%s: Reading Unity parameter 0x%02X", self.name, parameter)
        response, _ = await self._execute_command(
            Commands.GETUNITY,
            parameter,
            "get_unity_parameter",
            _parameter_response_matcher(Commands.GETUNITY.value, parameter),
        )
        value = self._unity_reply_value(response, Commands.GETUNITY, parameter)
        _LOGGER.debug(
            "%s: Unity parameter 0x%02X reads 0x%02X", self.name, parameter, value
        )
        return value

    @raise_if_not_connected
    async def set_unity_parameter(self, parameter: int, value: int) -> int:
        """Write one Unity parameter and return the value in the lock's reply.

        Raises UnityParameterError when the lock reports an error for the parameter.
        """
        validate_parameter_id(parameter)
        validate_unity_parameter_value(value)
        _LOGGER.debug(
            "%s: Writing Unity parameter 0x%02X as 0x%02X", self.name, parameter, value
        )
        assert self.session is not None  # nosec
        command = self.session.build_operation_command(Commands.SETUNITY, parameter)
        command[0x05] = value
        response = await self.session.execute(
            command,
            "set_unity_parameter",
            _parameter_response_matcher(Commands.SETUNITY.value, parameter),
        )
        answered = self._unity_reply_value(response, Commands.SETUNITY, parameter)
        _LOGGER.debug(
            "%s: Unity parameter 0x%02X write answered with 0x%02X",
            self.name,
            parameter,
            answered,
        )
        return answered

    def _unity_reply_value(
        self, response: bytes, command: Commands, parameter: int
    ) -> int:
        """Return the value in a Unity reply's entry 0, or raise on its error byte."""
        if error := response[0x06]:
            raise UnityParameterError(command, parameter, error)
        return response[0x05]

    @raise_if_not_connected
    async def get_status(self, status_type: int) -> StatusReply:
        """Send a status poll and return its unsigned 32-bit value and its times."""
        validate_status_type(status_type)
        response, times = await self._execute_command(
            Commands.GETSTATUS,
            status_type,
            "get_status",
            _poll_response_matcher(Commands.GETSTATUS.value, status_type),
        )
        value = util._bytes_to_int(response[0x08:0x0C])
        _LOGGER.debug(
            "%s: Status type 0x%02X has the value 0x%08X", self.name, status_type, value
        )
        return StatusReply(value, times)

    @raise_if_not_connected
    async def sync_rtc(self, *, offset: float = 0.0) -> RtcWrite:
        """Set the lock's clock to the host's time plus offset seconds.

        The lock takes whole seconds, so the write is sent at the moment that gives
        the fraction. times holds when the request was written and when the reply
        that completed the call was received.
        """
        validate_rtc_offset(offset)
        assert self.session is not None  # nosec
        session = self.session

        async def fill_the_second_at_its_moment(command: bytearray) -> None:
            seconds = math.ceil(time() + offset + RTC_SEND_LEAD)
            while True:
                _validate_unsigned(seconds, 4, "Clock time")
                await asyncio.sleep(seconds - offset - time())
                if not session.cooling_down():
                    break
                # A notification during the wait restarted the cooldown, so the
                # write moves to the next second.
                seconds += 1
            command[0x04:0x08] = util._int_to_bytes(seconds, 4)
            _LOGGER.debug(
                "%s: Chose the second %d for the clock write", self.name, seconds
            )

        command = session.build_command(Commands.SETRTC)
        _, times = await session.execute_timed(
            command,
            "sync_rtc",
            _SETRTC_REPLY_MATCHER,
            prepare=fill_the_second_at_its_moment,
        )
        return RtcWrite(util._bytes_to_int(command[0x04:0x08]), times)

    @raise_if_not_connected
    async def set_rtc(self, timestamp: int) -> RtcWrite:
        """Set the lock's clock to timestamp, in seconds since 1970 UTC, as given.

        times holds when the request was written and when the reply that completed
        the call was received.
        """
        validate_rtc_timestamp(timestamp)
        assert self.session is not None  # nosec
        command = self.session.build_command(Commands.SETRTC)
        command[0x04:0x08] = util._int_to_bytes(timestamp, 4)
        _LOGGER.debug("%s: Setting the clock to %d", self.name, timestamp)
        _, times = await self.session.execute_timed(
            command, "set_rtc", _SETRTC_REPLY_MATCHER
        )
        return RtcWrite(timestamp, times)

    @raise_if_not_connected
    async def set_timezone_info(self, payload: bytes | bytearray) -> bytes:
        """Send the lock's time zone and return the lock's reply.

        payload is bytes 4 to 15 of the TimeZone_Info frame, sent as given; the
        return is bytes 4 to 15 of the lock's reply, unchanged.
        """
        validate_timezone_info(payload)
        _LOGGER.debug("%s: Setting the time zone to %s", self.name, payload.hex())
        assert self.session is not None  # nosec
        command = self.session.build_command(Commands.TIMEZONE_INFO)
        command[0x04:0x10] = payload
        response = await self.session.execute(
            command,
            "set_timezone_info",
            _operation_response_matcher(Commands.TIMEZONE_INFO.value),
        )
        return response[0x04:0x10]

    @raise_if_not_connected
    async def get_log(self) -> bytes:
        """Pop the oldest record from the lock's activity log."""
        assert self.session is not None  # nosec
        return await self.session.execute(
            self.session.build_command(Commands.GETLOG.value),
            "get_log",
            _GETLOG_MATCHER,
        )

    async def drain_lock_activity(self) -> AsyncGenerator[bytes]:
        """Yield each GetLog reply unchanged, ending after the GetLogError record.

        The next GetLog is sent when the caller asks for the next reply. Raises
        ActivityLogOverrunError past the read cap.
        """
        if not self.is_connected:
            raise DisconnectedError("Lock is not connected")
        _LOGGER.debug("%s: Executing drain_lock_activity", self.name)
        for _ in range(MAX_ACTIVITY_RECORDS):
            response = await self.get_log()
            yield response
            if response[0x04] == LOG_TYPE_GET_LOG_ERROR:
                _LOGGER.debug("%s: Finished drain_lock_activity", self.name)
                return
        raise ActivityLogOverrunError(
            f"{self.name}: Activity log did not end within {MAX_ACTIVITY_RECORDS} reads"
        )

    async def disconnect(self) -> None:
        """Disconnect from the lock; wait for any disconnect a failed write started."""
        self.mark_closing()
        _LOGGER.debug("%s: Disconnecting from the lock", self.name)
        # Once a failed write has started a disconnect, the answer to a second request
        # can end the next client's link to the address.
        if self._link_up and not self._failed_write_disconnects:
            try:
                try:
                    await self._shutdown_connection()
                finally:
                    if not self._failed_write_disconnects:
                        await self._request_disconnect()
            except Exception:
                await self._wait_for_disconnect_after_failed_write()
                raise
        elif self.client and not self._link_up and not self._failed_write_disconnects:
            # Bleak's BlueZ backend holds a dropped client's D-Bus connection
            # until disconnect() is called.
            await self._request_disconnect()
        await self._wait_for_disconnect_after_failed_write()

    @property
    def _link_up(self) -> bool:
        """Return True if the BLE client's link is up."""
        return bool(self.client and self.client.is_connected)

    async def _request_disconnect(self) -> None:
        """Request a disconnect, logging a BLEAK_RETRY_EXCEPTIONS error it raises."""
        assert self.client is not None  # nosec
        await _disconnect_client(
            self.client,
            self.name,
            "Failed to disconnect from lock",
            self._after_failed_disconnect,
        )

    async def _after_failed_disconnect(self) -> None:
        """Disconnect a BlueZ client once more after a disconnect request on it raised.

        The call is made once the link reads down: at once, or from disconnected().
        """
        assert self.client is not None  # nosec
        if (
            self._disconnect_request_raised
            or self.client.backend_id != BleakBackend.BLUEZ_DBUS
        ):
            return
        self._disconnect_request_raised = True
        if not self._link_up:
            await self._start_second_disconnect()

    def _start_second_disconnect(self) -> asyncio.Task[None]:
        """Start the one further disconnect of a client whose request raised."""
        task = asyncio.get_running_loop().create_task(self._disconnect_again())
        self._second_disconnect = task
        return task

    async def _disconnect_again(self) -> None:
        """Disconnect the client again, logging any error it raises."""
        assert self.client is not None  # nosec
        _LOGGER.debug("%s: Disconnecting again after a failed disconnect", self.name)
        what = "Disconnect after a failed disconnect raised"
        try:
            await _disconnect_client(self.client, self.name, what)
        except Exception:
            _LOGGER.info("%s: %s", self.name, what, exc_info=True)

    async def _wait_for_disconnect_after_failed_write(self) -> None:
        """Wait for running failed-write disconnects; disconnect a link they left up."""
        if not self._failed_write_disconnects:
            return
        if pending := {t for t in self._failed_write_disconnects if not t.done()}:
            await asyncio.wait(pending)
        if self._link_up:
            await self._request_disconnect()

    async def _shutdown_connection(self) -> None:
        """Shutdown the connection."""
        _LOGGER.debug("%s: Shutting down the connection", self.name)
        if not self.is_secure or not self.secure_session or self._disconnected:
            return
        cmd = self.secure_session.build_command(0x05)
        cmd[0x11] = 0x00
        try:
            await self.secure_session.write_without_reply(cmd, "shutdown")
        # The lock ends the link on the shutdown command, so a link error here is the
        # write's normal end.
        except _SHUTDOWN_END_ERRORS as err:
            _LOGGER.debug(
                "%s: Shutdown write ended: %s",
                self.name,
                util._exc_cause(err),
            )

    @property
    def is_connected(self) -> bool:
        """Return True if the lock is connected and its last connect() completed."""
        return bool(
            self._link_up
            and self.session
            and self.secure_session
            and not self._disconnected
            and not self._connect_unfinished
        )
