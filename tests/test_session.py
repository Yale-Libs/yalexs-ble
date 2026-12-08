"""Session-level tests for frame admission, the response matcher and the staged wait."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bleak import BleakError
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from tests.helpers import NOP_FRAME, with_checksum
from yalexs_ble import util
from yalexs_ble.const import Commands, OperationError
from yalexs_ble.lock import (
    _ack_matcher,
    _keycode_reply_matcher,
    _operation_response_matcher,
    _parameter_response_matcher,
)
from yalexs_ble.push import RETRYABLE_EXCEPTIONS, SLOW_TIMEOUT
from yalexs_ble.secure_session import SecureSession
from yalexs_ble.session import (
    ACK_TIMEOUT,
    COOLDOWN_TIME,
    OPERATION_RESPONSE_TIMEOUT,
    RESPONSE_FRAME_LEN,
    AuthError,
    DisconnectedError,
    KeycodeError,
    OperationIncompleteError,
    OperationProgress,
    ResponseError,
    Session,
)

# A captured READSETTING acknowledgment and the 0xBB response that follows it.
READ_ACK = bytes.fromhex("aa0400282800000000000000000000000200")
READ_ANSWER = bytes.fromhex("bb0400fb2800000008070807000000000000")
SETTING_ID = READ_ANSWER[0x04]
# The same value frame with its checksum byte cleared, so _validate_response
# rejects it the way a corrupted frame off the air is rejected.
CORRUPT_ANSWER = bytes.fromhex("bb0400002800000008070807000000000000")


def _make_session(received: list[bytes], key: bytes | None = None) -> Session:
    """Create a Session with a mock client.

    Pass-through crypto by default; with ``key``, the real CBC contexts.
    """
    client = MagicMock(is_connected=True, disconnect=AsyncMock())
    session = Session(client, "testlock", asyncio.Lock(), set(), set(), received.append)
    if key is None:
        session.decrypt = bytes  # type: ignore[method-assign, assignment]
        session.cipher_encrypt = MagicMock(update=bytes)
    else:
        session.set_key(key)
    return session


@pytest.mark.asyncio
async def test_settings_wait_skips_ack_and_completes_on_value_frame() -> None:
    """A matcher holds the wait past the acknowledgment until the response arrives."""
    received: list[bytes] = []
    session = _make_session(received)
    matcher = _parameter_response_matcher(Commands.READSETTING.value, SETTING_ID)

    async def deliver(*_args: object, **_kwargs: object) -> None:
        # The wait is armed before the GATT write, so both response frames
        # can be delivered from here, in their on-air order.
        session._notify(0, bytearray(READ_ACK))
        # The acknowledgment must not have resolved the wait.
        assert session._notify_future is not None
        session._notify(0, bytearray(READ_ANSWER))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    result = await session.execute(bytearray(18), "command", matcher)

    assert result == READ_ANSWER
    assert received == [READ_ACK, READ_ANSWER]


@pytest.mark.asyncio
async def test_execute_without_matcher_takes_first_valid_frame() -> None:
    """Without a matcher the first valid frame answers, as before."""
    received: list[bytes] = []
    session = _make_session(received)

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(READ_ACK))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    result = await session.execute(bytearray(18), "command")

    assert result == READ_ACK


@pytest.mark.asyncio
async def test_a_first_prepare_runs_with_the_write_lock_held() -> None:
    """The first prepare of execute_timed runs with the session's write lock held."""
    session = _make_session([])
    lock_held: list[bool] = []

    async def prepare(_command: bytearray) -> None:
        lock_held.append(session._lock.locked())

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(READ_ACK))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    await session.execute_timed(bytearray(18), "sync_rtc", prepare=prepare)

    assert lock_held == [True]


@pytest.mark.asyncio
async def test_a_link_drop_during_the_first_prepare_raises_disconnected_at_once() -> (
    None
):
    """A link drop during the first prepare raises DisconnectedError, unwritten."""
    session = _make_session([])
    session.client.write_gatt_char = AsyncMock()
    preparing = asyncio.Event()

    async def prepare(_command: bytearray) -> None:
        preparing.set()
        await asyncio.Event().wait()

    call = asyncio.create_task(
        session.execute_timed(bytearray(18), "sync_rtc", prepare=prepare)
    )
    await preparing.wait()
    _fire_disconnect(session)

    with pytest.raises(DisconnectedError):
        await asyncio.wait_for(call, 1)
    session.client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_session_stopped_during_the_first_prepare_writes_nothing() -> None:
    """A stop while the first prepare waits refuses the write when the wait ends."""
    session = _make_session([])

    async def prepare(_command: bytearray) -> None:
        session.mark_stopped()

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(READ_ACK))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)

    with pytest.raises(DisconnectedError, match=r"stopped$"):
        await session.execute_timed(bytearray(18), "sync_rtc", prepare=prepare)
    session.client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_session_stopped_during_a_re_send_prepare_writes_nothing_more() -> None:
    """A stop while a re-send's prepare waits refuses the re-send."""
    session = _make_session([])
    prepares = 0

    async def prepare(_command: bytearray) -> None:
        nonlocal prepares
        prepares += 1
        if prepares == 2:
            session.mark_stopped()

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(CORRUPT_ANSWER))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)

    with pytest.raises(DisconnectedError, match=r"stopped$"):
        await session.execute_timed(bytearray(18), "sync_rtc", prepare=prepare)
    assert session.client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
async def test_the_answering_frame_reaches_the_callback_before_the_wait() -> None:
    """The frame answering a command is applied before the wait it resolves.

    A caller that reads the lock discards what the read returns and relies on
    the frame having been applied here, so the answering frame has to reach
    _state_callback, and has to reach it while the wait is still armed. Skip
    the call for that frame and the callback never sees it; move it below the
    resolution and the caller can resume ahead of it.
    """
    received: list[bytes] = []
    armed_at_hand_off: list[bool] = []
    session = _make_session(received)

    def state_callback(data: bytes) -> None:
        received.append(data)
        armed_at_hand_off.append(session._notify_future is not None)

    session._state_callback = state_callback

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(READ_ACK))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    result = await session.execute(bytearray(18), "command")

    assert result == READ_ACK
    assert received == [READ_ACK]
    assert armed_at_hand_off == [True]


def _short_timeout(_seconds: float) -> object:
    """Replacement for util.asyncio_timeout that expires almost immediately."""
    return asyncio.timeout(0.01)


@pytest.mark.asyncio
async def test_locked_write_clears_slot_on_success() -> None:
    """On the happy path the notify slot is empty when _locked_write returns."""
    received: list[bytes] = []
    session = _make_session(received)

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(READ_ANSWER))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    result, _ = await session._locked_write(bytearray(18), "command")

    assert result == READ_ANSWER
    assert session._notify_future is None
    assert session._notify_matcher is None


@pytest.mark.asyncio
async def test_locked_write_clears_slot_on_timeout() -> None:
    """When no response arrives, the timeout path disarms the notify slot."""
    received: list[bytes] = []
    session = _make_session(received)
    # The write succeeds but no notify is ever delivered.
    session.client.write_gatt_char = AsyncMock()

    with (
        patch.object(util, "asyncio_timeout", _short_timeout),
        pytest.raises(TimeoutError),
    ):
        await session._locked_write(bytearray(18), "command")

    assert session._notify_future is None
    assert session._notify_matcher is None


@pytest.mark.asyncio
async def test_late_notify_after_timeout_is_ignored() -> None:
    """A frame arriving after the timeout cleared the slot is a no-op.

    The timeout leaves ``_notify_future`` at None, so a late frame reaches the
    state callback but resolves no wait and raises nothing.
    """
    received: list[bytes] = []
    session = _make_session(received)
    session.client.write_gatt_char = AsyncMock()

    with (
        patch.object(util, "asyncio_timeout", _short_timeout),
        pytest.raises(TimeoutError),
    ):
        await session._locked_write(bytearray(18), "command")

    assert session._notify_future is None
    session._notify(0, bytearray(READ_ANSWER))
    assert session._notify_future is None
    # The late frame still reached the state callback.
    assert received == [READ_ANSWER]


@pytest.mark.asyncio
async def test_fresh_command_rearms_slot_after_timeout() -> None:
    """After a timeout, a fresh command re-arms the slot and completes normally."""
    received: list[bytes] = []
    session = _make_session(received)
    session.client.write_gatt_char = AsyncMock()

    with (
        patch.object(util, "asyncio_timeout", _short_timeout),
        pytest.raises(TimeoutError),
    ):
        await session._locked_write(bytearray(18), "command")
    assert session._notify_future is None

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(READ_ANSWER))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    result, _ = await session._locked_write(bytearray(18), "command")

    assert result == READ_ANSWER
    assert session._notify_future is None


@pytest.mark.parametrize("checksum", [util._simple_checksum, util._security_checksum])
def test_the_checksum_helpers_refuse_a_short_buffer(
    checksum: Callable[[bytes], int],
) -> None:
    """Both checksum helpers defend their own input.

    A slice over a short buffer would silently checksum whatever bytes are
    there — potentially summing to a "valid" result — so the helpers raise
    instead of leaning on the notify gate being their only caller.
    """
    with pytest.raises(ValueError, match="checksum needs 18 bytes, got 17"):
        checksum(b"\x00" * 17)


@pytest.mark.asyncio
async def test_a_frame_with_an_unknown_flag_is_withheld_from_state() -> None:
    """A valid checksum alone does not admit a frame with an unknown flag.

    The flag check used to run only while a wait was armed; an unsolicited
    frame carrying an opcode byte the protocol does not use is now withheld
    from the state callback like any other admission failure.
    """
    received: list[bytes] = []
    session = _make_session(received)
    frame = bytearray(RESPONSE_FRAME_LEN)
    frame[0x00] = 0xCC
    frame[0x03] = util._simple_checksum(frame)
    assert util._simple_checksum(frame) == 0

    session._notify(0, frame)

    assert received == []


@pytest.mark.asyncio
async def test_a_rejection_during_a_failing_write_is_not_left_unretrieved() -> None:
    """A wait failed mid-write must not leak an unretrieved exception.

    A frame can fail the wait while the GATT write itself is still in
    flight; when the write then raises, nothing ever awaits the future the
    ResponseError was set on. The write's own error still propagates, and
    the finally block retrieves the orphaned exception so asyncio does not
    log 'exception was never retrieved' later.
    """
    received: list[bytes] = []
    session = _make_session(received)
    orphaned: list[asyncio.Future[bytes]] = []

    async def deliver(*_args: object, **_kwargs: object) -> None:
        assert session._notify_future is not None
        orphaned.append(session._notify_future)
        session._notify(0, bytearray(9))
        raise BleakError("write failed")

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    with pytest.raises(BleakError, match="write failed"):
        await session.execute(bytearray(18), "command")

    assert session._notify_future is None
    # _log_traceback is the flag asyncio checks on GC to emit "exception was
    # never retrieved"; set_exception raises it and only a retrieval clears
    # it, so False here proves the finally block consumed the error. It must
    # be read before exception() below, which would clear it itself.
    (future,) = orphaned
    assert future._log_traceback is False
    assert isinstance(future.exception(), ResponseError)


@pytest.mark.asyncio
async def test_the_command_builders_emit_exactly_one_response_frame() -> None:
    """Both builders and the admission gate share the one frame length.

    The gate refuses anything that is not RESPONSE_FRAME_LEN bytes, so a
    command builder drifting from it would emit frames the link itself
    rejects.
    """
    session = _make_session([])
    cmd = session.build_operation_command(0x0B, 0x05)

    assert len(cmd) == RESPONSE_FRAME_LEN
    assert cmd[0x00] == 0xEE
    assert cmd[0x01] == 0x0B
    assert cmd[0x04] == 0x05
    assert cmd[0x10] == 0x02


SESSION_KEY = bytes(range(16))


def _lock_side_frames(*plaintexts: bytes) -> list[bytes]:
    """Encrypt frames the way the lock does, as one chained stream.

    The first 16 bytes are one CBC block and the last two travel in the clear,
    and the context chains across frames, which is why a frame that reaches
    our decryptor out of step desynchronizes every frame after it.
    """
    encryptor = Cipher(algorithms.AES(SESSION_KEY), modes.CBC(bytes(0x10))).encryptor()
    return [encryptor.update(p[0:0x10]) + p[0x10:0x12] for p in plaintexts]


@pytest.mark.asyncio
async def test_a_short_frame_is_dropped_before_it_can_poison_the_cipher() -> None:
    """A wrong-length payload never reaches the cipher, so the stream survives.

    The CBC context consumes ciphertext in 16-byte blocks. A partial block
    would stay buffered inside it and every later frame on the connection
    would decrypt misaligned, which only a reconnect's set_key could undo. The
    frame after the runt must still decode.
    """
    received: list[bytes] = []
    session = _make_session(received, key=SESSION_KEY)
    first, second = _lock_side_frames(READ_ACK, READ_ANSWER)

    session._notify(0, bytearray(first))
    session._notify(0, bytearray(b"\x00" * 10))
    session._notify(0, bytearray(second))

    assert received == [READ_ACK, READ_ANSWER]


@pytest.mark.asyncio
async def test_an_unsolicited_invalid_frame_is_withheld_from_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A frame arriving with no wait armed is validated too, and dropped.

    The state callback drives the consumer's state whether or not a command is
    outstanding, so an unsolicited frame has to clear the same bar.
    """
    received: list[bytes] = []
    session = _make_session(received)
    short_frame = bytearray(9)

    with caplog.at_level(logging.INFO, logger="yalexs_ble.session"):
        session._notify(0, bytearray(CORRUPT_ANSWER))
        session._notify(0, short_frame)

    assert received == []
    assert "dropping invalid frame" in caplog.text
    assert "9-byte payload is not an 18-byte response frame" in caplog.text
    # The drop line carries the frame itself, so a survey of the stream can
    # still read what was refused.
    assert CORRUPT_ANSWER.hex() in caplog.text
    assert short_frame.hex() in caplog.text


@pytest.mark.asyncio
async def test_a_short_frame_ends_an_armed_wait_and_the_command_is_re_sent() -> None:
    """A short frame fails the wait at once, and the command is written again."""
    received: list[bytes] = []
    session = _make_session(received)
    frames = [bytearray(9), bytearray(READ_ANSWER)]

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, frames.pop(0))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    result = await session.execute(bytearray(18), "command")

    assert result == READ_ANSWER
    assert session.client.write_gatt_char.await_count == 2
    assert received == [READ_ANSWER]


@pytest.mark.asyncio
async def test_an_empty_notification_leaves_an_armed_wait_armed() -> None:
    """An empty payload is dropped without failing the wait.

    The real response is still in flight when the empty notification lands;
    failing the wait would re-send the command while it is, and the lock
    would decrypt the duplicate as garbage. The wait stays armed and the
    real frame answers it, with no second write.
    """
    received: list[bytes] = []
    session = _make_session(received)

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray())
        # The empty payload must not have failed the wait.
        assert session._notify_future is not None
        session._notify(0, bytearray(READ_ANSWER))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    result = await session.execute(bytearray(18), "command")

    assert result == READ_ANSWER
    assert session.client.write_gatt_char.await_count == 1
    assert received == [READ_ANSWER]


@pytest.mark.asyncio
async def test_a_frame_racing_a_cancelled_wait_does_not_raise() -> None:
    """A frame landing after the waiter gave up must not blow up the callback.

    A timeout or a disconnect cancels the armed future from the waiting side,
    and a notification already queued in that window then finds a future that
    is done. Resolving it again would raise InvalidStateError out of the
    notify callback; instead the wait is disarmed and the frame still takes
    its normal path.
    """
    received: list[bytes] = []
    session = _make_session(received)

    def arm_cancelled_wait() -> None:
        future: asyncio.Future[bytes] = session.loop.create_future()
        session._notify_future = future
        future.cancel()

    # A valid frame against a cancelled wait: state still updates.
    arm_cancelled_wait()
    session._notify(0, bytearray(READ_ANSWER))
    assert received == [READ_ANSWER]
    assert session._notify_future is None

    # An invalid frame against a cancelled wait: dropped, wait disarmed.
    arm_cancelled_wait()
    session._notify(0, bytearray(9))
    assert received == [READ_ANSWER]
    assert session._notify_future is None


@pytest.mark.asyncio
async def test_an_over_length_frame_is_refused_and_logged_a_level_above(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The length gate is strict equality, and over-length earns more noise.

    A frame carrying more than the response length would otherwise validate
    on its first 18 bytes and be passed on with a tail the cipher never saw,
    so it is refused like a short one. It is also logged a level above: the
    radio truncates frames on its own, but nothing on the link builds a
    longer one, so over-length points at the transport below.
    """
    received: list[bytes] = []
    session = _make_session(received)
    assert len(READ_ANSWER) == RESPONSE_FRAME_LEN

    with caplog.at_level(logging.INFO, logger="yalexs_ble.session"):
        session._notify(0, bytearray(READ_ANSWER + READ_ANSWER))
        session._notify(0, bytearray(9))

    assert received == []
    drops = [r for r in caplog.records if "dropping invalid frame" in r.getMessage()]
    assert [r.levelname for r in drops] == ["WARNING", "INFO"]


def _secure_on_air(frame: bytes | bytearray) -> bytes:
    """Encrypt a frame the way the lock sends it on the secure channel.

    The first 16 bytes are one ECB block and the last two travel in the clear,
    which is the same shape as the plain channel with a different mode.
    """
    encryptor = Cipher(algorithms.AES(SESSION_KEY), modes.ECB()).encryptor()  # nosec
    return encryptor.update(bytes(frame[0x00:0x10])) + bytes(frame[0x10:0x12])


def _lock_decryptor(key: bytes, mode: modes.Mode) -> Callable[[bytes], bytes]:
    """Return a function that decrypts written frames as the lock does."""
    decryptor = Cipher(algorithms.AES(key), mode).decryptor()
    return lambda frame: decryptor.update(frame[0x00:0x10]) + frame[0x10:]


def _make_secure_session() -> SecureSession:
    """Create a SecureSession keyed with SESSION_KEY on a mock client."""
    session = SecureSession(
        MagicMock(is_connected=True), "testlock", asyncio.Lock(), set(), set(), 1
    )
    session.set_key(SESSION_KEY)
    return session


@pytest.mark.asyncio
async def test_a_secure_session_handshake_frame_still_answers_its_wait() -> None:
    """The authentication path shares _notify, so admission runs on it too.

    SecureSession overrides the cipher mode and the checksum rule but not
    _notify, so the length gate and the validation now ahead of the state
    callback both run on the handshake. A handshake reply has to clear them,
    and it carries no state callback to fall back on.
    """
    session = _make_secure_session()
    # The lock's reply to the key exchange, checksummed as the lock stamps it.
    answer = session.build_command(0x02)
    session._write_checksum(answer)
    on_air = _secure_on_air(answer)

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(on_air))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)

    assert len(on_air) == RESPONSE_FRAME_LEN
    result = await session.execute(session.build_command(0x01), "KEY_EXCHANGE")
    assert result == bytes(answer)


@pytest.mark.parametrize(
    ("make_session", "mode"),
    [
        pytest.param(
            lambda: _make_session([], SESSION_KEY), modes.CBC(bytes(0x10)), id="cbc"
        ),
        pytest.param(_make_secure_session, modes.ECB(), id="secure-ecb"),  # nosec
    ],
)
@pytest.mark.asyncio
async def test_every_attempt_decrypts_at_the_lock_to_the_command(
    make_session: Callable[[], Session], mode: modes.Mode
) -> None:
    """A retried write decrypts at the lock to the command, as the first one does."""
    session = make_session()
    client = session.client
    decrypt_at_the_lock = _lock_decryptor(SESSION_KEY, mode)
    command = session.build_command(Commands.GETSTATUS)
    expected = bytearray(command)
    session._write_checksum(expected)
    at_the_lock: list[bytes] = []

    async def deliver(_char: object, frame: bytes, _response: bool) -> None:
        at_the_lock.append(decrypt_at_the_lock(frame))
        # A short frame fails each attempt's wait, so all three attempts are written.
        session._notify(0, bytearray(9))

    client.write_gatt_char = AsyncMock(side_effect=deliver)

    with pytest.raises(ResponseError):
        await session.execute(command, "lock_status")

    assert at_the_lock == [expected] * 3


@pytest.mark.asyncio
async def test_write_checksum_keeps_the_frame_valid_when_it_already_has_one() -> None:
    """Re-checksumming a frame must not fold its old checksum into the sum."""
    session = _make_session([])
    command = session.build_command(Commands.GETSTATUS)
    session._write_checksum(command)
    first = command[0x03]
    assert first != 0
    session._write_checksum(command)
    assert command[0x03] == first
    assert util._simple_checksum(command) == 0


@pytest.mark.asyncio
async def test_keycode_wait_skips_ack_and_wrong_slot() -> None:
    """The ack and a result for another slot leave a GET wait armed."""
    received: list[bytes] = []
    session = _make_session(received)
    command = Session.build_command(session, Commands.KEYCODE_GET.value)
    command[0x04:0x06] = (200).to_bytes(2, "little")
    matcher = _keycode_reply_matcher(command)
    ack = with_checksum("aa390000c800000000000000000000000000")
    other_slot = with_checksum("bb390000c900000000000000000000000000")
    answer = bytes.fromhex("bb39004ec800135790ffffffff0000000000")

    async def deliver(*_args: object, **_kwargs: object) -> None:
        for frame in (ack, other_slot):
            session._notify(0, bytearray(frame))
            assert session._notify_future is not None
        session._notify(0, bytearray(answer))

    with patch.object(
        session.client, "write_gatt_char", AsyncMock(side_effect=deliver)
    ):
        result = await session.execute(bytearray(18), "get_keycode", matcher)

    assert result == answer
    assert received == [ack, other_slot, answer]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command_hex", "other_hex", "answer_hex"),
    [
        # Constructed KeyCode_Set for 135790, and replies with 246801 and with 135790.
        pytest.param(
            "ee270000135790ffffffff00000000000200",
            "bb270000246801ffffffff00000000000000",
            "bb270000135790ffffffff00000000070000",
            id="Set-pin",
        ),
        # Constructed KeyCode_Access "always", replies with access type 0x01 and 0x80.
        pytest.param(
            "ee2b00000000000000000000800000000200",
            "bb2b00000000000000000000010000000000",
            "bb2b00000000000000000000800000070000",
            id="Access-schedule",
        ),
        # Constructed KeyCode_Commit for slot 8, and replies for slot 7 and slot 8.
        pytest.param(
            "ee2c0000135790ffffffff08000000000200",
            "bb2c0000135790ffffffff07000000000000",
            "bb2c00000000000000000008000000000000",
            id="Commit-slot",
        ),
    ],
)
async def test_a_keycode_reply_with_other_fields_leaves_the_wait_armed(
    command_hex: str, other_hex: str, answer_hex: str
) -> None:
    received: list[bytes] = []
    session = _make_session(received)
    command = bytearray.fromhex(command_hex)
    other = with_checksum(other_hex)
    answer = with_checksum(answer_hex)

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(other))
        assert session._notify_future is not None
        session._notify(0, bytearray(answer))

    with patch.object(
        session.client, "write_gatt_char", AsyncMock(side_effect=deliver)
    ):
        result = await session.execute(
            command, "keycode", _keycode_reply_matcher(command)
        )

    assert result == answer
    assert received == [other, answer]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            OperationError.KEYCODE_EXISTING_KEY,
            "KEYCODE_COMMIT failed: KEYCODE_EXISTING_KEY (0x06)",
            id="known",
        ),
        pytest.param(0x5A, "KEYCODE_COMMIT failed: unknown error (0x5A)", id="raw"),
    ],
)
def test_keycode_error_message_names_the_error(
    error: OperationError | int, expected: str
) -> None:
    err = KeycodeError(Commands.KEYCODE_COMMIT, error)
    assert str(err) == expected
    assert err.command is Commands.KEYCODE_COMMIT
    assert err.error == error


async def _spin_until(predicate: Callable[[], bool]) -> None:
    """Yield to the event loop until predicate() holds (bounded).

    Lets the operation under test advance to its next awaited stage before the
    test feeds the next frame, so each _notify lands in the intended stage.
    """
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition was never reached")


async def _spin_until_written(client: MagicMock, writes: int = 1) -> None:
    """Yield until the GATT write has returned.

    The write is where the staged wait begins: both stage futures are armed
    before it, and the writer reaches its first await straight after it. A
    frame fed once the write has returned therefore lands in the stage the
    test intends.
    """
    await _spin_until(lambda: client.write_gatt_char.await_count >= writes)


def _make_operation_session(
    state_callback: Callable[[bytes], None] | None = None,
) -> tuple[Session, MagicMock]:
    """Build a Session over a mock client for the notify/staged-wait path.

    Only cipher_encrypt is set (execute_operation asserts it); cipher_decrypt
    is left None so notify frames pass through Session.decrypt unmodified.
    """
    client = MagicMock()
    client.is_connected = True
    client.write_gatt_char = AsyncMock()
    client.disconnect = AsyncMock()
    session = Session(client, "mylock", asyncio.Lock(), set(), set(), state_callback)
    session.cipher_encrypt = Cipher(
        algorithms.AES(bytes(16)),
        modes.CBC(bytes(16)),
    ).encryptor()
    return session, client


# securemode = LOCK opcode (0x0B) with operation byte 0x04.
_ACK_SECUREMODE = "aa0b00000400000000000000000000000200"
# unlatch = UNLOCK opcode (0x0A) with operation byte 0x0A.
_ACK_UNLATCH = "aa0a00000a00000000000000000000000200"
_OP_RESPONSE_OK = "bb0b00000000000000000000000000000200"
_OP_RESPONSE_UNLOCK_OK = "bb0a00000000000000000000000000000200"
_OP_RESPONSE_FAILED = "bb0b000000000000000000000000001f0200"
_SETTLED_STATUS = "bb0200000200000000000000000000000200"
_FOREIGN_ACK = "aa0b00000000000000000000000000000200"


@pytest.mark.asyncio
async def test_execute_operation_happy_path() -> None:
    """Write, then ack, then op-response: returns the op-response bytes.

    The fixture delivers the ack after the write returns, so the
    write-success callback fires before it; the host's usual order is the
    twin below.
    """
    order: list[str] = []
    session, client = _make_operation_session()
    write_cb = MagicMock(side_effect=lambda: order.append("write"))
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        order.append("ack")
        session._notify(0, bytearray(ack))
        # Deliver the op-response in the SAME event-loop turn: both stage
        # futures resolve before the writer resumes, exercising the
        # supersede branch, which must still record the acknowledgment.
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
        write_success_callback=write_cb,
    )
    await feeder

    assert result == bytes(op_response)
    assert client.write_gatt_char.await_count == 1
    frame = client.write_gatt_char.await_args.args[1]
    assert _lock_decryptor(bytes(16), modes.CBC(bytes(16)))(frame) == command
    assert progress.write_attempted is True
    assert progress.acknowledged is True
    write_cb.assert_called_once()
    # The callback fired before the ack was delivered.
    assert order == ["write", "ack"]


def _write_delivering(
    session: Session, frames: list[bytes], error: BaseException | None = None
) -> Callable[..., None]:
    """Build a write that delivers frames and then returns or fails, the order
    the host usually produces."""

    def _write(*_: object) -> None:
        for frame in frames:
            session._notify(0, bytearray(frame))
        if error is not None:
            raise error

    return _write


@pytest.mark.asyncio
async def test_execute_operation_happy_path_with_the_ack_inside_the_write() -> None:
    """The ack handled inside the write call, the host's usual order, completes
    the same way."""
    order: list[str] = []

    def record_ack(frame: bytes) -> None:
        if frame[0] == 0xAA:
            order.append("ack")

    session, client = _make_operation_session(record_ack)
    write_cb = MagicMock(side_effect=lambda: order.append("write"))
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)
    client.write_gatt_char.side_effect = _write_delivering(session, [ack])

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
        write_success_callback=write_cb,
    )
    await feeder

    assert result == bytes(op_response)
    assert progress.acknowledged is True
    write_cb.assert_called_once()
    assert order == ["ack", "write"]


@pytest.mark.asyncio
async def test_a_raising_write_success_callback_does_not_abort_the_staged_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A write_success_callback that raises is contained, and the wait goes on.

    The hook runs once the command is delivered, so an exception escaping it
    would abandon a wait whose motor may be running. The exception is logged
    at error level, since a raising hook is a bug in the caller, and the
    staged wait still completes on its op-response.
    """
    session, client = _make_operation_session()
    write_cb = MagicMock(side_effect=RuntimeError("hook bug"))
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    with caplog.at_level("ERROR", logger="yalexs_ble.session"):
        result = await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
            write_success_callback=write_cb,
        )
    await feeder

    assert result == bytes(op_response)
    assert progress.acknowledged is True
    write_cb.assert_called_once()
    assert "write success callback for force_securemode raised" in caplog.text
    assert "hook bug" in caplog.text


@pytest.mark.asyncio
async def test_the_result_callback_runs_once_before_the_wait_resolves() -> None:
    """The result callback runs once, on the op-response, before the wait resolves."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    other_opcode = with_checksum("bb0a000000000000000000000000001f0200")
    settled = with_checksum(_SETTLED_STATUS)
    op_response = with_checksum(_OP_RESPONSE_OK)
    late_failure = with_checksum(_OP_RESPONSE_FAILED)
    calls: list[tuple[bytes, bool]] = []

    def result_cb(frame: bytes) -> None:
        future = session._notify_future
        calls.append((frame, future is not None and not future.done()))

    async def feed() -> None:
        await _spin_until_written(client)
        for frame in (ack, other_opcode, settled, op_response, late_failure):
            session._notify(0, bytearray(frame))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
        result_callback=result_cb,
    )
    await feeder

    assert result == bytes(op_response)
    assert calls == [(bytes(op_response), True)]


@pytest.mark.asyncio
async def test_a_raising_result_callback_still_completes_the_staged_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A raising result callback is contained and the op-response completes the wait."""
    session, client = _make_operation_session()
    result_cb = MagicMock(side_effect=RuntimeError("callback bug"))
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    with caplog.at_level("ERROR", logger="yalexs_ble.session"):
        result = await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
            result_callback=result_cb,
        )
    await feeder

    assert result == bytes(op_response)
    result_cb.assert_called_once_with(bytes(op_response))
    assert "result callback raised" in caplog.text
    assert "callback bug" in caplog.text


@pytest.mark.asyncio
async def test_execute_operation_ignores_foreign_frames() -> None:
    """A settle and a foreign ack mid-wait do not complete the operation."""
    seen: list[bytes] = []
    session, client = _make_operation_session(seen.append)
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    settled = with_checksum(_SETTLED_STATUS)
    foreign_ack = with_checksum(_FOREIGN_ACK)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        # A settled GETSTATUS (0xBB 0x02) and a foreign ack (0xAA 0x0B with
        # operation byte 0x00, not the securemode 0x04) must not complete it.
        session._notify(0, bytearray(settled))
        await asyncio.sleep(0)
        session._notify(0, bytearray(foreign_ack))
        await asyncio.sleep(0)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )
    await feeder

    assert result == bytes(op_response)
    assert progress.acknowledged is True
    # The foreign frames were still handed to the state callback.
    assert bytes(settled) in seen
    assert bytes(foreign_ack) in seen


@pytest.mark.asyncio
async def test_a_repeated_acknowledgment_is_inert_and_the_operation_completes() -> None:
    """A second matching acknowledgment resolves nothing and raises nothing.

    The acknowledgment slot is cleared as the first matching frame resolves
    it, which is what makes the resolution safe without a done() check. Left
    armed, the duplicate would resolve a future that is already done and raise
    InvalidStateError inside the notify callback, which the Bluetooth stack
    calls with nobody to catch it.
    """
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)
    escaped: list[BaseException] = []

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        try:
            # The same acknowledgment again, now in the op-response stage.
            session._notify(0, bytearray(ack))
        except Exception as err:
            escaped.append(err)
        await asyncio.sleep(0)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )
    await feeder

    assert escaped == []
    assert result == bytes(op_response)
    assert progress.acknowledged is True


@pytest.mark.asyncio
async def test_operation_wait_skips_a_corrupt_frame_and_completes() -> None:
    """A frame that fails the checksum mid-operation is skipped, not surfaced.

    On the plain path a checksum failure ends the wait so the caller can write
    the command again. A mechanical command must not be written again on the
    strength of a bad frame, so the operation wait skips it and keeps waiting
    for the op-response.
    """
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)
    # The op-response frame with its checksum field broken, so it decodes as
    # this command's answer but fails validation.
    corrupt = bytearray(op_response)
    corrupt[0x03] ^= 0xFF

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(corrupt))
        await asyncio.sleep(0)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )
    await feeder

    # The corrupt frame neither answered the command nor ended the wait.
    assert result == bytes(op_response)
    assert session.client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
async def test_operation_wait_skips_a_corrupt_frame_after_the_acknowledgment() -> None:
    """A corrupt frame in the op-response stage is skipped too.

    The acknowledgment's own arming is cleared the moment it arrives, so the
    op-response stage looks exactly like a plain wait; _operation_progress is
    what still marks it as an operation. Keying the skip on the acknowledgment
    arming instead would end this wait on a frame that was not its answer,
    with the lock already running the command.
    """
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)
    corrupt = bytearray(op_response)
    corrupt[0x03] ^= 0xFF

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        session._notify(0, bytearray(corrupt))
        await asyncio.sleep(0)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )
    await feeder

    assert result == bytes(op_response)
    assert session.client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
async def test_operation_progress_is_cleared_so_the_plain_path_still_retries() -> None:
    """The staged wait clears its progress record on the way out.

    _operation_progress is what tells _notify to skip a corrupt frame rather
    than error the wait. Left set after an operation, it would disable the
    plain path's corrupt-frame retry for the life of the connection.
    """
    session, client = _make_operation_session()
    progress = OperationProgress()
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    await session.execute_operation(
        session.build_operation_command(Commands.LOCK, 0x04),
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )
    await feeder

    assert session._operation_progress is None

    # A plain command behind the operation: its corrupt frame must still end
    # the wait and make _locked_write write the command again.
    good = with_checksum(_SETTLED_STATUS)
    bad = bytearray(good)
    bad[0x03] ^= 0xFF
    frames = [bad, good]

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(frames.pop(0)))

    client.write_gatt_char = AsyncMock(side_effect=deliver)
    result = await session.execute(
        session.build_command(Commands.GETSTATUS), "lock_status"
    )

    assert result == bytes(good)
    assert client.write_gatt_char.await_count == 2


@pytest.mark.asyncio
async def test_execute_operation_op_response_before_ack() -> None:
    """The op-response alone completes the wait; the ack stage is superseded."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )
    await feeder

    assert result == bytes(op_response)
    # No acknowledgment was needed to complete.
    assert progress.acknowledged is False


@pytest.mark.asyncio
async def test_a_stale_same_opcode_op_response_completes_a_fresh_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A previous same-opcode command's late op-response is taken as the answer.

    An op-response is matched on the opcode alone, so a fresh wait cannot
    tell its own answer from the previous same-opcode command's late one:
    fed during stage 1, the stale frame completes the wait through the
    supersede branch. progress.acknowledged staying False is the tell that
    the result may not be this command's, and the completion is logged at
    info so the case is visible in a field log.
    """
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    # The same bytes a previous lock-opcode command's op-response carries.
    stale_op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        # Arrives before this command's acknowledgment.
        session._notify(0, bytearray(stale_op_response))

    feeder = asyncio.create_task(feed())
    with caplog.at_level("INFO", logger="yalexs_ble.session"):
        result = await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )
    await feeder

    assert result == bytes(stale_op_response)
    assert progress.acknowledged is False
    assert "completed on its op-response; no acknowledgment was received" in caplog.text


@pytest.mark.asyncio
async def test_execute_operation_ack_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No acknowledgment within the ack budget raises a plain TimeoutError."""
    monkeypatch.setattr("yalexs_ble.session.ACK_TIMEOUT", 0.05)
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)

    with pytest.raises(TimeoutError) as exc_info:
        await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )

    # A plain TimeoutError, not the non-retryable OperationIncompleteError:
    # nothing was acknowledged, so the command may still be retried.
    assert not isinstance(exc_info.value, OperationIncompleteError)
    assert client.write_gatt_char.await_count == 1
    assert progress.acknowledged is False


@pytest.mark.asyncio
async def test_the_no_ack_wait_completes_on_the_op_response_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command not retried after its write waits on the op-response alone."""
    session, _ = _make_operation_session()
    op_response = with_checksum(_OP_RESPONSE_UNLOCK_OK)
    # A pinned clock makes the recorded op-response wait the whole budget.
    monkeypatch.setattr("yalexs_ble.session.monotonic", lambda: 1000.0)
    stage_waits = _spy_stage_waits(monkeypatch)

    async def feed() -> None:
        await _spin_until(lambda: len(stage_waits) == 1)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        session.build_operation_command(Commands.UNLOCK, 0x0A),
        "force_unlatch",
        ack_matcher=_ack_matcher(0x0A, 0x0A),
        response_matcher=_operation_response_matcher(0x0A),
        response_timeout=OPERATION_RESPONSE_TIMEOUT,
        progress=OperationProgress(),
        retry_after_write=False,
    )
    await feeder

    assert result == bytes(op_response)
    assert stage_waits == [pytest.approx(OPERATION_RESPONSE_TIMEOUT)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_after_write", [True, False], ids=["retried", "not-retried"]
)
async def test_a_failure_after_the_write_is_final_only_when_not_retried(
    retry_after_write: bool,
) -> None:
    """A disconnect after the write is final only for a command not retried."""
    session, client = _make_operation_session()
    progress = OperationProgress()

    async def feed() -> None:
        await _spin_until_written(client)
        _fire_disconnect(session)

    feeder = asyncio.create_task(feed())
    expected = DisconnectedError if retry_after_write else OperationIncompleteError
    with pytest.raises(expected) as exc_info:
        await session.execute_operation(
            session.build_operation_command(Commands.UNLOCK, 0x0A),
            "force_unlatch",
            ack_matcher=_ack_matcher(0x0A, 0x0A),
            response_matcher=_operation_response_matcher(0x0A),
            response_timeout=5.0,
            progress=progress,
            retry_after_write=retry_after_write,
        )
    await feeder

    assert progress.write_attempted and not progress.acknowledged
    if not retry_after_write:
        assert isinstance(exc_info.value.__cause__, DisconnectedError)
        assert "its write was attempted" in str(exc_info.value)


def test_ack_timeout_outlasts_the_link_supervision_timeout() -> None:
    """Stage 1 must outlast a dead link, so a dead link reads as a disconnect.

    SLOW_TIMEOUT is the slow-mode supervision timeout in BLE units of 10 ms.
    Below it, a link that has already gone expires this stage instead, and a
    missing acknowledgment is retryable: the command would be written again
    to a lock that may have taken it.
    """
    assert ACK_TIMEOUT > SLOW_TIMEOUT / 100


def test_operation_response_timeout_outlasts_the_acknowledgment_budget() -> None:
    """The op-response budget must exceed the acknowledgment budget.

    Both deadlines run from the command issue, so a budget at or below
    ACK_TIMEOUT could reach the op-response wait with nothing left.
    """
    assert OPERATION_RESPONSE_TIMEOUT > ACK_TIMEOUT


def test_operation_incomplete_error_passes_the_retry_decorator() -> None:
    """OperationIncompleteError is outside the retry set, so it ends the attempts."""
    assert not issubclass(OperationIncompleteError, RETRYABLE_EXCEPTIONS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_after_write", "ack_delivered"),
    [(True, True), (False, True), (False, False)],
    ids=["acknowledged", "no-retry-acknowledged", "no-retry-never-acknowledged"],
)
async def test_execute_operation_op_response_timeout(
    retry_after_write: bool, ack_delivered: bool
) -> None:
    """No op-response raises the non-retryable error; a missing ack is named in it."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    if retry_after_write:
        command = session.build_operation_command(Commands.LOCK, 0x04)
        command_name, opcode, operation_byte = "force_securemode", 0x0B, 0x04
        ack = with_checksum(_ACK_SECUREMODE)
    else:
        command = session.build_operation_command(Commands.UNLOCK, 0x0A)
        command_name, opcode, operation_byte = "force_unlatch", 0x0A, 0x0A
        ack = with_checksum(_ACK_UNLATCH)

    async def feed() -> None:
        await _spin_until_written(client)
        if ack_delivered:
            session._notify(0, bytearray(ack))

    feeder = asyncio.create_task(feed())
    with pytest.raises(OperationIncompleteError) as exc_info:
        await session.execute_operation(
            command,
            command_name,
            ack_matcher=_ack_matcher(opcode, operation_byte),
            response_matcher=_operation_response_matcher(opcode),
            response_timeout=0.1,
            progress=progress,
            retry_after_write=retry_after_write,
        )
    await feeder

    assert progress.acknowledged is ack_delivered
    assert ("never acknowledged" in str(exc_info.value)) is not ack_delivered


def _spy_stage_waits(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """Record the timeout of each asyncio.wait the staged wait issues."""
    timeouts: list[float | None] = []
    real_wait = asyncio.wait

    async def spying_wait(fs: object, **kwargs: object) -> object:
        timeouts.append(kwargs.get("timeout"))  # type: ignore[arg-type]
        return await real_wait(fs, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("yalexs_ble.session.asyncio.wait", spying_wait)
    return timeouts


@pytest.mark.asyncio
async def test_stage_deadlines_run_from_the_command_issue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both stage timeouts subtract the time already spent in the attempt."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)

    clock = {"now": 1000.0}
    monkeypatch.setattr("yalexs_ble.session.monotonic", lambda: clock["now"])

    async def write_taking_half_a_second(*args: object, **kwargs: object) -> None:
        clock["now"] += 0.5

    client.write_gatt_char = AsyncMock(side_effect=write_taking_half_a_second)
    stage_waits = _spy_stage_waits(monkeypatch)

    write_timeouts: list[float] = []
    real_asyncio_timeout = util.asyncio_timeout

    def spying_asyncio_timeout(delay: float) -> object:
        write_timeouts.append(delay)
        return real_asyncio_timeout(delay)

    monkeypatch.setattr(
        "yalexs_ble.session.util.asyncio_timeout", spying_asyncio_timeout
    )

    async def feed() -> None:
        await _spin_until_written(client)
        clock["now"] += 2.5  # the acknowledgment lands 3.0 s into the attempt
        session._notify(0, bytearray(ack))
        # Land the op-response in its own stage, not the acknowledgment's.
        await _spin_until(lambda: len(stage_waits) == 2)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=12.0,
        progress=progress,
    )
    await feeder

    assert result == bytes(op_response)
    assert write_timeouts == [pytest.approx(ACK_TIMEOUT)]
    # 0.5 s of write, then 3.0 s to the acknowledgment out of the 12.0 s budget.
    assert stage_waits == [pytest.approx(ACK_TIMEOUT - 0.5), pytest.approx(9.0)]


@pytest.mark.asyncio
async def test_execute_with_response_matcher_skips_nonmatching_and_bad_frames() -> None:
    """The plain execute path waits past a non-matching and a garbled frame."""
    session, _ = _make_operation_session()
    command = session.build_command(Commands.GETSTATUS)

    def matcher(data: bytes) -> bool:
        return len(data) > 1 and data[0] == 0xBB and data[1] == 0x02

    # valid 0xBB 0x0B failure report, wrong opcode for this wait
    nonmatching = with_checksum(_OP_RESPONSE_FAILED)
    good = with_checksum(_SETTLED_STATUS)  # valid 0xBB 0x02, matches
    bad = bytearray(with_checksum(_SETTLED_STATUS))
    bad[0x03] = (bad[0x03] + 1) & 0xFF  # corrupt the checksum

    async def feed() -> None:
        await _spin_until(lambda: session._notify_future is not None)
        session._notify(0, bytearray(nonmatching))
        await asyncio.sleep(0)
        # A garbled frame during a plain wait DOES end it, matcher or no
        # matcher: the wait is errored and _locked_write writes the command
        # again. Only a staged operation wait skips corrupt frames.
        session._notify(0, bytearray(bad))
        await asyncio.sleep(0)
        session._notify(0, bytearray(good))

    feeder = asyncio.create_task(feed())
    result = await session.execute(command, "lock_status", matcher)
    await feeder

    assert result == bytes(good)
    assert session.client.write_gatt_char.await_count == 2


@pytest.mark.asyncio
async def test_cooldown_paces_a_command_behind_the_last_frame(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With the cooldown enabled, a command waits out the rest of COOLDOWN_TIME.

    Both write paths share this wait, and its debug line gives the seconds left.
    A command sent too soon after a frame can stop the lock advertising, which
    needs a battery pull to recover, so the session paces itself off the last
    frame it saw.
    """
    session, _ = _make_operation_session()
    session.enable_cooldown()
    clock = {"now": 1000.0}
    monkeypatch.setattr("yalexs_ble.session.monotonic", lambda: clock["now"])
    # These values are exact in binary, and the gap differs from the seconds left,
    # so the line shows which of the two it gives.
    session._last_callback_time = clock["now"] - 0.0625
    slept: list[float] = []

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)
        clock["now"] += delay

    monkeypatch.setattr("yalexs_ble.session.asyncio.sleep", fake_sleep)
    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.session"):
        await session._wait_for_cooldown()

    remaining = COOLDOWN_TIME - 0.0625
    assert [
        (r.levelname, r.getMessage())
        for r in caplog.records
        if "for lock to settle" in r.getMessage()
    ] == [("DEBUG", f"mylock: Waiting {remaining} for lock to settle")]
    assert slept == [remaining]


@pytest.mark.asyncio
async def test_execute_operation_pays_the_cooldown_before_its_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mechanical command waits out the cooldown before it is written.

    A command written too soon after the lock's last frame can stop the lock
    advertising, so the operation path pays the same wait as the settings
    path rather than writing straight away.
    """
    session, client = _make_operation_session()
    session.enable_cooldown()
    clock = {"now": 1000.0}
    monkeypatch.setattr("yalexs_ble.session.monotonic", lambda: clock["now"])
    session._last_callback_time = clock["now"] - 0.2
    slept: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float) -> None:
        if delay:
            slept.append(delay)
            clock["now"] += delay
        # The cooldown's own wait is the one under test; every other sleep in
        # this test is a yield, so hand the loop a real one.
        await real_sleep(0)

    monkeypatch.setattr("yalexs_ble.session.asyncio.sleep", fake_sleep)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        session.build_operation_command(Commands.LOCK, 0x04),
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=OperationProgress(),
    )
    await feeder

    assert result == bytes(op_response)
    assert slept == [pytest.approx(COOLDOWN_TIME - 0.2)]


def _patch_session_clock(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Patch monotonic in session.py to return clock["now"], which starts at 1000.0."""
    clock = {"now": 1000.0}
    monkeypatch.setattr("yalexs_ble.session.monotonic", lambda: clock["now"])
    return clock


@pytest.mark.asyncio
async def test_a_corrupt_frame_ends_the_wait_and_the_re_send_waits_out_the_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A re-send waits COOLDOWN_TIME after the last frame; a new frame restarts it."""
    received: list[bytes] = []
    session = _make_session(received)
    session.enable_cooldown()
    clock = _patch_session_clock(monkeypatch)
    matcher = _parameter_response_matcher(Commands.READSETTING.value, SETTING_ID)
    frames = [CORRUPT_ANSWER, READ_ANSWER]
    written_at: list[float] = []

    async def deliver(*_args: object, **_kwargs: object) -> None:
        written_at.append(clock["now"])
        session._notify(0, bytearray(frames.pop(0)))

    frame_during_pause = [READ_ACK]

    async def fake_wait(_futures: object, timeout: float) -> None:
        if frame_during_pause:
            # A frame not answering the command arrives halfway through the pause.
            clock["now"] += timeout / 2
            session._notify(0, bytearray(frame_during_pause.pop()))
        else:
            clock["now"] += timeout

    monkeypatch.setattr("yalexs_ble.session.asyncio.wait", fake_wait)
    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    start = clock["now"]
    result = await session.execute(bytearray(18), "get_parameter", matcher)

    assert result == READ_ANSWER
    assert written_at == [start, pytest.approx(start + 1.5 * COOLDOWN_TIME)]
    # The corrupt frame was withheld from the state callback.
    assert received == [READ_ACK, READ_ANSWER]


@pytest.mark.asyncio
async def test_an_answer_during_the_re_send_pause_is_taken_without_a_re_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The previous write's answer, arriving during the pause, ends it and is taken."""
    received: list[bytes] = []
    session = _make_session(received)
    session.enable_cooldown()
    # The clock stands still, so only the answer can end the pause.
    _patch_session_clock(monkeypatch)

    async def deliver(*_args: object, **_kwargs: object) -> None:
        session._notify(0, bytearray(CORRUPT_ANSWER))
        # The answer lands after the corrupt frame has ended the first wait.
        session.loop.call_soon(session._notify, 0, bytearray(READ_ANSWER))

    session.client.write_gatt_char = AsyncMock(side_effect=deliver)
    async with asyncio.timeout(COOLDOWN_TIME / 2):
        result = await session.execute(bytearray(18), "get_parameter")

    assert result == READ_ANSWER
    assert session.client.write_gatt_char.await_count == 1
    assert received == [READ_ANSWER]


@pytest.mark.asyncio
async def test_a_frame_after_the_cooldown_cannot_answer_a_command_before_its_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first attempt is written without the re-send pause."""
    session = _make_session([])
    session.enable_cooldown()
    clock = _patch_session_clock(monkeypatch)
    # A frame arrived after execute() had waited out its cooldown, while the command
    # waited for the session lock, so the test calls _locked_write directly.
    session._last_callback_time = clock["now"]
    session.client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [READ_ANSWER])
    )
    # A valid frame that a wait with no matcher would take arrives on the next turn.
    session.loop.call_soon(session._notify, 0, bytearray(READ_ACK))
    async with asyncio.timeout(COOLDOWN_TIME / 2):
        result, _ = await session._locked_write(bytearray(18), "get_parameter")

    assert result == READ_ANSWER
    assert session.client.write_gatt_char.await_count == 1


# =========================================================================== #
# Disconnect / auth contract of the operation wait
#
# The pre/post-acknowledgment retry hinge: a failure BEFORE the ack keeps its
# retryable type; once acknowledged, and with no op-response recorded, the
# result is unknown, so any failure becomes the non-retryable
# OperationIncompleteError and the command is never silently re-sent. These
# tests pin that contract so a future change that makes an acknowledged
# operation retryable again fails the suite instead of shipping.
# =========================================================================== #
def _fire_disconnect(session: Session) -> None:
    """Resolve the operation's disconnected future, as a link drop would.

    execute_operation registers a future in _disconnected_futures and wraps the
    wait in async_interrupt.interrupt(...); resolving that future raises
    DisconnectedError inside the wait.
    """
    for fut in list(session._disconnected_futures):
        if not fut.done():
            fut.set_result(None)


@pytest.mark.asyncio
async def test_execute_operation_disconnect_after_ack_is_operation_incomplete() -> None:
    """Disconnect AFTER the ack -> non-retryable OperationIncompleteError."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        _fire_disconnect(session)  # link drops while awaiting the op-response

    feeder = asyncio.create_task(feed())
    with pytest.raises(OperationIncompleteError):
        await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )
    await feeder


@pytest.mark.asyncio
async def test_ack_and_disconnect_in_one_turn_is_operation_incomplete() -> None:
    """Ack and disconnect in ONE event-loop turn -> non-retryable.

    The interrupt cancels the staged wait before it resumes, so nothing in the
    wait body observes the acknowledgment. It still has to be recorded, or the
    drop is classified as a pre-acknowledgment disconnect and the command is
    re-sent to a lock that already took it.
    """
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)

    async def feed() -> None:
        await _spin_until_written(client)
        # Both resolutions land in the same turn, with no await between them.
        session._notify(0, bytearray(ack))
        _fire_disconnect(session)

    feeder = asyncio.create_task(feed())
    with pytest.raises(OperationIncompleteError):
        await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )
    await feeder

    assert progress.acknowledged is True


@pytest.mark.asyncio
async def test_op_response_and_disconnect_in_one_turn_returns_the_result() -> None:
    """Op-response and disconnect in ONE event-loop turn -> the result stands.

    The twin of the acknowledgment race, with the opposite consequence: the
    interrupt cancels the staged wait before it resumes, so the wait body never
    sees the op-response it was given. Recorded where the frame arrives, the
    result is in hand and a completed operation is reported as completed
    instead of as one whose result never arrived.
    """
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: progress.acknowledged)
        # Both land in the same turn, with no await between them.
        session._notify(0, bytearray(op_response))
        _fire_disconnect(session)

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )
    await feeder

    assert result == bytes(op_response)
    assert progress.result == bytes(op_response)


@pytest.mark.asyncio
async def test_a_result_recovered_at_a_disconnect_still_logs_a_missing_acknowledgment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The disconnect-race return is a completion, so it logs like the others."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.UNLOCK, 0x0A)
    op_response = with_checksum(_OP_RESPONSE_UNLOCK_OK)

    async def feed() -> None:
        await _spin_until_written(client)
        # Both land in one turn, the drop first, with no acknowledgment.
        _fire_disconnect(session)
        session._notify(0, bytearray(op_response))

    feeder = asyncio.create_task(feed())
    with caplog.at_level("INFO", logger="yalexs_ble.session"):
        result = await session.execute_operation(
            command,
            "force_unlatch",
            ack_matcher=_ack_matcher(0x0A, 0x0A),
            response_matcher=_operation_response_matcher(0x0A),
            response_timeout=5.0,
            progress=progress,
            retry_after_write=False,
        )
    await feeder

    assert result == bytes(op_response)
    assert progress.acknowledged is False
    assert "completed on its op-response; no acknowledgment was received" in caplog.text


@pytest.mark.asyncio
async def test_op_response_and_stage_two_timeout_in_one_turn_returns_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Op-response and stage-2 timeout due in one event-loop turn: the result stands."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)
    stage_waits = _spy_stage_waits(monkeypatch)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: len(stage_waits) == 2)
        armed = stage_waits[1]
        assert armed, "the fixture stalled past the stage-2 budget"
        loop = asyncio.get_running_loop()
        loop.call_later(armed / 4, session._notify, 0, bytearray(op_response))
        # Block past both deadlines so notify and timeout run in one turn.
        time.sleep(armed + 0.1)  # noqa: ASYNC251

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=0.2,
        progress=progress,
    )
    await feeder

    assert result == bytes(op_response)
    assert progress.result == bytes(op_response)


@pytest.mark.asyncio
async def test_an_op_response_behind_the_stage_two_timeout_returns_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same race with the timeout due first: the result still stands."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)
    ack = with_checksum(_ACK_SECUREMODE)
    op_response = with_checksum(_OP_RESPONSE_OK)
    stage_waits = _spy_stage_waits(monkeypatch)

    async def feed() -> None:
        await _spin_until_written(client)
        session._notify(0, bytearray(ack))
        await _spin_until(lambda: len(stage_waits) == 2)
        armed = stage_waits[1]
        assert armed, "the fixture stalled past the stage-2 budget"
        loop = asyncio.get_running_loop()
        loop.call_later(armed + 0.05, session._notify, 0, bytearray(op_response))
        # Block past both deadlines so timeout and notify run in one turn.
        time.sleep(armed + 0.15)  # noqa: ASYNC251

    feeder = asyncio.create_task(feed())
    result = await session.execute_operation(
        command,
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=0.2,
        progress=progress,
    )
    await feeder

    assert result == bytes(op_response)
    assert progress.result == bytes(op_response)


@pytest.mark.asyncio
async def test_execute_operation_disconnect_before_ack_stays_retryable() -> None:
    """Disconnect BEFORE the ack -> plain DisconnectedError (retryable)."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    command = session.build_operation_command(Commands.LOCK, 0x04)

    async def feed() -> None:
        await _spin_until_written(client)
        _fire_disconnect(session)  # link drops before any acknowledgment

    feeder = asyncio.create_task(feed())
    with pytest.raises(DisconnectedError) as exc_info:
        await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )
    await feeder

    # Retryable: not the non-retryable type, and nothing was acknowledged.
    assert not isinstance(exc_info.value, OperationIncompleteError)
    assert progress.acknowledged is False


@pytest.mark.asyncio
async def test_execute_operation_key_error_on_write_raises_auth_error() -> None:
    """A key/slot error on the first request surfaces as AuthError."""
    session, client = _make_operation_session()
    client.write_gatt_char = AsyncMock(side_effect=BleakError("Unlikely Error"))

    with pytest.raises(AuthError):
        await session.execute_operation(
            session.build_operation_command(Commands.LOCK, 0x04),
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=OperationProgress(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "used",
    [
        OperationProgress(write_attempted=True),
        OperationProgress(acknowledged=True),
        OperationProgress(result=b"\xbb"),
    ],
)
async def test_execute_operation_rejects_a_used_progress_record(
    used: OperationProgress,
) -> None:
    """A record from a previous attempt is refused before anything is written."""
    session, client = _make_operation_session()
    command = session.build_operation_command(Commands.LOCK, 0x04)

    with pytest.raises(ValueError, match="fresh OperationProgress"):
        await session.execute_operation(
            command,
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=used,
        )
    client.write_gatt_char.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_operation_not_connected_raises_disconnected() -> None:
    """An operation on a down link raises DisconnectedError with no write attempted."""
    session, client = _make_operation_session()
    client.is_connected = False
    progress = OperationProgress()

    with pytest.raises(DisconnectedError):
        await session.execute_operation(
            session.build_operation_command(Commands.LOCK, 0x04),
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )

    assert progress.write_attempted is False


@pytest.mark.asyncio
async def test_errored_write_still_reports_the_write_as_attempted() -> None:
    """An error raised by the write call leaves write_attempted True.

    The request PDU can leave the radio with only the ATT response lost, so
    an error from the write leaves delivery unknown, and write_attempted is
    what carries that to the caller: set after the call instead, an errored
    write would report False and read as a command that was never sent.
    """
    session, client = _make_operation_session()
    client.write_gatt_char.side_effect = BleakError("write failed")
    progress = OperationProgress()

    with pytest.raises(BleakError, match="write failed"):
        await session.execute_operation(
            session.build_operation_command(Commands.LOCK, 0x04),
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )

    assert progress.write_attempted is True
    assert progress.acknowledged is False


def _poll(session: Session) -> Awaitable[bytes]:
    return session.execute(session.build_command(Commands.GETSTATUS), "lock_status")


def _operation(session: Session) -> Awaitable[bytes]:
    return session.execute_operation(
        session.build_operation_command(Commands.LOCK, 0x04),
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=OperationProgress(),
    )


async def _never_returns(*_args: object, **_kwargs: object) -> None:
    await asyncio.Event().wait()


def _lose_the_link(client: MagicMock) -> Callable[..., Awaitable[None]]:
    async def write(*_args: object, **_kwargs: object) -> None:
        client.is_connected = False
        raise BleakError("write failed")

    return write


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run", "write", "raised", "raised_next", "writes", "disconnects"),
    [
        pytest.param(
            _poll,
            lambda _client: BleakError("write failed"),
            BleakError,
            DisconnectedError,
            1,
            1,
            id="poll-write-raises",
        ),
        pytest.param(
            _poll,
            lambda _client: _never_returns,
            TimeoutError,
            DisconnectedError,
            1,
            1,
            id="poll-write-hangs",
        ),
        pytest.param(
            _operation,
            lambda _client: BleakError("write failed"),
            BleakError,
            DisconnectedError,
            1,
            1,
            id="operation-write-raises",
        ),
        pytest.param(
            _poll,
            lambda _client: None,
            TimeoutError,
            TimeoutError,
            2,
            0,
            id="poll-answer-missing",
        ),
        pytest.param(
            _poll,
            _lose_the_link,
            BleakError,
            DisconnectedError,
            1,
            0,
            id="poll-link-down-during-write",
        ),
    ],
)
async def test_a_write_that_raises_or_hangs_ends_the_link_only_while_it_is_up(
    run: Callable[[Session], Awaitable[bytes]],
    write: Callable[[MagicMock], object],
    raised: type[BaseException],
    raised_next: type[BaseException],
    writes: int,
    disconnects: int,
) -> None:
    """A write that raises or hangs ends a live link and the next command is refused."""
    session = _make_session([])
    session.client.write_gatt_char = AsyncMock(side_effect=write(session.client))

    with patch.object(util, "asyncio_timeout", _short_timeout):
        with pytest.raises(raised):
            await run(session)
        with pytest.raises(raised_next):
            await run(session)
    await asyncio.sleep(0)

    assert session.client.write_gatt_char.await_count == writes
    assert session.client.disconnect.await_count == disconnects


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "level"),
    [
        (BleakError("disconnect refused"), logging.DEBUG),
        (TimeoutError(), logging.DEBUG),
        (AttributeError("no attribute"), logging.DEBUG),
        (EOFError("eof"), logging.DEBUG),
        (BrokenPipeError("pipe"), logging.DEBUG),
        (RuntimeError("backend fault"), logging.ERROR),
    ],
    ids=[
        "bleak_error",
        "timeout",
        "attribute_error",
        "eof_error",
        "broken_pipe",
        "runtime_error",
    ],
)
async def test_a_raised_disconnect_after_a_failed_write_logs_debug_for_a_known_failure(
    error: Exception,
    level: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A BLEAK_RETRY_EXCEPTIONS error is logged at DEBUG and other errors at ERROR."""
    session = _make_session([])
    session.client.write_gatt_char = AsyncMock(side_effect=BleakError("write failed"))
    session.client.disconnect = AsyncMock(side_effect=error)

    with caplog.at_level(logging.DEBUG, logger="yalexs_ble.session"):
        with pytest.raises(BleakError, match="write failed"):
            await _poll(session)
        await asyncio.sleep(0)

    [record] = [
        r
        for r in caplog.records
        if r.getMessage() == "testlock: Disconnect after a failed write raised"
    ]
    assert record.levelno == level
    assert record.exc_info[1] is error
    assert not [
        r for r in caplog.records if r.levelno == logging.ERROR and r is not record
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [BleakError("write failed"), BleakError("disconnected")]
)
async def test_a_write_error_after_the_acknowledgment_is_operation_incomplete(
    error: BleakError,
) -> None:
    """A write that errors once its acknowledgment is recorded is not retried."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    client.write_gatt_char.side_effect = _write_delivering(
        session, [with_checksum(_ACK_SECUREMODE)], error
    )

    with pytest.raises(OperationIncompleteError, match=str(error)):
        await session.execute_operation(
            session.build_operation_command(Commands.LOCK, 0x04),
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )

    assert client.write_gatt_char.await_count == 1
    assert progress.acknowledged is True


@pytest.mark.asyncio
async def test_a_write_timeout_after_the_acknowledgment_is_operation_incomplete() -> (
    None
):
    """A write that stalls once its acknowledgment is recorded is not retried."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    client.write_gatt_char.side_effect = _write_delivering(
        session, [with_checksum(_ACK_SECUREMODE)], TimeoutError()
    )

    with pytest.raises(OperationIncompleteError, match="TimeoutError"):
        await session.execute_operation(
            session.build_operation_command(Commands.LOCK, 0x04),
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )

    assert client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [BleakError("write failed"), BleakError("disconnected")]
)
async def test_a_write_error_after_the_op_response_returns_the_result(
    error: BleakError,
) -> None:
    """A write that errors once its op-response is recorded returns that result."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    op_response = with_checksum(_OP_RESPONSE_OK)
    client.write_gatt_char.side_effect = _write_delivering(
        session,
        [with_checksum(_ACK_SECUREMODE), op_response],
        error,
    )

    result = await session.execute_operation(
        session.build_operation_command(Commands.LOCK, 0x04),
        "force_securemode",
        ack_matcher=_ack_matcher(0x0B, 0x04),
        response_matcher=_operation_response_matcher(0x0B),
        response_timeout=5.0,
        progress=progress,
    )

    assert result == bytes(op_response)
    assert client.write_gatt_char.await_count == 1


@pytest.mark.asyncio
async def test_a_write_error_after_an_unacknowledged_op_response_logs_the_completion(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A completion no acknowledgment preceded is logged whether or not the
    write failed."""
    session, client = _make_operation_session()
    progress = OperationProgress()
    op_response = with_checksum(_OP_RESPONSE_OK)
    client.write_gatt_char.side_effect = _write_delivering(
        session, [op_response], BleakError("write failed")
    )

    with caplog.at_level("INFO", logger="yalexs_ble.session"):
        result = await session.execute_operation(
            session.build_operation_command(Commands.LOCK, 0x04),
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=progress,
        )

    assert result == bytes(op_response)
    assert progress.acknowledged is False
    assert "completed on its op-response; no acknowledgment was received" in caplog.text


@pytest.mark.asyncio
async def test_execute_settings_not_connected_raises_disconnected() -> None:
    """The settings/poll path's pre-write connected-guard also raises."""
    session, client = _make_operation_session()
    client.is_connected = False

    with pytest.raises(DisconnectedError):
        await session.execute(session.build_command(Commands.GETSTATUS), "status")


@pytest.mark.asyncio
async def test_notify_returns_when_only_ack_is_armed_and_frame_does_not_match() -> None:
    """A frame the acknowledgment matcher refuses resolves nothing.

    The operation record and the acknowledgment wait are both armed, so the
    matcher is consulted, and with no result wait behind it the frame is
    dropped once the state callback has seen it.
    """
    session, _ = _make_operation_session()
    # The record is what admits a frame to the acknowledgment branch at all;
    # without it the matcher below is never reached.
    session._operation_progress = OperationProgress()
    session._ack_future = asyncio.get_running_loop().create_future()
    matcher = _ack_matcher(0x0B, 0x04)
    offered: list[bytes] = []

    def counting_matcher(data: bytes) -> bool:
        offered.append(data)
        return matcher(data)

    session._ack_matcher = counting_matcher
    session._notify_future = None
    session._notify_matcher = None

    # A settled GETSTATUS (0xBB) never matches the 0xAA ack matcher.
    frame = with_checksum(_SETTLED_STATUS)
    session._notify(0, bytearray(frame))

    assert offered == [bytes(frame)]
    assert not session._ack_future.done()


@pytest.mark.asyncio
async def test_execute_operation_generic_bleak_error_is_reraised() -> None:
    """A BleakError that is neither a key nor a disconnect error re-raises as-is.

    It stays a plain (retryable) BleakError, not converted to AuthError or
    DisconnectedError, so the write may simply be retried.
    """
    session, client = _make_operation_session()
    client.write_gatt_char = AsyncMock(side_effect=BleakError("GATT write failed"))

    with pytest.raises(BleakError):
        await session.execute_operation(
            session.build_operation_command(Commands.LOCK, 0x04),
            "force_securemode",
            ack_matcher=_ack_matcher(0x0B, 0x04),
            response_matcher=_operation_response_matcher(0x0B),
            response_timeout=5.0,
            progress=OperationProgress(),
        )


# =========================================================================== #
# 1000 ms field replays: the typed staged wait vs the wrong-capture frames
#
# Verbatim, ordered field frame sequences in which the OLD untyped wait
# captured a wrong frame, written ahead of the staged wait that answers them.
# Each is replayed through session._notify during an execute_operation staged
# wait. Frame classes:
#   * bb0a / bb0b = 0xBB op-response (opcode 0x0a unlock / 0x0b lock+securemode)
#   * bb02        = 0xBB 0x02 settled GETSTATUS status push
#   * aa0a / aa0b = 0xAA acknowledgment matching the written opcode
# byte[3] checksums are valid as captured, so the frames are fed unchanged.
# =========================================================================== #
@pytest.mark.asyncio
async def test_replay_incident1_force_lock_ignores_prev_unlock_stale_bb0a() -> None:
    """Incident 1: a force_lock wait ignores the previous unlock's stale bb0a.

    The old untyped wait was satisfied by bb0a003b..., the delayed op-response
    (opcode 0x0a = unlock) of the PRECEDING force_unlock, a leftover frame, not
    an answer to this force_lock (opcode 0x0b). The typed wait keeps it on the
    state-callback path and completes only on this force_lock's own bb0b.
    """
    seen: list[bytes] = []
    session, client = _make_operation_session(seen.append)
    progress = OperationProgress()
    command = session.build_command(Commands.LOCK)  # force_lock: opcode 0x0b

    # Verbatim field frames (byte[3] checksums valid as captured).
    stale_unlock_result = bytes.fromhex("bb0a003b0000000000000000000000000000")
    settled_unlocked = bytes.fromhex("bb02003e0200000003000000000000000000")
    true_lock_ack = bytes.fromhex("aa0b00490000000000000000000000000200")
    genuine_lock_result = bytes.fromhex("bb0b003a0000000000000000000000000000")

    op_task: asyncio.Task[bytes] | None = None

    async def feed() -> None:
        await _spin_until_written(client)
        # The previous unlock's stale op-response and a settled status push:
        # neither is this force_lock's ack or op-response.
        session._notify(0, bytearray(stale_unlock_result))
        session._notify(0, bytearray(settled_unlocked))
        await asyncio.sleep(0)
        assert op_task is not None and not op_task.done()  # wrong frame ignored
        # The genuine LOCK ack (opcode 0x0b, op byte 0x00) advances to stage 2.
        session._notify(0, bytearray(true_lock_ack))
        await _spin_until(lambda: progress.acknowledged)
        # Only its own bb0b op-response completes the wait.
        session._notify(0, bytearray(genuine_lock_result))

    feeder = asyncio.create_task(feed())
    op_task = asyncio.create_task(
        session.execute_operation(
            command,
            "force_lock",
            ack_matcher=_ack_matcher(Commands.LOCK, 0x00),
            response_matcher=_operation_response_matcher(Commands.LOCK),
            response_timeout=5.0,
            progress=progress,
        )
    )
    result = await op_task
    await feeder

    assert result == genuine_lock_result
    # It went through the real ack stage; the stale bb0a did not short-circuit.
    assert progress.acknowledged is True
    # The stale op-response and the settle stayed on the state-callback path.
    assert stale_unlock_result in seen
    assert settled_unlocked in seen


@pytest.mark.asyncio
async def test_a_settled_status_push_completes_neither_operation_stage() -> None:
    """A settled status push answers neither stage of an unlock's staged wait.

    A GETSTATUS status push (0xBB 0x02) is not an operation frame, so it
    answers neither the acknowledgment stage nor the op-response stage. Only
    the unlock's own bb0a completes the wait.
    """
    seen: list[bytes] = []
    session, client = _make_operation_session(seen.append)
    progress = OperationProgress()
    command = session.build_command(Commands.UNLOCK)  # force_unlock: opcode 0x0a

    # Verbatim field frames (byte[3] checksums valid as captured).
    settled_unlocked = bytes.fromhex("bb02003e0200000003000000000000000000")
    true_unlock_ack = bytes.fromhex("aa0a004a0000000000000000000000000200")
    genuine_unlock_result = bytes.fromhex("bb0a003b0000000000000000000000000000")

    op_task: asyncio.Task[bytes] | None = None

    async def feed() -> None:
        await _spin_until_written(client)
        # A settled status push during the ack stage does not complete it.
        session._notify(0, bytearray(settled_unlocked))
        await asyncio.sleep(0)
        assert op_task is not None and not op_task.done()
        session._notify(0, bytearray(true_unlock_ack))
        await _spin_until(lambda: progress.acknowledged)
        # A settled status push during the op-response stage does not either.
        session._notify(0, bytearray(settled_unlocked))
        await asyncio.sleep(0)
        assert not op_task.done()
        session._notify(0, bytearray(genuine_unlock_result))

    feeder = asyncio.create_task(feed())
    op_task = asyncio.create_task(
        session.execute_operation(
            command,
            "force_unlock",
            ack_matcher=_ack_matcher(Commands.UNLOCK, 0x00),
            response_matcher=_operation_response_matcher(Commands.UNLOCK),
            response_timeout=5.0,
            progress=progress,
        )
    )
    result = await op_task
    await feeder

    assert result == genuine_unlock_result
    assert progress.acknowledged is True
    # Both settled pushes stayed on the state-callback path, never claimed.
    assert seen.count(settled_unlocked) == 2


@pytest.mark.asyncio
async def test_a_matcher_that_raises_on_a_cancelled_wait_does_not_raise() -> None:
    """The frame reaches the state callback when a matcher raises on a wait that
    already ended."""
    received: list[bytes] = []
    session = _make_session(received)
    future: asyncio.Future[bytes] = session.loop.create_future()
    session._notify_future = future

    def matcher(_frame: bytes) -> bool:
        raise ValueError("the matcher failed")

    session._notify_matcher = matcher
    future.cancel()

    session._notify(0, bytearray(READ_ANSWER))

    assert received == [READ_ANSWER]


@pytest.mark.asyncio
async def test_the_session_holds_no_matcher_error_after_the_exchange_it_ended() -> None:
    """A matcher's error ends an exchange, and the session does not keep a reference to
    it."""
    session = _make_session([])
    session.client.write_gatt_char = AsyncMock(
        side_effect=_write_delivering(session, [READ_ANSWER])
    )

    def matcher(_frame: bytes) -> bool:
        raise ValueError("the matcher failed")

    with pytest.raises(ValueError):
        await session.execute(bytearray(18), "command", matcher)

    assert session._matcher_error is None


@pytest.mark.asyncio
async def test_a_nop_written_during_a_reply_wait_reaches_the_lock_in_order() -> None:
    """A Nop is written while a command's reply wait holds the write lock.

    The frames decrypt at the lock to the command and the Nop, in that order.
    """
    write_lock = asyncio.Lock()
    client = MagicMock(is_connected=True, write_gatt_char=AsyncMock())
    session = Session(client, "testlock", write_lock, set(), set())
    session.cipher_encrypt = Cipher(
        algorithms.AES(SESSION_KEY), modes.CBC(bytes(0x10))
    ).encryptor()
    command = session.build_command(Commands.GETSTATUS)
    expected = bytearray(command)
    session._write_checksum(expected)

    poll = asyncio.ensure_future(session.execute(command, "lock_status"))
    await _spin_until_written(client)
    assert write_lock.locked()
    await asyncio.wait_for(session.write_nop(lambda: True), 1)
    session._notify(0, bytearray(with_checksum("bb0200000200000005000000000000000000")))
    await asyncio.wait_for(poll, 1)

    decrypt_at_the_lock = _lock_decryptor(SESSION_KEY, modes.CBC(bytes(0x10)))
    assert [
        (decrypt_at_the_lock(written.args[1]), written.args[2])
        for written in client.write_gatt_char.await_args_list
    ] == [(bytes(expected), True), (NOP_FRAME, False)]


async def _link_down(session: Session) -> None:
    session.client.is_connected = False


async def _stopped(session: Session) -> None:
    session.mark_stopped()


async def _after_a_failed_write(session: Session) -> None:
    session.client.write_gatt_char = AsyncMock(side_effect=BleakError("write failed"))
    with pytest.raises(BleakError):
        await _poll(session)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refuse",
    [_link_down, _stopped, _after_a_failed_write],
    ids=["link-down", "stopped", "after-a-failed-write"],
)
async def test_a_nop_on_a_link_refused_for_writes_raises_and_writes_nothing(
    refuse: Callable[[Session], Awaitable[None]],
) -> None:
    """write_nop refuses a link that is down, stopped, or after a failed write."""
    session = _make_session([])
    session.client.write_gatt_char = AsyncMock()
    await refuse(session)
    writes = session.client.write_gatt_char.await_count

    with pytest.raises(DisconnectedError):
        await session.write_nop(lambda: True)

    assert session.client.write_gatt_char.await_count == writes
