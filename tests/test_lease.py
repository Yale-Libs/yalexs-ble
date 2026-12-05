"""Tests of a lease of the lock: its exchanges, its take-backs and its Nop."""

import asyncio
import gc
import itertools
import logging
import math
import sys
import time
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from contextlib import nullcontext, suppress
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bleak.exc import BleakError
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from tests.helpers import (
    _GET_LOG_ERROR,
    NOP_FRAME,
    _activity_push_lock,
    _failure_lines,
    _idle_link,
    _keycode_push_lock,
    _known_state,
    _loop_clock_moves_on,
    _named_push_lock,
    _operational_push_lock,
    _patched_host_clock,
    _run_update,
    _write_delivering,
    _write_returning_first,
    spin_until,
    with_checksum,
)
from yalexs_ble.const import (
    AuthState,
    DoorStatus,
    ExchangeTimes,
    LockStatus,
)
from yalexs_ble.lease import LeasedLock, LeaseEndedError
from yalexs_ble.lock import Lock, response_matcher
from yalexs_ble.push import (
    _AUTH_FAILURE_HISTORY,
    _PENDING_TEARDOWNS,
    AUTH_FAILURE_TO_START_REAUTH,
    DEFAULT_ATTEMPTS,
    KEEP_ALIVE_TIME,
    PushLock,
)
from yalexs_ble.session import (
    COOLDOWN_TIME,
    AuthError,
    DisconnectedError,
    NotRunningError,
    ResponseError,
    ResultUnknownError,
    Session,
    YaleXSBLEError,
)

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
        lock._closing,
        lock._internal_state_callback,
    )
    session.cipher_encrypt = MagicMock(update=bytes)
    lock.client = client
    lock.session = session
    lock.secure_session = MagicMock()
    push_lock._client = lock
    return push_lock, lock, session, client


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

    async def shutdown(_command: bytearray, name: str) -> None:
        async with lock._lock:
            written.append(name)

    lock.is_secure = True
    lock.secure_session = MagicMock(
        build_command=MagicMock(return_value=bytearray(18)),
        write_without_reply=AsyncMock(side_effect=shutdown),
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
    push_lock, mock_lock, _received = _activity_push_lock([[_GET_LOG_ERROR]])
    _idle_link(mock_lock)
    push_lock._activity_drain_pending = False
    entered, release = asyncio.Event(), asyncio.Event()

    with _connected_to(push_lock, mock_lock):
        lease = asyncio.create_task(
            push_lock.lease_lock("test_lease", _held_until(entered, release))
        )
        await asyncio.wait_for(entered.wait(), 1)
        push_lock._state_callback([DoorStatus.OPENED])
        assert push_lock.door_status is DoorStatus.OPENED
        update = asyncio.create_task(_run_update(push_lock, mock_lock))
        await asyncio.sleep(0.02)
        mock_lock.drain_lock_activity.assert_not_called()
        release.set()
        await asyncio.wait_for(lease, 1)
        await asyncio.wait_for(update, 1)

    mock_lock.drain_lock_activity.assert_called_once()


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
            caplog.at_level(logging.DEBUG, logger="yalexs_ble.lease"),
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
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.lease"),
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
        caplog.at_level(logging.DEBUG, logger="yalexs_ble.lease"),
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
            caplog.at_level(logging.DEBUG, logger="yalexs_ble.lease"),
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
            caplog.at_level(logging.DEBUG, logger="yalexs_ble.lease"),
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
