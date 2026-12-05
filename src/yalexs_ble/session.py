from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from time import monotonic, time

from async_interrupt import interrupt
from bleak import BleakClient
from bleak_retry_connector import BLEAK_RETRY_EXCEPTIONS, BleakError
from cryptography.hazmat.primitives.ciphers import (
    Cipher,
    CipherContext,
    algorithms,
    modes,
)

from . import util
from .const import (
    READ_CHARACTERISTIC,
    RESPONSE_FRAME_LEN,
    WRITE_CHARACTERISTIC,
    Commands,
    ExchangeTimes,
    Magic,
    OperationError,
)

_LOGGER = logging.getLogger(__name__)

COOLDOWN_TIME = 0.25

# How long execute() waits for the frame answering a command.
RESPONSE_TIMEOUT = 10.0

# Stage 1 of a mechanical operation: the GATT write plus its acknowledgment.
# Above the ~6 s link supervision timeout so a dead link reads as a disconnect.
ACK_TIMEOUT = 8.0

# Whole-operation budget, command write to op-response.
OPERATION_RESPONSE_TIMEOUT = 12.0

# Nop, the command that draws no reply.
_NOP = 0x22


class YaleXSBLEError(Exception):
    """Base class for YaleXSBLE errors."""


class AuthError(YaleXSBLEError):
    """Error during authentication."""


class ResponseError(YaleXSBLEError):
    """Error during response."""


class KeycodeError(YaleXSBLEError):
    """The lock reported a non-zero result for a keycode command."""

    def __init__(self, command: Commands, error: OperationError | int) -> None:
        self.command = command
        self.error = error
        name = error.name if isinstance(error, OperationError) else "unknown error"
        super().__init__(f"{command.name} failed: {name} (0x{error:02X})")


class UnityParameterError(YaleXSBLEError):
    """The lock reported a non-zero error byte for a Unity parameter."""

    def __init__(self, command: Commands, parameter: int, error: int) -> None:
        self.command = command
        self.parameter = parameter
        self.error = error
        super().__init__(
            f"{command.name} failed: error 0x{error:02X} "
            f"for Unity parameter 0x{parameter:02X}"
        )


class NotRunningError(YaleXSBLEError):
    """The PushLock was not running, so the call's command was not sent."""


class ResultUnknownError(YaleXSBLEError):
    """The PushLock stopped during a command that may have reached the lock."""


class LeaseEndedError(YaleXSBLEError):
    """Raised by an exchange of a lease that has ended; that exchange wrote nothing."""


class DisconnectedError(YaleXSBLEError):
    """Disconnected during response."""


class NoAdvertisementError(YaleXSBLEError):
    """No advertisement data."""


class BluetoothError(YaleXSBLEError):
    """Bluetooth error."""


class OperationIncompleteError(YaleXSBLEError):
    """The operation ended without its op-response and was not retried."""


class OperationFailedError(YaleXSBLEError):
    """The lock reported that an operation failed; not retryable.

    Re-driving a failed mechanism is not a recovery.
    """

    def __init__(self, command: str, error: OperationError | int) -> None:
        self.command = command
        self.error = error
        name = error.name if isinstance(error, OperationError) else "unknown error"
        super().__init__(f"{command} failed: {name} (0x{error:02X})")


@dataclass
class OperationProgress:
    """How far a mechanical operation got.

    Recorded on frame arrival and never reset, so pass a fresh instance per
    operation.
    """

    write_attempted: bool = False
    acknowledged: bool = False
    result: bytes | None = None

    def final_stage(self, retry_after_write: bool) -> str | None:
        """The stage past which a failure is final, if the operation reached one."""
        if self.acknowledged:
            return "the lock acknowledged it"
        if self.write_attempted and not retry_after_write:
            return "its write was attempted"
        return None


class Session:
    _write_characteristic = WRITE_CHARACTERISTIC
    _read_characteristic = READ_CHARACTERISTIC

    def __init__(
        self,
        client: BleakClient,
        name: str,
        lock: asyncio.Lock,
        disconnected_futures: set[asyncio.Future[None]],
        failed_write_disconnects: set[asyncio.Task[None]],
        state_callback: Callable[[bytes], None] | None = None,
    ) -> None:
        """Init the session."""
        self.name = name
        self._lock = lock
        self.cipher_decrypt: CipherContext | None = None
        self.cipher_encrypt: CipherContext | None = None
        self.client = client
        self.write_characteristic = client.services.get_characteristic(
            self._write_characteristic
        )
        self.read_characteristic = client.services.get_characteristic(
            self._read_characteristic
        )
        self._notifications_started = False
        self._notify_future: asyncio.Future[bytes] | None = None
        # When set, only a matching frame resolves the pending future; other
        # valid frames still reach the state callback and the wait continues.
        self._notify_matcher: Callable[[bytes], bool] | None = None
        # The error a caller's matcher raised in the open exchange, kept apart from the
        # session's own.
        self._matcher_error: Exception | None = None
        # Acknowledgment wait of a staged operation; armed with the response
        # future before the write.
        self._ack_future: asyncio.Future[bytes] | None = None
        self._ack_matcher: Callable[[bytes], bool] | None = None
        # Set for the whole staged wait; tells _notify a staged wait is active.
        self._operation_progress: OperationProgress | None = None
        # Called by _notify with the op-response of the staged wait.
        self._result_callback: Callable[[bytes], None] | None = None
        self._state_callback = state_callback
        self._disconnected_futures = disconnected_futures
        self._failed_write_disconnects = failed_write_disconnects
        self._first_request = True
        self._last_callback_time = -86400.0
        self._enable_cooldown = False
        self._disconnect_task: asyncio.Task[None] | None = None
        self._stopped = False
        # Held from each frame's encryption to its write; a Nop takes only this
        # lock, so it is written in order while a command waits for its reply.
        self._frame_writes = asyncio.Lock()
        self._last_write_time = monotonic()
        self.loop = asyncio.get_running_loop()

    def set_key(self, key: bytes | bytearray) -> None:
        self.cipher_encrypt = Cipher(
            algorithms.AES(key),
            modes.CBC(bytes(0x10)),  # nosec
        ).encryptor()
        self.cipher_decrypt = Cipher(
            algorithms.AES(key),
            modes.CBC(bytes(0x10)),  # nosec
        ).decryptor()

    def enable_cooldown(self) -> None:
        """Enable cooldown after each request."""
        self._enable_cooldown = True

    def mark_stopped(self) -> None:
        """Refuse every later write on this session."""
        self._stopped = True

    def decrypt(self, data: bytes | bytearray) -> bytes:
        if self.cipher_decrypt is not None:
            cipherText = data[0x00:0x10]
            plainText = self.cipher_decrypt.update(cipherText)
            if type(data) is not bytearray:
                data = bytearray(data)
            util._copy(data, plainText)

        return bytes(data)

    def build_operation_command(self, opcode: int, cmd_byte: int) -> bytearray:
        """Build a command to send to the lock."""
        cmd = self.build_command(opcode)
        cmd[0x04] = cmd_byte
        return cmd

    def build_command(self, opcode: int) -> bytearray:
        cmd = bytearray(RESPONSE_FRAME_LEN)
        cmd[0x00] = Magic.COMMAND
        cmd[0x01] = opcode
        cmd[0x10] = 0x02
        return cmd

    def _write_checksum(self, command: bytearray) -> None:
        command[0x03] = 0
        checksum = util._simple_checksum(command)
        command[0x03] = checksum

    def _validate_response(self, response: bytes | bytearray) -> None:
        checksum = util._simple_checksum(response)
        _LOGGER.debug("%s: Response simple checksum: %s", self.name, checksum)
        if checksum != 0:
            # The frame hex rides on the error, not only on the drop line:
            # when a command exhausts its attempts this error surfaces at
            # levels where the INFO drop line was never emitted.
            raise ResponseError(
                f"Simple checksum mismatch (expected 0, got {checksum}) "
                f"in frame {response.hex()}"
            )

        if response[0x00] not in (Magic.RESPONSE, Magic.ACKNOWLEDGE):
            raise ResponseError(f"Incorrect flag in response: {response[0x00]}")

    async def _write(
        self,
        command: bytearray,
        command_name: str,
        response_matcher: Callable[[bytes], bool] | None = None,
        prepare: Callable[[bytearray], Awaitable[None]] | None = None,
        timeout: float = RESPONSE_TIMEOUT,
        resend: bool = True,
    ) -> tuple[bytes, ExchangeTimes]:
        """Write under the lock."""
        async with self._lock:
            return await self._locked_write(
                command, command_name, response_matcher, prepare, timeout, resend
            )

    def _disarm_wait(self) -> asyncio.Future[bytes] | None:
        """Disarm the solicited wait and return its future, if one was armed.

        A caller that resolves the returned future must check done() first: a
        timeout or a disconnect cancels the future from the waiting side, and
        a frame that raced that cancellation must not resolve it again.
        """
        future = self._notify_future
        self._notify_future = None
        self._notify_matcher = None
        return future

    def _disarm_ack(self) -> asyncio.Future[bytes] | None:
        """Disarm the acknowledgment wait and return its future, if armed."""
        future = self._ack_future
        self._ack_future = None
        self._ack_matcher = None
        return future

    def _reject_frame(
        self,
        ex: ResponseError,
        frame: bytes | bytearray,
        level: int = logging.INFO,
    ) -> None:
        """Dispose of a frame that failed admission.

        The frame is withheld from the state callback.
        """
        # The drop line carries the frame hex: these frames should not occur at
        # all, so a drop and its evidence are visible without turning debug on,
        # where the frames themselves are logged.
        _LOGGER.log(
            level, "%s: dropping invalid frame %s: %s", self.name, frame.hex(), ex
        )
        if self._operation_progress is not None:
            # A staged wait never fails on a bad frame; its deadline is the backstop.
            _LOGGER.debug(
                "%s: Invalid frame during an operation wait, still waiting", self.name
            )
            return
        if (future := self._disarm_wait()) is not None and not future.done():
            future.set_exception(ex)

    def awaits_op_response(self, frame: bytes) -> bool:
        """Whether frame answers the mechanical operation whose staged wait is armed."""
        return (
            self._operation_progress is not None
            and self._notify_future is not None
            and self._notify_matcher is not None
            and self._notify_matcher(frame)
        )

    def _notify(self, char: int, data: bytearray) -> None:
        self._last_callback_time = monotonic()
        _LOGGER.debug(
            "%s: Receiving response via notify: %s (waiting=%s)",
            self.name,
            data.hex(),
            bool(self._notify_future),
        )
        if not data:
            # An empty notification is a transport artifact, not a frame off
            # the lock: the stack emits them on its own, so one carries no
            # signal about the link or the command in flight, and it was a
            # no-op here before the length gate existed. A truncated frame is
            # different: it is evidence the response itself was corrupted, so
            # it is rejected below, while this is dropped without touching the
            # wait.
            _LOGGER.debug("%s: Dropping empty notification", self.name)
            return
        if len(data) != RESPONSE_FRAME_LEN:
            # Strict equality, and it must sit ahead of decrypt: the cipher
            # context consumes ciphertext in 16-byte blocks, so a partial
            # block fed to it stays buffered inside and desynchronizes every
            # later frame on the connection, a state only a reconnect's
            # set_key rebuilds. An over-length payload would validate on its
            # first 18 bytes and be passed on with a tail the cipher never
            # saw. (Dropping a truncation of genuine ciphertext still skips a
            # block the lock chained, so the next frame decrypts garbled and
            # is rejected too; the chain recovers on the frame after, where a
            # poisoned context never does.)
            self._reject_frame(
                ResponseError(
                    f"{len(data)}-byte payload is not an "
                    f"{RESPONSE_FRAME_LEN}-byte response frame"
                ),
                data,
                # An over-length frame is worth more attention than a short
                # one: the radio truncates frames on its own, but nothing on
                # the link builds a longer one, so it points at the transport
                # below.
                logging.WARNING if len(data) > RESPONSE_FRAME_LEN else logging.INFO,
            )
            return
        decrypted_data = self.decrypt(data)
        _LOGGER.debug(
            "%s: Decrypted response via notify: %s", self.name, decrypted_data.hex()
        )
        try:
            # Runs on every frame, not only while a wait is armed: the state
            # callback below drives the consumer's state, so an unsolicited
            # frame has to clear the same bar as a solicited one.
            self._validate_response(decrypted_data)
        except ResponseError as ex:
            self._reject_frame(ex, decrypted_data)
            return
        # Every frame that validates reaches _state_callback, the one answering
        # a read included, and it reaches it before the waiter below is resolved.
        # Callers that discard what a read returns rely on that order, so moving
        # this call after an await, or skipping it for the frame that answers a
        # read, resumes a caller before its answer is applied. SecureSession
        # inherits this method and is built without a state callback, which is
        # why the call is guarded.
        if self._state_callback:
            self._state_callback(decrypted_data)
        if (
            (progress := self._operation_progress) is not None
            and (ack_future := self._ack_future) is not None
            and self._ack_matcher is not None
            and self._ack_matcher(decrypted_data)
        ):
            self._disarm_ack()
            ack_future.set_result(decrypted_data)
            # Recorded on arrival; a disconnect may cancel the wait first.
            progress.acknowledged = True
            return
        if self._notify_future is None:
            return
        try:
            answers = self._notify_matcher is None or self._notify_matcher(
                decrypted_data
            )
        except Exception as err:
            # A caller's matcher may raise: its error ends the wait, not the callback.
            self._matcher_error = err
            if (future := self._disarm_wait()) is not None and not future.done():
                future.set_exception(err)
            return
        if not answers:
            # A valid frame, but not the answer this command is waiting for
            # (for example the acknowledgment (Magic.ACKNOWLEDGE) that precedes
            # a settings response). It has already been passed to the state
            # callback above; keep the future armed for the real answer.
            _LOGGER.debug(
                "%s: Response is not the awaited frame, waiting for next one",
                self.name,
            )
            return
        if progress is not None:
            progress.result = decrypted_data
            if (result_callback := self._result_callback) is not None:
                # Called on the frame, before the waiting task resumes, so a
                # frame handled in between cannot reach the state callback
                # ahead of the op-response reaching the caller. Contained so
                # the op-response still completes the wait.
                try:
                    result_callback(decrypted_data)
                except Exception:
                    _LOGGER.exception(
                        "%s: result callback raised, completing the staged wait",
                        self.name,
                    )
        if (future := self._disarm_wait()) is not None and not future.done():
            future.set_result(decrypted_data)

    def time_since_last_write(self) -> float:
        """Return the seconds since the latest frame written or the session's start."""
        return monotonic() - self._last_write_time

    async def write_nop(self, wanted: Callable[[], bool]) -> None:
        """After the cooldown, write a Nop as an ATT Write Command if wanted() holds.

        wanted() is asked once no other frame is being written.
        """
        await self._wait_for_cooldown()
        command = self.build_command(_NOP)
        self._write_checksum(command)
        async with self._frame_writes:
            if not wanted():
                return
            # The Nop has no reply wait to bound a write that does not return.
            async with util.asyncio_timeout(RESPONSE_TIMEOUT):
                await self._write_frame(command, "Nop", response=False)

    async def _write_command(self, command: bytearray, command_name: str) -> None:
        """Encrypt the command and write it; a write that fails ends the link."""
        async with self._frame_writes:
            await self._write_frame(command, command_name, response=True)

    async def _write_frame(
        self, command: bytearray, command_name: str, *, response: bool
    ) -> None:
        """Encrypt the command and write it while _frame_writes is held.

        The link is checked here, so a frame that waited for a failed write is refused.
        """
        self._check_link_for_write()
        assert self.cipher_encrypt is not None, "Cipher not set"  # nosec
        # Each write is encrypted afresh, a retry included, because on the plain
        # session the lock's CBC context advances with each frame it decrypts.
        frame = self.cipher_encrypt.update(command[0x00:0x10]) + command[0x10:]
        _LOGGER.debug(
            "%s: Writing command %s to %s: %s",
            self.name,
            command_name,
            self.write_characteristic,
            frame.hex(),
        )
        self._last_write_time = monotonic()
        try:
            await self.client.write_gatt_char(
                self.write_characteristic, frame, response
            )
        except BaseException:
            # The lock may not have received this frame, and on the plain session
            # the next frame would then decrypt at the lock to other bytes.
            if self.client.is_connected:
                task = self.loop.create_task(self._disconnect_after_failed_write())
                self._disconnect_task = task
                self._failed_write_disconnects.add(task)
            raise

    async def _disconnect_after_failed_write(self) -> None:
        """Disconnect the client so the next connection starts a fresh cipher."""
        _LOGGER.debug("%s: Disconnecting after a failed write", self.name)
        try:
            await self.client.disconnect()
        except BLEAK_RETRY_EXCEPTIONS:
            _LOGGER.debug(
                "%s: Disconnect after a failed write raised", self.name, exc_info=True
            )
        except Exception:
            _LOGGER.exception("%s: Disconnect after a failed write raised", self.name)

    def _check_link_for_write(self) -> None:
        """Raise if the link is down, stopped, or a write on this session has failed."""
        if not self.client.is_connected:
            raise DisconnectedError(f"{self.name}: disconnected")
        if self._stopped:
            raise DisconnectedError(f"{self.name}: stopped")
        if self._disconnect_task is not None:
            raise DisconnectedError(f"{self.name}: a write on this session failed")

    async def _locked_write(
        self,
        command: bytearray,
        command_name: str,
        response_matcher: Callable[[bytes], bool] | None = None,
        prepare: Callable[[bytearray], Awaitable[None]] | None = None,
        timeout: float = RESPONSE_TIMEOUT,
        resend: bool = True,
    ) -> tuple[bytes, ExchangeTimes]:
        writes = 3 if resend else 1
        # The loop never exhausts: the last attempt re-raises, so the only
        # ways out are break and raise.
        for attempt in range(writes):  # pragma: no branch
            future = self.loop.create_future()
            self._notify_future = future
            self._notify_matcher = response_matcher
            try:
                async with util.asyncio_timeout(timeout):
                    if attempt:
                        await self._wait_for_cooldown_or_answer(future)
                        if prepare is not None:
                            await self._prepare_unless_answered(
                                command, prepare, future
                            )
                    if not future.done():
                        request_written = time()
                        await self._write_command(command, command_name)
                        _LOGGER.debug("%s: Waiting for response", self.name)
                    result = await future
                    reply_received = time()
                break
            except ResponseError as err:
                if attempt == writes - 1 or err is self._matcher_error:
                    raise
                _LOGGER.debug("%s: Invalid response, retrying", self.name)
            finally:
                # Only a frame that completes the wait disarms it, so the other exits
                # rely on this call.
                self._disarm_wait()
                # A frame can fail the wait while the write is in flight, and if the
                # write then raises, asyncio would log the never-retrieved
                # ResponseError with no context.
                with contextlib.suppress(
                    asyncio.CancelledError, asyncio.InvalidStateError
                ):
                    future.exception()
        _LOGGER.debug("%s: Got response: %s", self.name, result.hex())
        return result, ExchangeTimes(request_written, reply_received)

    async def _locked_write_operation(
        self,
        command: bytearray,
        command_name: str,
        ack_matcher: Callable[[bytes], bool],
        response_matcher: Callable[[bytes], bool],
        response_timeout: float,
        progress: OperationProgress,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bytes], None] | None = None,
        retry_after_write: bool = True,
    ) -> bytes:
        """Write a mechanical command, then wait for its acknowledgment (ACK_TIMEOUT)
        and op-response (response_timeout), both timed from the write.

        The acknowledgment deadline only serves a retry, so a command that is not
        retried after its write skips it and waits on the op-response alone.
        """
        self._check_link_for_write()

        attempt_start = monotonic()
        ack_future: asyncio.Future[bytes] = self.loop.create_future()
        result_future: asyncio.Future[bytes] = self.loop.create_future()
        # Both armed before the write so no frame falls between the stages.
        self._ack_future = ack_future
        self._ack_matcher = ack_matcher
        self._notify_future = result_future
        self._notify_matcher = response_matcher
        self._operation_progress = progress
        self._result_callback = result_callback
        try:
            # Set before the call: an errored write may still have delivered.
            progress.write_attempted = True
            async with util.asyncio_timeout(ACK_TIMEOUT):
                await self._write_command(command, command_name)
            if write_success_callback is not None:
                # Contained: the lock may already be running the operation.
                try:
                    write_success_callback()
                except Exception:
                    _LOGGER.exception(
                        "%s: write success callback for %s raised, "
                        "continuing the staged wait",
                        self.name,
                        command_name,
                    )
            if retry_after_write:
                _LOGGER.debug("%s: Waiting for acknowledgment", self.name)
                ack_remaining = ACK_TIMEOUT - (monotonic() - attempt_start)
                done, _ = await asyncio.wait(
                    (ack_future, result_future),
                    timeout=max(ack_remaining, 0),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if result_future in done:
                    # The op-response supersedes the acknowledgment; a stale
                    # same-opcode op-response can land here (_completed logs it).
                    return self._completed(
                        result_future.result(), progress, command_name
                    )
                if ack_future not in done:
                    raise TimeoutError(
                        f"{self.name}: No acknowledgment to {command_name} "
                        f"within {ACK_TIMEOUT}s of the command being issued"
                    )
            _LOGGER.debug("%s: Waiting for the op-response", self.name)
            result_remaining = response_timeout - (monotonic() - attempt_start)
            # asyncio.wait never cancels the future, so a same-turn arrival
            # still reads as done.
            await asyncio.wait((result_future,), timeout=max(result_remaining, 0))
            if not result_future.done():
                raise OperationIncompleteError(
                    f"{self.name}: No op-response to {command_name} arrived "
                    f"within {response_timeout}s of the command being issued"
                    f"{'' if progress.acknowledged else '; it was never acknowledged'}"
                )
            result = result_future.result()
        finally:
            # The session lock serializes operations, so these are this one's.
            self._operation_progress = None
            self._result_callback = None
            self._disarm_ack()
            self._disarm_wait()
        return self._completed(result, progress, command_name)

    def _completed(
        self, result: bytes, progress: OperationProgress, command_name: str
    ) -> bytes:
        """Return the op-response, logging when no acknowledgment preceded it.

        Every completion path returns through here; the log line is the only
        field trace of a dropped acknowledgment or a stale op-response.
        """
        if not progress.acknowledged:
            _LOGGER.info(
                "%s: %s completed on its op-response; no acknowledgment was received",
                self.name,
                command_name,
            )
        return result

    async def start_notify(self) -> None:
        """Start notify."""
        if not self._notifications_started:
            _LOGGER.debug("%s: Starting notify for %s", self.name, type(self))
            try:
                await self._start_notify(self._notify)
            except BleakError as err:
                _LOGGER.debug(
                    "%s: Failed to start notify: %s", self.name, util._exc_cause(err)
                )
                if "not found" in str(err):
                    raise AuthError(f"{self.name}: {err}") from err
                raise
            self._notifications_started = True

    async def _start_notify(self, callback: Callable[[int, bytearray], None]) -> None:
        """Start notify."""
        if not self.client.is_connected:
            return
        try:
            await self.client.start_notify(self.read_characteristic, callback)
            # Workaround for MacOS to allow restarting notify
        except ValueError:
            await self.stop_notify()
            if not self.client.is_connected:
                return
            await self.client.start_notify(self.read_characteristic, callback)

    async def stop_notify(self) -> None:
        """Stop notify."""
        if not self.client.is_connected or not self._notifications_started:
            return
        _LOGGER.debug("%s: Stopping notify: %s", self.name, type(self))
        try:
            await self.client.stop_notify(self.read_characteristic)
        except EOFError as err:
            _LOGGER.debug(
                "%s: D-Bus stopping notify: %s", self.name, util._exc_cause(err)
            )
        except BleakError as err:
            _LOGGER.debug(
                "%s: Bleak error stopping notify: %s", self.name, util._exc_cause(err)
            )

    def cooling_down(self) -> bool:
        """Whether the cooldown after the last notification is still running."""
        return self._cooldown_remaining() > 0

    def _cooldown_remaining(self) -> float:
        """Return the seconds of cooldown left, 0 or less when none is running."""
        if not self._enable_cooldown:
            return 0.0
        return COOLDOWN_TIME - (monotonic() - self._last_callback_time)

    async def _wait_for_cooldown(self) -> None:
        while (remaining := self._cooldown_remaining()) > 0:
            _LOGGER.debug("%s: Waiting %s for lock to settle", self.name, remaining)
            # If we send commands to fast the lock may crash and stop
            # advertising. This is a workaround to avoid that since
            # it means a battery pull is required to recover.
            await asyncio.sleep(remaining)

    async def _wait_for_cooldown_or_answer(self, answer: asyncio.Future[bytes]) -> None:
        """Wait out the cooldown, unless answer completes first."""
        while not answer.done() and (remaining := self._cooldown_remaining()) > 0:
            await asyncio.wait((answer,), timeout=remaining)

    async def _prepare_unless_answered(
        self,
        command: bytearray,
        prepare: Callable[[bytearray], Awaitable[None]],
        answer: asyncio.Future[bytes],
    ) -> None:
        """Run prepare on a copy of command, kept unless answer is done by then."""
        filled = bytearray(command)
        prepared = asyncio.ensure_future(prepare(filled))
        try:
            await asyncio.wait((prepared, answer), return_when=asyncio.FIRST_COMPLETED)
        finally:
            # cancel() also marks a finished prepare's exception as retrieved.
            prepared.cancel()
        if answer.done():
            return
        prepared.result()
        self._write_checksum(filled)
        command[:] = filled

    def _raise_for_bleak_error(self, err: BleakError) -> None:
        """Raise AuthError or DisconnectedError for a BleakError that means one."""
        if self._first_request and util.is_key_error(err):
            raise AuthError(
                f"Authentication error: key or slot (key index) is incorrect: {err}"
            ) from err
        if util.is_disconnected_error(err):
            raise DisconnectedError(f"{self.name}: {err}") from err

    @contextlib.asynccontextmanager
    async def _command_scope(
        self,
        command: bytearray,
        *,
        prepare: Callable[[bytearray], Awaitable[None]] | None = None,
    ) -> AsyncIterator[None]:
        """Wait out the cooldown, run prepare, and write the checksum.

        The exchange that follows is guarded against a disconnect.
        """
        await self._wait_for_cooldown()
        if prepare is not None:
            await prepare(command)
        self._write_checksum(command)
        disconnected_future = asyncio.get_running_loop().create_future()
        disconnected_futures = self._disconnected_futures
        disconnected_futures.add(disconnected_future)
        try:
            async with interrupt(
                disconnected_future, DisconnectedError, f"{self.name}: Disconnected"
            ):
                yield
        finally:
            disconnected_futures.discard(disconnected_future)

    async def execute(
        self,
        command: bytearray,
        command_name: str,
        response_matcher: Callable[[bytes], bool] | None = None,
    ) -> bytes:
        """Execute command.

        ``response_matcher`` narrows which notify frame answers the command:
        valid frames that do not match still reach the state callback, but the
        solicited wait stays armed until a matching frame arrives (or the
        write times out). Without a matcher the first valid frame answers, as
        before.
        """
        reply, _ = await self.execute_timed(command, command_name, response_matcher)
        return reply

    async def execute_timed(
        self,
        command: bytearray,
        command_name: str,
        response_matcher: Callable[[bytes], bool] | None = None,
        *,
        prepare: Callable[[bytearray], Awaitable[None]] | None = None,
        timeout: float = RESPONSE_TIMEOUT,
        resend: bool = True,
    ) -> tuple[bytes, ExchangeTimes]:
        """Execute command as execute() does; also return the times of its exchange.

        timeout is the wait for the answer after each write, and with resend false
        an invalid answer raises ResponseError after one write.

        prepare, when given, is awaited with the command after the cooldown and
        before its checksum is written, and with a copy of the command before each
        re-send. A command given a prepare is left holding the unencrypted bytes of
        its last write. The first prepare runs before the session's write lock is
        taken, so a command holding the write lock at that moment delays the frame
        past the moment prepare chose. For a command written more than once,
        request_written is of the last write before the reply.
        """
        try:
            async with self._command_scope(command, prepare=prepare):
                return await self._write(
                    command, command_name, response_matcher, prepare, timeout, resend
                )
        except BleakError as err:
            if err is not self._matcher_error:
                self._raise_for_bleak_error(err)
            raise
        finally:
            self._first_request = False
            self._matcher_error = None

    async def execute_operation(
        self,
        command: bytearray,
        command_name: str,
        ack_matcher: Callable[[bytes], bool],
        response_matcher: Callable[[bytes], bool],
        response_timeout: float,
        progress: OperationProgress,
        write_success_callback: Callable[[], None] | None = None,
        result_callback: Callable[[bytes], None] | None = None,
        retry_after_write: bool = True,
    ) -> bytes:
        """Run a mechanical operation with the staged wait; return its op-response.

        A failure after the acknowledgment, or after the write when
        retry_after_write is False, and an op-response wait that runs out raise
        OperationIncompleteError; earlier failures raise as execute() would, for
        the caller to retry. response_timeout must exceed ACK_TIMEOUT.
        """
        if progress.write_attempted or progress.acknowledged or progress.result:
            # A reused record would report a previous attempt's frames as this one's.
            raise ValueError(
                f"{self.name}: {command_name} needs a fresh OperationProgress"
            )
        try:
            async with self._command_scope(command), self._lock:
                return await self._locked_write_operation(
                    command,
                    command_name,
                    ack_matcher,
                    response_matcher,
                    response_timeout,
                    progress,
                    write_success_callback,
                    result_callback,
                    retry_after_write,
                )
        except OperationIncompleteError:
            raise
        # Broad: the retry set is wider than BleakError.
        except Exception as err:
            if (result := progress.result) is not None:
                _LOGGER.debug(
                    "%s: %s failed after its op-response was recorded: %r; "
                    "returning the recorded result",
                    self.name,
                    command_name,
                    err,
                )
                return self._completed(result, progress, command_name)
            if (stage := progress.final_stage(retry_after_write)) is not None:
                raise OperationIncompleteError(
                    f"{self.name}: {command_name} failed after {stage}: {err!r}; "
                    "the result is unknown and it was not retried"
                ) from err
            if isinstance(err, BleakError):
                self._raise_for_bleak_error(err)
            raise
        finally:
            self._first_request = False
