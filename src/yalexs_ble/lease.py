"""A lease of the lock: one holder's exchanges, until the lease ends."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from .const import RESPONSE_FRAME_LEN, ExchangeTimes
from .lock import Lock
from .session import RESPONSE_TIMEOUT, YaleXSBLEError
from .util import _exc_type_and_cause

_LOGGER = logging.getLogger(__name__)

_T = TypeVar("_T")

# The default watchdog: a lease is taken back after this long with no exchange open.
LEASE_WATCHDOG = 10.0
# The longest a lease lasts, whatever its holder is doing.
LEASE_MAX_TIME = 900.0


def _require_above_zero(lock_name: str, name: str, value: float) -> None:
    """Raise TypeError for a bool or a value that is not an int or float, and
    ValueError for one that is not above zero, NaN included."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(
            f"{lock_name}: {name} has type {type(value).__name__}, not int or float: "
            f"{value!r}"
        )
    if not value > 0:
        raise ValueError(f"{lock_name}: {name} must be above zero, got {value}")


class LeaseEndedError(YaleXSBLEError):
    """Raised by an exchange of a lease that has ended; that exchange wrote nothing."""


class LeasedLock:
    """The lock as the holder of a lease has it, until the lease ends."""

    def __init__(
        self,
        name: str,
        lock_name: Callable[[], str],
        lock: Lock,
        watchdog: float,
        max_time: float,
    ) -> None:
        """Start the lease named name, with its watchdog and its longest time.

        lock_name returns the name the lease's errors and debug lines give the lock.
        """
        self._name = name
        self._lock_name = lock_name
        self._lock = lock
        lock._leased = True
        self._watchdog = watchdog
        self._exchanges = asyncio.Lock()
        self._loop = asyncio.get_running_loop()
        # Holds why the lease was taken back, once it was.
        self._taken_back: asyncio.Future[str] = self._loop.create_future()
        self._ended = False
        # The task that runs operation, once _run has started it.
        self._operation: asyncio.Future[Any] | None = None
        # Whether the lease cancelled that task; a done callback then logs its error.
        self._operation_cancelled = False
        # The task an open exchange runs in.
        self._exchange_task: asyncio.Task[Any] | None = None
        # When the watchdog takes the lease back; None while an exchange is open.
        self._watchdog_end: float | None = None
        self._restart_watchdog()
        self._max_time_timer = self._loop.call_later(
            max_time, self._take_back, f"at its longest time, {max_time} seconds"
        )

    async def exchange(
        self,
        command: bytes,
        *,
        reply: Callable[[bytes], bool],
        timeout: float = RESPONSE_TIMEOUT,
        resend: bool = True,
    ) -> tuple[bytes, ExchangeTimes]:
        """Write command and return the first frame reply accepts, with its times.

        The session writes the checksum and encrypts the command. Once the lease
        has ended, LeaseEndedError is raised and nothing is written.
        """
        if len(command) != RESPONSE_FRAME_LEN:
            raise ValueError(
                f"{self._lock_name()}: a command is {RESPONSE_FRAME_LEN} bytes, "
                f"got {len(command)}"
            )
        _require_above_zero(self._lock_name(), "timeout", timeout)
        async with self._exchanges:
            if self._ended or self._operation_done():
                raise LeaseEndedError(
                    f"{self._lock_name()}: the lease {self._name} has ended, "
                    "and this exchange wrote nothing"
                )
            self._watchdog_end = None
            session = self._lock.session
            assert session is not None  # nosec
            self._exchange_task = asyncio.current_task()
            try:
                return await session.execute_timed(
                    bytearray(command),
                    self._name,
                    reply,
                    timeout=timeout,
                    resend=resend,
                )
            finally:
                self._exchange_task = None
                if not self._ended:
                    self._restart_watchdog()

    async def _run(
        self,
        operation: Callable[[LeasedLock], Awaitable[_T]],
        keep_alive: Callable[[], None],
        raise_if_stopped: Callable[[str], None],
    ) -> _T:
        """Run operation in a task until it ends or the lease is taken back."""
        outcome_kept = False
        try:
            # The timer armed before the lease may fire after the first Nop is due.
            keep_alive()
            task = asyncio.ensure_future(operation(self))
            self._hold(task)
            await asyncio.wait(
                (task, self._taken_back), return_when=asyncio.FIRST_COMPLETED
            )
            outcome_kept = not self._taken_back.done()
        finally:
            self._end()
            if (
                not outcome_kept
                and (held := self._operation) is not None
                and not self._operation_cancelled
            ):
                self._log_operation_error(held)
        if outcome_kept:
            return task.result()
        raise_if_stopped(self._name)
        raise TimeoutError(
            f"{self._lock_name()}: the lease {self._name} was taken back "
            f"{self._taken_back.result()}"
        )

    def _restart_watchdog(self) -> None:
        """Set the watchdog's end time watchdog seconds ahead and arm its timer."""
        self._watchdog_end = end = time.monotonic() + self._watchdog
        self._loop.call_later(self._watchdog, self._watchdog_lapsed, end)

    def _watchdog_lapsed(self, end: float) -> None:
        """Take the lease back unless an exchange opened or moved the end time."""
        if self._watchdog_end == end:
            self._take_back(f"after {self._watchdog} seconds with no exchange")

    def _take_back(self, reason: str) -> None:
        """End the lease and wake the library's wait, unless operation has ended."""
        if self._operation_done():
            return
        self._end()
        self._taken_back.set_result(reason)

    def _hold(self, task: asyncio.Future[Any]) -> None:
        """Keep operation's task.

        A lease that has already ended cancels the task.
        """
        self._operation = task
        # Under an eager task factory, operation's first step ran before this call.
        if self._ended:
            self._cancel_operation()

    def _operation_done(self) -> bool:
        """Return whether operation's task is done; False until the lease has it."""
        return self._operation is not None and self._operation.done()

    def _end(self) -> None:
        """End the lease and cancel its tasks.

        Later exchanges raise, and neither timer takes the lease back.
        """
        if self._ended:
            return
        self._ended = True
        self._lock._leased = False
        self._watchdog_end = None
        self._max_time_timer.cancel()
        self._cancel_operation()
        if (task := self._exchange_task) is not None and task is not self._operation:
            task.cancel()

    def _cancel_operation(self) -> None:
        """Cancel operation's task, and log at debug an error its cleanup ends with."""
        # Not awaited, so the holder's cleanup cannot hold _operation_lock.
        if (task := self._operation) is not None and task.cancel():
            self._operation_cancelled = True
            task.add_done_callback(self._log_operation_error)

    def _log_operation_error(self, task: asyncio.Future[Any]) -> None:
        """Log at debug the error operation's task ended with, if it ended with one."""
        if not task.cancelled() and (err := task.exception()) is not None:
            _LOGGER.debug(
                "%s: The cancelled operation of the lease %s raised %s"
                if self._operation_cancelled
                else "%s: The operation of the lease %s raised %s",
                self._lock_name(),
                self._name,
                _exc_type_and_cause(err),
            )
