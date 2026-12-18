from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Protocol, TypeVar

from . import activity_capture
from .const import (
    GET_LOG_ERROR_DIRTY_BIT,
    LOG_TYPE_GET_LOG_ERROR,
    NEVER_TIME,
    DoorStatus,
    ExchangeTimes,
    LockStatus,
    LogRead,
)
from .lock import Lock
from .session import RETRYABLE_EXCEPTIONS, DisconnectedError, ResponseError
from .util import _exc_cause

_LOGGER = logging.getLogger(__name__)

_T = TypeVar("_T")

# Failed drains in a row before the drain backs off for
# ACTIVITY_DRAIN_FAILURE_BACKOFF seconds.
ACTIVITY_DRAIN_FAILURE_THRESHOLD = 3
ACTIVITY_DRAIN_FAILURE_BACKOFF = 3600
# GetLog reads allowed without a clean GetLogError, counted from the last one;
# a backlog drain also gets its unread count.
ACTIVITY_DRAIN_MARGIN = 128
# Twice the 512 records the activity log was seen to hold.
UNREAD_COUNT_LIMIT = 1024
# Seconds we allow the lock to write its first record of a settled change of the
# displayed lock status.
ACTIVITY_DRAIN_WINDOW = 2.0
# Seconds after which the drain warns that a log record callback has not returned.
LOG_RECORD_CALLBACK_WARNING_TIME = 2.0

LogRecordCallback = Callable[[LogRead], Awaitable[None]]


class _ReadHold(Protocol):
    """Runs a drain read under the operation lock and returns its result and time."""

    def __call__(  # pragma: no cover
        self, read: Callable[[Lock], Awaitable[_T]]
    ) -> Awaitable[tuple[_T, float] | None]: ...


class _ActivityDrainReadError(Exception):
    """Raised by a drain read that failed, once the failure is logged."""


async def _get_log(lock: Lock) -> tuple[bytes, ExchangeTimes]:
    """Read the lock's oldest activity log record."""
    return await lock.get_log()


def _drainable_count(count: int) -> int:
    """Return count, or raise ResponseError for a count the drain does not read."""
    if count >= UNREAD_COUNT_LIMIT:
        raise ResponseError(f"Unread count {count} is not a depth")
    return count


class ActivityDrain:
    """Read a lock's activity log and deliver each GetLog reply to every callback."""

    def __init__(
        self,
        *,
        lock_name: Callable[[], str],
        address: Callable[[], str],
        status: Callable[[], tuple[LockStatus, DoorStatus]],
        may_start: Callable[[], bool],
        hold_for_read: _ReadHold,
        start_task: Callable[[Coroutine[Any, Any, None]], asyncio.Task[None]],
    ) -> None:
        """Init the drain."""
        self._lock_name = lock_name
        self._address = address
        self._status = status
        self._may_start = may_start
        self._hold_for_read = hold_for_read
        self._start_task = start_task
        self._loop = asyncio.get_running_loop()
        self._callbacks: list[LogRecordCallback] = []
        # Records still to be flagged backlog; None until the next drain reads
        # the unread count.
        self._backlog_remaining: int | None = None
        self._pending = False
        self._last_settled_lock_change_time = NEVER_TIME
        # When the drain window ends: ACTIVITY_DRAIN_WINDOW after the last settled
        # lock change, and NEVER_TIME once a record, a GetLog reply other than a
        # GetLogError, is read after it.
        self._window_end = NEVER_TIME
        self._failures = 0
        self._earliest_time = NEVER_TIME
        self._task: asyncio.Task[None] | None = None

    @property
    def has_readers(self) -> bool:
        """True when a log record callback is registered."""
        return bool(self._callbacks)

    def register(self, callback: LogRecordCallback) -> Callable[[], None]:
        """Register an async callback for every GetLog reply, as a LogRead."""
        arms_backlog = not self._callbacks
        self._callbacks.append(callback)
        if arms_backlog:
            self._backlog_remaining = None
            self.owe()

        def unregister_log_record_callback() -> None:
            self._callbacks.remove(callback)

        return unregister_log_record_callback

    def lock_change_settled(self) -> None:
        """Open the drain window for a settled change of the displayed lock status."""
        self._last_settled_lock_change_time = time.monotonic()
        self._window_end = self._last_settled_lock_change_time + ACTIVITY_DRAIN_WINDOW
        self.owe()

    def cancel(self) -> None:
        """Cancel the drain task."""
        if self._task is not None:
            self._task.cancel()

    def _due(self) -> bool:
        """True when a registered consumer is owed a drain and no backoff holds it."""
        return bool(
            self._callbacks
            and self._pending
            and time.monotonic() >= self._earliest_time
        )

    def owe(self) -> None:
        """Mark the activity log for a drain and start the drain task if one is due."""
        self._pending = True
        self.start()

    def start(self) -> None:
        """Start the drain task when a drain is due on a link that is up."""
        task = self._task
        if (
            not self._may_start()
            or not self._due()
            or (task is not None and not task.done())
        ):
            return
        self._task = self._start_task(self._run_while_due())

    async def _run_while_due(self) -> None:
        """Run drains while one is due; a failed drain ends the task."""
        while self._due():
            if not await self._drain():
                return

    async def _read(
        self, read: Callable[[Lock], Awaitable[_T]]
    ) -> tuple[_T, float] | None:
        """Run read under the operation lock; a failed read is logged and raised."""
        try:
            return await self._hold_for_read(read)
        except DisconnectedError as err:
            # A dropped link is no drain failure; the next connection drains.
            _LOGGER.debug("%s: Activity log drain ended: %s", self._lock_name(), err)
            raise _ActivityDrainReadError from err
        except (TimeoutError, *RETRYABLE_EXCEPTIONS) as err:
            self._note_failure(err)
            raise _ActivityDrainReadError from err

    async def _drain(self) -> bool:
        """Read the log to its end and deliver every GetLog reply to every callback.

        Returns False when a read fails or the log does not end within the read budget.
        """

        async def clear_pending_and_read(
            lock: Lock,
        ) -> int | tuple[bytes, ExchangeTimes]:
            # Under the lock: a change staged while another task held it is
            # covered, and a backlog armed while this drain waited is counted.
            self._pending = False
            if self._backlog_remaining is not None:
                return await lock.get_log()
            first = await lock.unread_event_count()
            if first < UNREAD_COUNT_LIMIT:
                return first
            await lock.clear_log()
            count = _drainable_count(await lock.unread_event_count())
            _LOGGER.warning(
                "%s: Activity log unread count %d is too large to read, so those"
                " records are not read; the lock answered ClearLog and reports %d",
                self._lock_name(),
                first,
                count,
            )
            return count

        ended = False
        try:
            read = await self._read(clear_pending_and_read)
            if read is None:
                ended = True
                return True
            first, started = read
            if isinstance(first, int):
                _LOGGER.info(
                    "%s: Activity log unread count: %d", self._lock_name(), first
                )
                self._backlog_remaining = first
                budget = first + ACTIVITY_DRAIN_MARGIN
                delivered = await self._read(_get_log)
            else:
                budget, delivered = ACTIVITY_DRAIN_MARGIN, (first, started)
            ended = await self._deliver(delivered, budget)
        except _ActivityDrainReadError:
            return False
        finally:
            if not ended:
                self._pending = True
        if ended:
            self._failures = 0
        return ended

    async def _deliver(
        self, read: tuple[tuple[bytes, ExchangeTimes], float] | None, budget: int
    ) -> bool:
        """Deliver read and each GetLog reply after it until the drain ends.

        A GetLogError whose dirty bit is clear ends the drain when its read started
        after the drain window's end, and otherwise resets budget to
        ACTIVITY_DRAIN_MARGIN. Returns False, after a backoff and a warning, when
        budget replies in a row hold no GetLogError whose dirty bit is clear.
        """
        replies = 0
        drain_task = asyncio.current_task()
        assert drain_task is not None  # nosec
        capture_logger = activity_capture.logger_for(self._address())
        while read is not None:
            (reply, times), started = read
            replies += 1
            log_type = reply[0x04]
            if log_type == LOG_TYPE_GET_LOG_ERROR:
                # A set dirty bit means a record write raced this read: read on.
                end = not reply[0x05] & GET_LOG_ERROR_DIRTY_BIT
                backlog = False
                if end:
                    self._backlog_remaining = 0
            else:
                end = False
                self._window_end = NEVER_TIME
                # None means a backlog was armed mid-read; this record is in it.
                backlog = self._backlog_remaining != 0
                if self._backlog_remaining:
                    self._backlog_remaining -= 1
            log_read = LogRead(reply, backlog, times)
            if capture_logger.isEnabledFor(logging.DEBUG):
                self._log_capture(capture_logger, log_read)
            # The drain holds the operation lock only for each read, so a callback that
            # does not return blocks this drain and every later one but no command or
            # update cycle.
            for callback in tuple(self._callbacks):
                if callback not in self._callbacks:
                    continue
                warning = self._loop.call_later(
                    LOG_RECORD_CALLBACK_WARNING_TIME,
                    _LOGGER.warning,
                    "%s: A log record callback %s has not returned within %s seconds"
                    " (log_type 0x%02X)",
                    self._lock_name(),
                    getattr(callback, "__qualname__", None) or repr(callback),
                    LOG_RECORD_CALLBACK_WARNING_TIME,
                    log_type,
                )
                try:
                    await callback(log_read)
                except (Exception, asyncio.CancelledError) as err:  # pylint: disable=broad-except
                    # A cancel request on the drain task ends the drain.
                    if (
                        isinstance(err, asyncio.CancelledError)
                        and drain_task.cancelling()
                    ):
                        raise
                    _LOGGER.warning(
                        "%s: Unexpected error in a log record callback"
                        " (log_type 0x%02X)",
                        self._lock_name(),
                        log_type,
                        exc_info=True,
                    )
                finally:
                    warning.cancel()
            if end:
                if started >= self._window_end:
                    return True
                budget, replies = ACTIVITY_DRAIN_MARGIN, 0
            elif replies == budget:
                self._back_off()
                _LOGGER.warning(
                    "%s: Activity log end not reached within %d reads; "
                    "not trying again for %d seconds",
                    self._lock_name(),
                    budget,
                    ACTIVITY_DRAIN_FAILURE_BACKOFF,
                )
                return False
            # The next drain reads a new backlog's unread count before any GetLog.
            if self._backlog_remaining is None:
                return True
            # The session's cooldown paces each GetLog, so the drain adds no wait of
            # its own.
            read = await self._read(_get_log)
        return True

    def _note_failure(self, err: Exception) -> None:
        """Count a failed drain; after enough in a row, leave the log alone a while."""
        self._failures += 1
        if self._failures < ACTIVITY_DRAIN_FAILURE_THRESHOLD:
            _LOGGER.debug(
                "%s: Reading lock activity failed (%s), will retry.",
                self._lock_name(),
                _exc_cause(err),
            )
            return
        self._back_off()
        _LOGGER.warning(
            "%s: Reading lock activity keeps failing (%s); "
            "not trying again for %d seconds",
            self._lock_name(),
            _exc_cause(err),
            ACTIVITY_DRAIN_FAILURE_BACKOFF,
            exc_info=err,
        )

    def _back_off(self) -> None:
        """Leave the activity log alone for ACTIVITY_DRAIN_FAILURE_BACKOFF seconds."""
        self._failures = 0
        self._earliest_time = time.monotonic() + ACTIVITY_DRAIN_FAILURE_BACKOFF

    def _log_capture(self, logger: logging.Logger, read: LogRead) -> None:
        """Log read on logger with the lock's status."""
        since_change = None
        if self._last_settled_lock_change_time != NEVER_TIME:
            since_change = time.monotonic() - self._last_settled_lock_change_time
        lock_status, door_status = self._status()
        activity_capture.log_record(
            logger,
            self._lock_name(),
            read,
            since_change,
            lock_status,
            door_status,
        )
