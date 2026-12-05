"""Autouse fixtures for every test module."""

import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest

from tests.helpers import _cancel_timers
from yalexs_ble.push import PushLock


@pytest.fixture(autouse=True)
def _timers_cancelled_after_the_test() -> Iterator[None]:
    """Cancel the timers of every push lock the test built, so none outlives it."""
    locks: list[PushLock] = []
    init = PushLock.__init__

    def recording_init(self: PushLock, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        locks.append(self)

    with patch.object(PushLock, "__init__", recording_init):
        yield
    for push_lock in locks:
        _cancel_timers(push_lock)


class _RecordList(logging.Handler):
    """A logging handler that keeps every record it is given."""

    def __init__(self, level: int) -> None:
        super().__init__(level)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def background_task_failure_expected() -> None:
    """Exempt the test from the check that no background task failed."""


@pytest.fixture(autouse=True)
def _no_background_task_failed(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail a test in which a background task failed, unless the test expects it.

    The tasks the event loop cancels as it closes are checked too.
    """
    handler = _RecordList(logging.ERROR)
    logger = logging.getLogger("yalexs_ble.push")
    logger.addHandler(handler)
    yield
    logger.removeHandler(handler)
    if "background_task_failure_expected" not in request.fixturenames:
        failed = [
            record.getMessage()
            for record in handler.records
            if "Background task failed" in record.getMessage()
        ]
        assert not failed
