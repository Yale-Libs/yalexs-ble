"""Autouse fixtures for every test module."""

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
