# Leases

Code outside yalexs-ble can send the lock commands the library does not know, through a lease of the lock. This page says why the library leaves those commands to the caller, what a lease gives the caller, and how to use one.

## Why the library has leases

yalexs-ble is a minimal library of functions over the lock. It has the calls that basic lock operation needs, such as `lock()`, `unlock()` and the status polls, and the calls that configure the lock, such as `get_parameter` and `set_parameter`.

The library is opaque to the commands it does not know and to the data it moves. `set_parameter` writes the value the caller gives, and `get_status` returns the value the lock reports. A value's meaning belongs to the caller.

A lease is how code outside yalexs-ble extends the library. The caller builds each command, sends it through the lease and reads the reply itself, so a new lock function does not need a yalexs-ble release.

## What a lease is for

A lease gives the caller the lock for a sequence of exchanges. An exchange is one command the caller builds and the frame that answers it, and the caller sets how long each exchange waits for that frame. The caller's async function, `operation`, holds the lease while it runs.

While the lease lasts:

- The library sends the lock only the holder's commands and the `Nop` of the next item. A status poll, a command such as `unlock()`, a log read, or another lease waits for the lease to end and then runs in its turn.
- The library keeps the link up. Each time `KEEP_ALIVE_TIME` (25 s) passes after the latest frame written to the lock, it writes a `Nop` (`0x22`), a command the lock does not answer, as an ATT Write Command. It does so with `always_connected` on or off, between exchanges and inside an exchange's wait, so an exchange can wait longer than the lock keeps an idle link.
- The library does not reconnect. After a lost link, every later exchange of that lease raises, and a caller that wants the sequence again takes a new lease.
- The library handles every frame from the lock as it does outside a lease, and logs one line differently. A lock or door state the lock pushes is published as it would be outside a lease, and a frame answers an exchange only when that exchange's `reply` accepts it. The "Unknown state" line for a frame the library does not parse, such as the reply to a command it does not know, is logged at debug, where outside a lease it is logged at info.
- The library takes the lease back from a holder that hangs, as the last section says.

A `Nop` write that neither raises nor returns ends the link after `RESPONSE_TIMEOUT` (10 s), as a failed write does. A frame waiting behind it is then not written, and an exchange waiting behind it raises `DisconnectedError`. Two cases are known limits, and in each the frame is never written:

- An exchange whose `timeout` runs out while it waits behind a `Nop` write raises `TimeoutError`.
- An `unlatch()` queued at the lease's end raises `OperationIncompleteError` when the `Nop` write it waits behind fails, or has not returned within `ACK_TIMEOUT` (8 s).

A consumer learns that the installed library has leases from the `lease` key of `PushLock.supported_options()` (see [Options](options.md)).

## A worked example

The caller gives the opcode of its command and the wait for the reply, such as 90 seconds, on the command line. The function `send` makes one exchange and returns the reply's 18 bytes.

```python
import asyncio
import logging
import sys

from bleak import BleakScanner

from yalexs_ble import LeasedLock, Magic, PushLock, response_matcher

ADDRESS = "AA:BB:CC:DD:EE:FF"
KEY = "00112233445566778899aabbccddeeff"
KEY_INDEX = 1


def build_command(opcode: int) -> bytes:
    """Return an 18-byte command with opcode at byte 1 and no fields."""
    command = bytearray(18)
    command[0] = Magic.COMMAND
    command[1] = opcode
    command[16] = 0x02
    return bytes(command)


async def main(opcode: int, wait: float) -> None:
    push_lock = PushLock(address=ADDRESS, key=KEY, key_index=KEY_INDEX)
    cancel = await push_lock.start()
    scanner = BleakScanner(detection_callback=push_lock.update_advertisement)
    await scanner.start()
    await push_lock.wait_for_first_update(30)

    async def send(lock: LeasedLock) -> bytes:
        reply, times = await lock.exchange(
            build_command(opcode),
            reply=response_matcher(opcode),
            timeout=wait,
            resend=False,
        )
        print("answered in", times.reply_received - times.request_written, "s")
        return reply

    reply = await push_lock.lease_lock("send_command", send)
    print("reply:", reply.hex())
    await scanner.stop()
    cancel()


logging.basicConfig(level=logging.INFO)
asyncio.run(main(int(sys.argv[1], 0), float(sys.argv[2])))
```

`response_matcher(opcode)` accepts the `Magic.RESPONSE` (`0xBB`) frame with the opcode at byte 1. `resend=False` writes the command once, for a command the lock is to receive once.

## `PushLock.lease_lock()`

```python
async def lease_lock(
    self,
    name: str,
    operation: Callable[[LeasedLock], Awaitable[_T]],
    *,
    watchdog: float = LEASE_WATCHDOG,
    max_time: float = LEASE_MAX_TIME,
) -> _T: ...
```

| Argument    | What it is                                                                                                                                                       |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`      | the lease's name in log lines and error messages; a fixed name with no value in it                                                                               |
| `operation` | the caller's async function; the library calls it once, with the `LeasedLock`, in a task the library starts, and `lease_lock()` returns what `operation` returns |
| `watchdog`  | the seconds the lease may stay with no exchange open before the library takes it back; `LEASE_WATCHDOG`, 10 s, when not given                                    |
| `max_time`  | the lease's longest time in seconds; the lease lasts `min(max_time, LEASE_MAX_TIME)` at most, and a `max_time` above `LEASE_MAX_TIME` (900 s) is no error        |

`lease_lock()` waits for the lock as a command does, and the library does not bound that wait. It then connects if the link is down, with a command's attempts, and calls `operation`. After a lease whose `operation` returns with the link up, the next keep-alive comes `KEEP_ALIVE_TIME` after the lease's latest frame written, a `Nop` included.

A `PushLock` method that sends the lock a command, or a second `lease_lock()`, called inside `operation` waits for the lease that `operation` holds, and the watchdog then takes the lease back.

`lease_lock()` raises:

- `ValueError` for a `watchdog` or a `max_time` that is not above zero, before anything else.
- `TypeError` for a `watchdog` or a `max_time` that is a `bool` or not an `int` or `float`, before anything else.
- `NotRunningError` when the `PushLock` is not running. `operation` is not called.
- What a command raises when it cannot connect, `DisconnectedError` once the attempts are used up. `operation` is not called.
- `TimeoutError` when the library takes the lease back at the watchdog or at the longest time, and `ResultUnknownError` when it takes the lease back at a stop.
- An error that `operation` lets through, as the table below says. The library calls `operation` once, whatever it raises.

| `operation` lets through                                                                                              | The library                                                                                                                                                                                                  |
| --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `TimeoutError`                                                                                                        | keeps the link and raises `TimeoutError`, `<lock>: lock did not answer <name>`, with the error's message after it when it has one                                                                            |
| `AuthError`                                                                                                           | counts the failure as a command's. Below `AUTH_FAILURE_TO_START_REAUTH` (5) failures it raises `DisconnectedError`. From that count on it publishes `AuthState(successful=False)` and raises the `AuthError` |
| `DisconnectedError`, or a `BleakError` the library takes for a lost link                                              | drops what is left of the link and raises `DisconnectedError`                                                                                                                                                |
| `ResponseError`, `AttributeError`, `EOFError`, `BrokenPipeError`, or another `BleakError` except `BleakNotFoundError` | drops the link and raises the error. The library cannot tell an `AttributeError`, `EOFError` or `BrokenPipeError` of the caller's own code from the link's                                                   |
| any other error, `BleakNotFoundError` included, which only a connect raises                                           | keeps the link and raises the error unchanged, as for a command                                                                                                                                              |

A cancellation of the caller of `lease_lock()` cancels the task that runs `operation` and ends the lease.

## `LeasedLock.exchange()`

```python
async def exchange(
    self,
    command: bytes,
    *,
    reply: Callable[[bytes], bool],
    timeout: float = RESPONSE_TIMEOUT,
    resend: bool = True,
) -> tuple[bytes, ExchangeTimes]: ...
```

| Argument  | What it is                                                                                                                                                                                                                  |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `command` | the command's 18 bytes: `Magic.COMMAND` (`0xEE`) at byte 0, the opcode at byte 1, the command's fields in bytes 4 to 15, and `02 00` in bytes 16 and 17. The session writes the checksum at byte 3 and encrypts the command |
| `reply`   | the matcher for the frame that answers, required; build it with `response_matcher()`                                                                                                                                        |
| `timeout` | the seconds to wait for the answer after each write; `RESPONSE_TIMEOUT`, 10 s, when not given                                                                                                                               |
| `resend`  | when not given, a frame that fails validation during the wait has the command written again, three writes at most, each with its own `timeout`; when `False`, the command is written once                                   |

`exchange()` returns the first frame that `reply` accepts, with the exchange's `ExchangeTimes`: `request_written` and `reply_received`, in host seconds since 1970 UTC. For a command written more than once, `request_written` is the time of the last write.

The library handles each frame from the lock before `reply` sees it, as it handles every frame. A frame that `reply` rejects leaves the wait open. A reply that reports an error is returned like any other, and its error byte is the caller's to read.

`reply` is required because the lock can push a state frame during a wait, and a wait with no matcher would take that frame as the answer.

The holder makes one exchange at a time: a second `exchange()` started while one is open runs after it.

An exchange in a task that `operation` started ends with the lease. Once `operation` has returned or raised, such an exchange raises `LeaseEndedError`, and one already open is cancelled.

`exchange()` raises:

- `ValueError` for a `command` that is not 18 bytes, or a `timeout` that is not above zero. Nothing is written.
- `TypeError` for a `timeout` that is a `bool` or not an `int` or `float`. Nothing is written.
- `LeaseEndedError` once the lease has ended. That call wrote nothing, and the error says nothing about the lease's earlier exchanges, whose commands may have reached the lock.
- `TimeoutError` when no frame that `reply` accepts arrives within `timeout`. Nothing is written again and the lease goes on. The timeout itself does not end the link, but the command's own write that did not return within `timeout` ends it, as a failed write does. A reply that arrives later answers only a later exchange whose `reply` accepts it.
- `ResponseError` when a frame that fails validation (it is not 18 bytes, its checksum is wrong, or byte 0 is neither `Magic.ACKNOWLEDGE` (`0xAA`) nor `Magic.RESPONSE` (`0xBB`)) ends the wait after the third write, or after the one write with `resend=False`.
- `DisconnectedError` when the link is lost during the exchange, or when the link was lost or a write failed earlier in the lease.
- The `BleakError` of a write that fails. It is raised as `DisconnectedError` when the library takes it for a lost link, and as `AuthError` when the write is the first command on a connection and the error means a wrong key or slot.
- The exception that `reply` raises. `exchange()` raises it unchanged, whatever its type, and the command is not written again. The frame has already been handled, and later frames are handled as usual.
- `asyncio.CancelledError` when the lease ends while the exchange is open. A cancel during the command's write ends the link, as any interrupted write does. The next command then reconnects first.

## `response_matcher()`

```python
def response_matcher(
    opcode: int,
    *,
    magic: Magic | tuple[Magic, ...] = Magic.RESPONSE,
    offset: int | None = None,
    length: int = 1,
    value: int | None = None,
    min_length: int | None = None,
) -> Callable[[bytes], bool]: ...
```

The matcher accepts a frame with `magic` at byte 0, `opcode` at byte 1, and at least `min_length` bytes. The library's own reply matchers use the same builder.

| Argument                    | What it is                                                                                                                                                                |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `opcode`                    | byte 1 of the frame                                                                                                                                                       |
| `magic`                     | byte 0 of the frame: a `Magic` member, or a tuple of them such as `(Magic.ACKNOWLEDGE, Magic.RESPONSE)`; `Magic.RESPONSE` (`0xBB`) when not given                         |
| `offset`, `length`, `value` | one field to compare: the `length` bytes from `offset`, read little-endian, must equal `value`. `offset` and `value` are given together, and `length` is 1 when not given |
| `min_length`                | the least frame length; when not given, the bytes the match reads: 2 with no field, and `offset + length` or 2, whichever is more, with one                               |

`Magic` names byte 0 of a frame: `COMMAND` (`0xEE`), `ACKNOWLEDGE` (`0xAA`), `RESPONSE` (`0xBB`) and `CHECKSUM_ERROR` (`0xCC`). A frame with `0xCC` at byte 0 fails validation, so no matcher sees it.

`response_matcher()` raises `ValueError` when it is called, before it returns a matcher, for a call formed wrongly:

- `offset` without `value`, or `value` without `offset`.
- A `length` other than 1 without `offset`.
- An `opcode` outside 0 to `0xFF`.
- An empty `magic` tuple, or a `magic` that is not a `Magic` member or a tuple of members, such as a list or a plain int.
- A `length` below 1.
- A negative `offset`, or a field past the frame's 18 bytes (`offset + length` above 18).
- A `value` below 0, or above what `length` bytes hold.
- A `min_length` below 2, below `offset + length` when a field is given, or above 18.

`response_matcher()` raises `TypeError` for an `opcode`, `offset`, `length`, `value` or `min_length` given as a `bool` or a value that is not an `int`.

## When the library takes the lease back

The library takes the lease back in three cases:

- **The watchdog.** No exchange has been open for `watchdog` seconds. The count starts when `operation` is called and again at the end of each exchange, whether a reply ended it or an error. It does not run while an exchange is open, and a `Nop` does not restart it.
- **The longest time.** The lease has lasted `min(max_time, LEASE_MAX_TIME)` seconds, counted from the moment `operation` is called, whatever the holder is doing.
- **A stop.** The function that `start()` returned is called.

When it takes the lease back, the library releases the lock at once and does not wait for the holder:

- It cancels the task that runs `operation` and an exchange open in another task. An open exchange raises `asyncio.CancelledError`, and its wait is closed, so a frame that arrives later answers nothing.
- At a stop, an exchange open at that moment is not cancelled. It ends at its current attempt, and the library then cancels the task that runs `operation` and releases the lock.
- The `Nop`s stop, and a command or a status poll that waited for the lease runs.
- `lease_lock()` raises `TimeoutError` at the watchdog or at the longest time. Its message says the lease was taken back and why: `<lock>: the lease <name> was taken back after <watchdog> seconds with no exchange`, or `<lock>: the lease <name> was taken back at its longest time, <seconds> seconds`. At a stop it raises `ResultUnknownError`, `<lock>: stopped during <name>; its result is unknown`.

The holder's cleanup, its `except` and `finally` blocks, runs after the lease has ended. An `exchange()` there raises `LeaseEndedError`, and a cleanup that has to send the lock a command takes a new lease, which waits its turn. Any error but `asyncio.CancelledError` that `operation` ends with and `lease_lock()` does not raise is logged once at debug with the lease's name.

Each command a lease wrote before it was taken back has reached the lock, unless its write failed. What the lock holds after those commands is the caller's to work out from the exchanges that were answered.
